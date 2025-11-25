import os
import sys
import numpy as np
import pandas as pd
import torch
import ants
from os.path import join as opj
import SimpleITK as sitk
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage.interpolation import zoom
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from monai.transforms import Compose, ScaleIntensity, RandAffined, RandBiasFieldd, RandGaussianNoised, \
    RandRicianNoised, RandGaussianSmoothd, RandAdjustContrastd,RandGibbsNoised, \
    RandCoarseDropoutd, CenterSpatialCropd,Spacingd,RandFlipd, \
    RandScaleIntensityd,RandShiftIntensityd, NormalizeIntensityd, \
    LoadImaged,EnsureChannelFirstd, EnsureTyped,ToTensord
from monai.data import Dataset

from augmentation import *
from others import set_seed

def load_nifti(file_path, mask=None, z_factor=None, remove_nan=True):
    """Load a 3D array from a NIFTI file."""
    img = sitk.ReadImage(file_path)  
    struct_arr = sitk.GetArrayFromImage(img)
    print('struct_arr:',struct_arr.shape) 
    if remove_nan:
        struct_arr = np.nan_to_num(struct_arr) 
    if mask is not None:
        struct_arr *= mask 
    if z_factor is not None: 
        struct_arr = np.around(zoom(struct_arr, z_factor), 0)
    return struct_arr

def norm_meta(X,mean=0.0, std=1.0, eps=1e-8, norm_type='demean_std'):
    if norm_type == 'demean_std':
        m = np.mean(X)
        s = np.std(X)
        normalized_X = std* np.divide((X - m), (s + eps)) + mean
    elif norm_type == 'minmax': 
        perc1 = np.percentile(X, 1)
        perc99 = np.percentile(X, 99)
        normalized_X = np.divide((X - perc1), (perc99 - perc1))
        normalized_X[normalized_X < 0] = 0.0
        normalized_X[normalized_X > 1] = 1.0
    return normalized_X

def normalization(scan):
    scan = (scan - np.mean(scan)) / np.std(scan)
    return scan

def clip(scan):
    return np.clip(scan, -1, 2.5)

def crop_center_3D(img, crop_shape=(160, 192, 160)):
    z, y, x = img.shape
    crop_z, crop_y, crop_x = crop_shape 
    # Calculate starting indices
    start_z = (z - crop_z) // 2
    start_y = (y - crop_y) // 2
    start_x = (x - crop_x) // 2
    # Crop the 3D image around the center
    cropped_img = img[start_z:start_z + crop_z, start_y:start_y + crop_y, start_x:start_x + crop_x]
    return cropped_img


# class MRIDataset(Dataset):
#     def __init__(self,config, X,y,meta=None,pretrained=False,mode='train',base_seed=123): 
#         super().__init__()
#         self.X = X
#         self.y = y
#         self.meta = meta
#         self.mode = mode
#         self.base_seed = base_seed
#         self.pretrained=pretrained
#         self.config = config
#         self.transforms = Transformer()
#         # self.transforms.register(crop, probability=1.0, shape=(1,160, 192, 160),with_channel=True)
#         # self.transforms.register(padding, probability=1.0, shape=(1,192, 192, 192),with_channel=True)
#         self.transforms.register(normalize, probability=1.0)
#         if self.pretrained or self.mode=='train':
#             self.add_data_augmentations(self.transforms, self.config.da)
#     def add_data_augmentations(self, transformer, augmentations):
#         aug2tf = {
#             'flip': (flip, dict()),
#             'blur': (add_blur, {'sigma': [0.1, 1]}),
#             'noise': (add_noise, {'sigma': [0.1, 1]}),
#             'resized_crop': (crop, {'shape': (90, 90, 90), 'crop_type': 'random', 'resize':True}),
#             'affine': (affine, {'rotation': 5, 'translation': 10, 'zoom': 0}),
#             'ghosting': (add_ghosting, {'intensity': 1, 'axis': 0}),
#             'motion': (add_motion, {'n_transforms': 3, 'rotation': 40, 'translation': 10}),
#             'spike': (add_spike, {'n_spikes': 10, 'intensity': 1}),
#             'biasfield': (add_biasfield, {'coefficients': 0.7}),
#             'swap': (add_swap, {'num_iterations': 20}),
#         }
#         if augmentations is not None:
#             for aug in augmentations:
#                 transformer.register(aug2tf[aug][0], probability=0.5, **aug2tf[aug][1])
                
#     def collate_fn(self, list_samples):
#         list_x = torch.stack([torch.as_tensor(x, dtype=torch.float) for (x, y, meta) in list_samples], dim=0)
#         list_y = torch.stack([torch.as_tensor(y, dtype=torch.float) for (x, y, meta) in list_samples], dim=0)
#         list_meta = torch.stack([torch.as_tensor(meta, dtype=torch.float) for (x, y, meta) in list_samples], dim=0)
#         return (list_x, list_y, list_meta)
           
#     def __len__(self):
#         return self.X.shape[0]

#     def __getitem__(self, idx):
#         X, y,meta = self.X[idx], self.y[idx],self.meta[idx]
#         seed = self.base_seed + idx
#         if self.pretrained:
#             set_seed(seed) 
#             X1 = self.transforms(X)
#             set_seed(seed+1) 
#             X2 = self.transforms(X)
#             X = np.stack((X1, X2), axis=0)
#             return (X, y,meta)
#         else:
#             if self.mode == 'train':
#                 set_seed(seed) 
#                 X = self.transforms(X)
#                 return (X, y,meta)
#             else:
#                 return (X, y,meta)

def get_loading_transforms(key="t1"):
    return Compose([
        LoadImaged(keys=[key]),
        EnsureChannelFirstd(keys=[key]),
        EnsureTyped(keys=[key]),
        Spacingd(keys=[key], pixdim=(1,1,1), mode="bilinear"),
        CenterSpatialCropd(keys=[key], roi_size=[128,128,128]),
        NormalizeIntensityd(keys=[key], nonzero=True, channel_wise=True),
        ToTensord(keys=[key]),
    ])

def get_strong_aug_transforms(prob=0.5,key="t1"):
    return Compose([
        RandAffined(
            keys=[key], prob=prob,
            rotate_range=(0.05,)*3,
            translate_range=(5,5,5),
            scale_range=(0.9, 1.1)
        ),
        RandBiasFieldd(
            keys=[key], prob=prob,
            degree=3, coeff_range=(0.0, 0.3)
        ),
        RandGaussianNoised(keys=[key], prob=prob, mean=0, std=0.03),
        RandGibbsNoised(keys=[key], prob=prob, alpha=(0.1, 0.8)),
        RandRicianNoised(keys=[key], prob=prob, mean=0, std=0.03),
        RandAdjustContrastd(keys=[key], prob=prob, gamma=(0.8, 1.2)),
        RandCoarseDropoutd(keys=[key], prob=prob, holes=10, spatial_size=5),
        RandGaussianSmoothd(
            keys=[key], prob=prob,
            sigma_x=(0.75,1.25),
            sigma_y=(0.75,1.25),
            sigma_z=(0.75,1.25)
        ),
    ])

def get_light_aug_transforms(prob=0.5, key="t1"):
    return Compose([
        RandFlipd(keys=[key], prob=prob, spatial_axis=0),
        RandFlipd(keys=[key], prob=prob, spatial_axis=1),
        RandFlipd(keys=[key], prob=prob, spatial_axis=2),
        RandScaleIntensityd(keys=[key], factors=0.1, prob=prob),
        RandShiftIntensityd(keys=[key], offsets=0.1, prob=prob),
    ])

def get_transform(mode=None, ssl_type=None, ssl=None,prob=0.5, key="t1"):
    loading = get_loading_transforms(key)
    if ssl:
        if ssl_type == "MAE" or "MAEViT":
            if mode in ["train"]:
                return Compose([loading, get_light_aug_transforms(prob, key)])
            else: 
                return loading
        else:
            return Compose([loading, get_strong_aug_transforms(prob, key)])
    else:
        # if mode in ["train"]:
        #     return Compose([loading, get_light_aug_transforms(prob, key)])
        # else: 
        return loading

            

class Pretrain_MRIDataset(Dataset):
    def __init__(self, config, file_paths, labels, meta,mode=None,base_seed=123):
        self.config = config
        self.file_paths = file_paths
        self.labels = torch.as_tensor(labels, dtype=torch.float)
        self.meta = torch.as_tensor(meta, dtype=torch.float)
        self.base_seed = base_seed
        self.ssl_aug = get_transform(mode=mode,ssl_type=config.ssl_type,ssl=True,prob=config.prob, key="t1") 
   
    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx): 
        fp = self.file_paths[idx]
        if self.config.ssl_type in ["MAE", "MAEViT"]:
            return self.ssl_aug({"t1": fp})["t1"], self.labels[idx], self.meta[idx]
        else:
            seed = self.base_seed + idx
            self.ssl_aug.set_random_state(seed)
            view1 = self.ssl_aug({"t1": fp})["t1"]
            self.ssl_aug.set_random_state(seed + 1)
            view2 = self.ssl_aug({"t1": fp})["t1"]
            X = torch.stack((view1, view2), dim=0)
            return X, self.labels[idx], self.meta[idx]


class MRIDataset(Dataset):
    def __init__(self, config, file_paths, labels, meta, mode=None):
        self.file_paths = file_paths
        self.labels = torch.as_tensor(labels, dtype=torch.float)
        self.meta = torch.as_tensor(meta, dtype=torch.float)
        self.transforms = get_transform(mode=mode, ssl=False,prob=config.prob,key="t1")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        fp = self.file_paths[idx]
        data = self.transforms({"t1": fp})
        return data["t1"], self.labels[idx], self.meta[idx]


def Loading_data(args, config):
    nifti_list = pd.read_csv(opj(args.path, args.img_file + '.csv'))
    file_paths = nifti_list.iloc[:, 0].values

    labels_df = pd.read_csv(opj(args.path, args.label_file + '.csv'))
    labels = labels_df.iloc[:, 2].values.reshape(-1, 1)
    meta = labels_df.iloc[:, 3:15].values
    meta = norm_meta(meta, norm_type=config.norm_type)

    return file_paths, labels, meta


def Loading_pretrain_data(args, config):
    nifti_list = pd.read_csv(opj(args.path, args.pretrain_img_file + '.csv'))
    file_paths = nifti_list.iloc[:, 0].values

    labels_df = pd.read_csv(opj(args.path, args.pretrain_label_file + '.csv'))
    labels = labels_df.iloc[:, 2].values.reshape(-1, 1)
    meta = labels_df.iloc[:, 3:].values
    meta = norm_meta(meta, norm_type=config.norm_type)

    return file_paths, labels, meta