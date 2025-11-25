import math
import numpy as np
import pandas as pd
import random
import torch
from os.path import join as opj
import matplotlib.pyplot as plt
import SimpleITK as sitk
from torchinfo import summary
from sklearn.model_selection import KFold
import nibabel as nib
import torch.optim as optim
from torch.optim import lr_scheduler


from GnT import FFGnT
from AdamGnT import AdamGnT
from pretrained import build_model, FCNs, MAE,MAEViT,FinetuneWrapper

def set_seed(seed=123): 
    random.seed(seed)
    np.random.seed(seed) 
    torch.manual_seed(seed)
    if torch.cuda.is_available(): 
        torch.cuda.manual_seed_all(seed)


def preprocessing_transforms(arr):
    arr = np.flip(arr, axis=0)                   # 1) flip Z
    arr = np.rot90(arr, k=1, axes=(0, 2))        # 2) +90° around Y
    arr = np.flip(arr, axis=1)                   # 3) flip Y
    arr = np.rot90(arr, k=1, axes=(0, 1))        # 4) +90° around X
    arr = np.flip(arr, axis=1)                   # 5) flip Y
    arr = np.rot90(arr, k=1, axes=(0, 1))        # 6) +90° around X
    return arr

def invert_preprocessing_transforms(arr):
    arr = np.flip(arr, axis=0)  # Inverse of flip along x-axis
    arr = np.rot90(arr, k=-1, axes=(0, 2))  # Inverse of rot90 k=1 in x-z plane
    arr = np.flip(arr, axis=1)  # Inverse of flip along y-axis
    arr = np.rot90(arr, k=-1, axes=(0, 1))  # Inverse of rot90 k=1 in x-y plane
    arr = np.flip(arr, axis=1)  # Inverse of flip along y-axis
    arr = np.rot90(arr, k=-1, axes=(0, 1))  # Inverse of rot90 k=1 in x-y plane
    return arr


def resample_image_sitk(img, new_size=(160, 192, 160), interp=sitk.sitkLinear):
    original_size = img.GetSize()
    original_spacing = img.GetSpacing()
    # Compute new spacing
    new_spacing = [
        (original_size[i] * original_spacing[i]) / new_size[i]
        for i in range(3)
    ]
 
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(new_size)
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetInterpolator(interp)
 
    return resampler.Execute(img) 

# def reconstruct_sen_brain(args,img_arr, output_filename='Saliency_mapping.nii.gz'):
#     if img_arr.ndim > 3:
#         img_arr = np.squeeze(img_arr)
#     ref_img = sitk.ReadImage(opj(args.img_path,'image_10426.nii.gz'))
#     target_size = img_arr.shape[::-1]
#     sampled_img = resample_image_sitk(ref_img, new_size=target_size)
#     # Apply invert transformations and tanspose
#     saliency_corrected = invert_preprocessing_transforms(img_arr)
#     saliency_corrected = np.transpose(saliency_corrected, (2, 1, 0))
#     ## Create SimpleITK image with corrected map
#     sitk_sal = sitk.GetImageFromArray(saliency_corrected)
#     sitk_sal.SetOrigin(sampled_img.GetOrigin())
#     sitk_sal.SetSpacing(sampled_img.GetSpacing())
#     sitk_sal.SetDirection(sampled_img.GetDirection())
#     # Resample to original image space
#     resampler = sitk.ResampleImageFilter()
#     resampler.SetReferenceImage(ref_img)
#     resampler.SetInterpolator(sitk.sitkLinear)
#     final_img = resampler.Execute(sitk_sal)
#     # Save image
#     save_dir = opj(args.save_dir,f"{args.model_name}_{args.model_depth}_{args.label_file}_{output_filename}")
# #     sitk.WriteImage(final_img, save_dir)

# def reconstruct_sen_brain(args,img_arr, output_filename='Saliency_mapping.nii.gz'):
#     if img_arr.ndim > 3:
#         img_arr = np.squeeze(img_arr)
#     ref_img = sitk.ReadImage(opj(args.img_path,'image_10426.nii.gz'))
#     target_size = sitk.GetArrayFromImage(ref_img).shape
#     # Apply invert transformations and tanspose
#     saliency_corrected = invert_preprocessing_transforms(img_arr)
#     saliency_corrected = np.transpose(saliency_corrected, (2, 1, 0))
#     ## Create SimpleITK image with corrected map
#     sitk_sal = sitk.GetImageFromArray(saliency_corrected)
#     sampled_img = resample_image_sitk(ref_img, new_size=target_size)
#     # Resample to original image space
#     resampler = sitk.ResampleImageFilter()
#     resampler.SetReferenceImage(ref_img)
#     resampler.SetInterpolator(sitk.sitkLinear)
#     final_img = resampler.Execute(sampled_img)
#     # Save image
#     save_dir = opj(args.save_dir,f"{args.model_name}_{args.model_depth}_{args.label_file}_{output_filename}")
#     sitk.WriteImage(final_img, save_dir)

def reconstruct_brain(args,config,img_arr, output_filename='Areas_mapping.nii.gz'):
    original_img = nib.load(opj(args.img_path,'aal.nii.gz'))
    original_affine = original_img.affine
    original_shape = original_img.shape
   
    # rotate and flip img
    img_arr = np.rot90(img_arr, k=1, axes=(0, 1))
    img_arr = np.flip(img_arr, axis=1)
    img_arr = np.rot90(img_arr, k=1, axes=(0, 1))  # Rotate around z-axis
    img_arr = np.flip(img_arr, axis=1)
    img_arr = np.rot90(img_arr, k=1, axes=(0, 2))  # Rotate around y-axis
    img_arr = np.flip(img_arr, axis=0)
    
    aligned_img = np.zeros(original_shape)
    print("Original shape:", aligned_img.shape)
    print("Transformed image shape:", img_arr.shape)

    # Calculate start and end indices
    start_d = (original_shape[0] - img_arr.shape[0]) // 2 
    end_d = start_d + img_arr.shape[0]
    start_h = (original_shape[1] - img_arr.shape[1]) // 2
    end_h = start_h + img_arr.shape[1]
    start_w = (original_shape[2] - img_arr.shape[2]) // 2
    end_w = start_w + img_arr.shape[2]
 
    aligned_img[start_d:end_d, start_h:end_h, start_w:end_w] = img_arr

    nifti_img = nib.Nifti1Image(aligned_img, affine=original_affine)
    
    # Save image
    save_dir = opj(args.save_dir,f"{config.model_name}_{config.model_depth}_{args.label_file}_{output_filename}")
    nib.save(nifti_img, save_dir)

# def reconstruct_area_brain(args,img_arr, output_filename='Areas_mapping.nii.gz'):
#     if img_arr.ndim > 3:
#         img_arr = np.squeeze(img_arr)
#     ref_img = sitk.ReadImage(opj(args.img_path,'aal.nii.gz'))
#     target_size = sitk.GetArrayFromImage(ref_img).shape
#      # Apply invert transformations and tanspose
#     img_corrected = invert_preprocessing_transforms(img_arr)
#     img_corrected = np.transpose(img_corrected, (2, 1, 0))
#     # Convert numpy array back to SimpleITK image
#     sitk_img = sitk.GetImageFromArray(img_corrected)
#     sampled_img = resample_image_sitk(sitk_img, new_size=target_size)
#     # Set the same origin, spacing, and direction
#     resampler = sitk.ResampleImageFilter()
#     resampler.SetReferenceImage(ref_img)
#     resampler.SetInterpolator(sitk.sitkLinear)
#     final_img = resampler.Execute(sampled_img)
#     # Save image
#     save_dir = opj(args.save_dir,f"{args.model_name}_{args.model_depth}_{args.label_file}_{output_filename}")
#     sitk.WriteImage(final_img, save_dir)



def relevance_per_area(args,config,relevance_map, area_masks, area_names,normalize=True,save_file=False):
    relevances = np.zeros(len(area_masks))
    for i, area_mask in enumerate(area_masks):
        relevances[i] = np.sum(relevance_map * area_mask) / np.sum(area_mask)
    if normalize:
        relevances /= relevances.sum() 
    relevance_areas =zip(area_names, relevances)
    relevance_areas_sorted = sorted(relevance_areas, key=lambda x: x[1], reverse=True)
    print(f'relevance_areas_sorted:{relevance_areas_sorted}')
    if save_file:
        df = pd.DataFrame(relevance_areas_sorted, columns=["Area Name", "Relevance"])
        # Save the DataFrame to CSV
        df.to_csv(opj(args.save_dir, f"{config.model_name}_{config.model_depth}_{args.label_file}_mapping.csv"), index=False)
    return relevance_areas_sorted    

def add_unfrozen_params(config,model, optimizer, lr_scale=0.1):
    """Add newly unfrozen parameters to optimizer"""
    backbone_lr = config.lr * lr_scale
    if any('backbone' in group.get('name', '') for group in optimizer.param_groups):
        backbone_lr = optimizer.param_groups[1]['lr']
    
    new_params = []
    for name, param in model.backbone.named_parameters():
        if param.requires_grad and not any(param is p for group in optimizer.param_groups for p in group['params']):
            new_params.append(param)
    
    if new_params:
        optimizer.add_param_group({
            'params': new_params,
            'lr': backbone_lr * 0.5, 
            'name': f'backbone_{len(optimizer.param_groups)}'
        })
        print(f"Added {len(new_params)} new trainable parameters")

def reinitialize_retrain(args,config, model, loader):
    if config.reinitial == 'cbp':
        optimizer = AdamGnT(filter(lambda p: p.requires_grad, model.parameters()), lr=config.lr,betas=config.betas, weight_decay=config.weight_decay)
    else:
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=config.lr, weight_decay=config.weight_decay)
    gnt_clf = FFGnT(
        net=model.finetune_head,
        hidden_activation='relu',
        opt = optimizer,
        replacement_rate=config.replacement_rate,
        decay_rate=config.decay_rate,
        init=config.init,
        util_type=config.util_type,
        maturity_threshold=config.maturity_threshold,
        device=args.device
        )
    return optimizer, gnt_clf 

def loading_altas(args):
    img = sitk.ReadImage(opj(args.img_path,'aal.nii.gz'))
    brain_map = np.squeeze(sitk.GetArrayFromImage(img))
    # brain_map = crop_center_3D(brain_map)
    brain_areas = np.unique(brain_map)[1:]  # omit background
    area_masks = []
    for area in brain_areas:
        area_mask = np.zeros_like(brain_map)
        area_mask[brain_map == area] = 1
        area_masks.append(area_mask)
        area_names = [
            "Precentral gyrus left",
            "Precentral gyrus right",
            "Superior frontal gyrus (dorsal) left",
            "Superior frontal gyrus (dorsal) right",
            "Orbitofrontal cortex (superior) left",
            "Orbitofrontal cortex (superior) right",
            "Middle frontal gyrus left",
            "Middle frontal gyrus right",
            "Orbitofrontal cortex (middle) left",
            "Orbitofrontal cortex (middle) right",
            "Inferior frontal gyrus (opercular) left",
            "Inferior frontal gyrus (opercular) right",
            "Inferior frontal gyrus (triangular) left",
            "Inferior frontal gyrus (triangular) right",
            "Orbitofrontal cortex (inferior) left",
            "Orbitofrontal cortex (inferior) right",
            "Rolandic operculum left",
            "Rolandic operculum right",
            "Supplementary motor area left",
            "Supplementary motor area right",
            "Olfactory left",
            "Olfactory right",
            "Superior frontal gyrus (medial) left",
            "Superior frontal gyrus (medial) right",
            "Orbitofrontal cortex (medial) left",
            "Orbitofrontal cortex (medial) right",
            "Rectus gyrus left",
            "Rectus gyrus right",
            "Insula left", 
            "Insula right",
            "Anterior cingulate gyrus left",
            "Anterior cingulate gyrus right",
            "Middle cingulate gyrus left",
            "Middle cingulate gyrus right",
            "Posterior cingulate gyrus left",
            "Posterior cingulate gyrus right",
            "Hippocampus left",
            "Hippocampus right",
            "ParaHippocampal gyrus left",
            "ParaHippocampal gyrus right",
            "Amygdala left",
            "Amygdala right",
            "Calcarine cortex left",
            "Calcarine cortex right",
            "Cuneus left",
            "Cuneus right",
            "Lingual gyrus left",
            "Lingual gyrus right",
            "Superior occipital gyrus left",
            "Superior occipital gyrus right",
            "Middle occipital gyrus left",
            "Middle occipital gyrus right",
            "Inferior occipital gyrus left",
            "Inferior occipital gyrus right",
            "Fusiform gyrus left",
            "Fusiform gyrus right",
            "Postcentral gyrus left",
            "Postcentral gyrus right",
            "Superior parietal gyrus left",
            "Superior parietal gyrus right",
            "Inferior parietal lobule left",
            "Inferior parietal lobule right",
            "Supramarginal gyrus left",
            "Supramarginal gyrus right",
            "Angular gyrus left",
            "Angular gyrus right",
            "Precuneus left",
            "Precuneus right",
            "Paracentral lobule left",
            "Paracentral lobule right",
            "Caudate left",
            "Caudate right",
            "Putamen left",
            "Putamen right",
            "Pallidum left",
            "Pallidum right",
            "Thalamus left",
            "Thalamus right",
            "Heschl gyrus left",
            "Heschl gyrus right",
            "Superior temporal gyrus left",
            "Superior temporal gyrus right",
            "Temporal pole (superior) left",
            "Temporal pole (superior) right",
            "Middle temporal gyrus left",
            "Middle temporal gyrus right",
            "Temporal pole (middle) left",
            "Temporal pole (middle) right",
            "Inferior temporal gyrus left",
            "Inferior temporal gyrus right"
        ]
    return area_masks, area_names


def init_premodel(config):
    model_dict = {}
    if config.ssl_type=='BYOL'or 'SimSiam':
        model_dict["B"] = build_model(config)
        model_dict["P"] = FCNs(config,model_dict["B"].ex_feat_dim,swift='projector')
        model_dict["E"] = FCNs(config,model_dict["B"].ex_feat_dim,swift='predictor')
    else:
        model_dict["B"] = build_model(config)
        model_dict["P"] = FCNs(config,model_dict["B"].ex_feat_dim,swift='projector')

    return model_dict

def init_model(config):
    model_dict = {}
    if config.ssl_type == 'MAE':
        mae_dummy = MAE(config)
        backbone = mae_dummy.get_backbone()
        latent_dim = backbone.encoder_conv4.block[0].out_channels ##
        model_dict['B'] = backbone
        model_dict['C'] = FCNs(config, latent_dim, swift='clf')
    elif config.ssl_type == "MAEViT":
        maevit_dummy = MAEViT(config)
        backbone = maevit_dummy.get_backbone()
        model_dict['B'] = backbone
        model_dict['C'] = FCNs(config,config.encoder_hidden_size, swift='clf')
    else:
        model_dict["B"] = build_model(config)
        model_dict["C"] = FCNs(config,model_dict["B"].ex_feat_dim,swift='clf')
    return model_dict


# def init_preoptim(config,model_dict):  
#     optim_dict = {} 
#     if config.ssl_type=='BYOL' or 'SimSiam':
#         combined_params0 = list(model_dict["B"].parameters()) + list(model_dict["P"].parameters()) + list(model_dict["E"].parameters()) 
#     else:
#         combined_params0 = list(model_dict["B"].parameters())+ list(model_dict["P"].parameters())
#     optim_dict["P"] = optim.Adam(filter(lambda p: p.requires_grad, combined_params0), lr=config.lr_p, weight_decay=config.weight_decay)
#     return optim_dict 

# def init_optim(config,model_dict):  
#     optim_dict = {} 
#     combined_params1 = list(model_dict["B"].parameters()) + list(model_dict["C"].parameters()) 
#     optim_dict["F"] = optim.Adam(filter(lambda p: p.requires_grad, combined_params1), lr=config.lr_c, weight_decay=config.weight_decay)
#     return optim_dict 

def build_optimizer(model_dict, config, stage='pretrain'):
    params = []
    if stage == 'pretrain':
        params.append({'params': model_dict['B'].parameters()})
        if 'P' in model_dict: # Projector
            params.append({'params': model_dict['P'].parameters()})
        if 'E' in model_dict: # Predictor/Encoder (BYOL/SimSiam)
            params.append({'params': model_dict['E'].parameters()}) 
        lr = config.lr_p
    elif stage == 'finetune':
        if config.frozen:
            params.append({'params': model_dict['C'].parameters()})
        else:
            params.append({'params': model_dict['B'].parameters()})
            params.append({'params': model_dict['C'].parameters()})   
        lr = config.lr_c

    if config.optim_type == 'adamw':
        optimizer = optim.AdamW(params, lr=lr, weight_decay=config.weight_decay)
    elif config.optim_type == 'sgd':
        optimizer = optim.SGD(params, lr=lr, momentum=0.9, weight_decay=config.weight_decay)
    elif config.optim_type == 'adam':
        optimizer = optim.Adam(params, lr=lr, weight_decay=config.weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {config.optim_type}")
    return optimizer

def adjust_learning_rate(optimizer, epoch, config, stage='pretrain'):
    base_lr = config.lr_p if stage == 'pretrain' else config.lr_c
    min_lr = 1e-6
    epochs = config.pretrain_epochs if stage == 'pretrain' else config.finetune_epochs
    warmup_epochs = config.warmup_epochs # Ensure this exists in your config
    # 1. Linear Warmup
    if epoch < warmup_epochs:
        lr = base_lr * (epoch + 1) / warmup_epochs
    # 2. Cosine Decay
    else:
        lr = min_lr + (base_lr - min_lr) * 0.5 * \
             (1. + math.cos(math.pi * (epoch - warmup_epochs) / (epochs - warmup_epochs)))

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr  
    return lr

def visualize_multimodal_3d(reconstructions, inputs, mask):
    reconstructions = {m: unpatchify(v) for m, v in reconstructions.items()}
    mask = {m: v.detach() for m, v in mask.items()}
    mask = {m: v.unsqueeze(-1).repeat(1, 1, 16 * 16 * 16) for m, v in mask.items()}

    mask = {m: unpatchify(v) for m, v in mask.items()}

    reconstructions = {m: torch.einsum("nchwd->nhwdc", v).detach().cpu()[0] for m, v in reconstructions.items()}

    mask = {m: torch.einsum("nchwd->nhwdc", v).detach().cpu()[0] for m, v in mask.items()}

    inputs = {m: torch.einsum("nchwd->nhwdc", v).detach().cpu()[0] for m, v in inputs.items()}
    im_masked = {m: inputs[m] * (1 - mask[m]) for m in inputs}
    im_paste = {m: inputs[m] * (1 - mask[m]) + reconstructions[m] * mask[m] for m in inputs}

    fig = plt.figure(figsize=(10, 10))
    for i, key in enumerate(im_paste.keys()):
        plt.subplot(len(im_paste), 4, 4 * i + 1)
        plt.imshow(inputs[key][:, :, 64, -1].cpu().numpy())
        plt.axis("off")
        plt.title(f"Original - {key}")

        plt.subplot(4, 4, 4 * i + 2)
        plt.imshow(im_masked[key][:, :, 64, -1].cpu().numpy())
        plt.axis("off")
        plt.title(f"Masked - {key}")

        plt.subplot(4, 4, 4 * i + 3)
        plt.imshow(reconstructions[key][:, :, 64, -1].cpu().numpy())
        plt.axis("off")
        plt.title(f"Recons. - {key}")

        plt.subplot(4, 4, 4 * i + 4)
        plt.imshow(im_paste[key][:, :, 64, -1].cpu().numpy())
        plt.axis("off")
        plt.title(f"Recons. + Original - {key}")

    return fig


def model_summary(model_dict):
    finetuner = FinetuneModel(model_dict)
    finetuner.eval()
    model_stats = summary(
        finetuner,
        input_size=(1, 1, 128, 128, 128),  
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20,
        row_settings=["var_names"],
        verbose=1  
        )
    return model_stats