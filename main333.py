
import os
from os.path import join as opj
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler,MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader,RandomSampler
from sklearn.model_selection import KFold
import torch.nn.functional as F
import pickle
import SimpleITK as sitk
##
from config import Config 
from processing import MRIDataset,Loading_data,Loading_pretrain_data,load_nifti
from others import set_seed, reconstruct_brain,relevance_per_area,init_model
from init import parse_arguments
from scripts import MRI_CNNs
from occlusion import occlusion_sensitivity_analysis,occlusion_area_analysis

def main(args,config):
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False
    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ','')
        device_ids = args.devices.split(',') 
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]
        args.device = torch.device('cuda:{}'.format(args.gpu))
        print(f'Use GPUs: {args.device_ids}')
    elif args.use_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu) 
        args.device = torch.device('cuda:{}'.format(args.gpu))
        print('Use GPU: cuda:{}'.format(args.gpu))
    else:
        args.device = torch.device('cpu')
        print('Use CPU')
    ##
    os.makedirs(args.save_dir, exist_ok=True)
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
   
    ## Loading pretrain data 
    pre_X, pre_y, pre_meta = Loading_pretrain_data(args,config)
    print(pre_X.shape, pre_y.shape, pre_meta.shape)
    index_trval, index_te = train_test_split(list(range(pre_X.shape[0])), train_size=0.8, test_size=0.2, shuffle=True,random_state=config.base_seed)
    pre_X_trval, pre_y_trval, pre_meta_trval = pre_X[index_trval],pre_y[index_trval],pre_meta[index_trval]
    pre_X_te, pre_y_te, pre_meta_te = pre_X[index_te],pre_y[index_te],pre_meta[index_te]
    pre_te_dataset = MRIDataset(config,pre_X_te,pre_y_te,meta=pre_meta_te,mode='test')
    pre_te_loader = DataLoader(pre_te_dataset, 
                            config.batch_size, 
                            collate_fn=pre_te_dataset.collate_fn,
                            pin_memory=True,
                            drop_last=True,
                            num_workers=config.num_cpu_workers)  
    index_tr, index_val = train_test_split(list(range(pre_X_trval.shape[0])), train_size=0.8, test_size=0.2, shuffle=False,random_state=config.base_seed)
    pre_X_tr, pre_y_tr, pre_meta_tr = pre_X_trval[index_tr],pre_y_trval[index_tr],pre_meta_trval[index_tr]
    pre_X_val, pre_y_val, pre_meta_val = pre_X_trval[index_val],pre_y_trval[index_val],pre_meta_trval[index_val]
    pretrain_dataset = MRIDataset(config,pre_X_tr,pre_y_tr, meta=pre_meta_tr,pretrained=True)
    preval_dataset = MRIDataset(config,pre_X_val, pre_y_val,meta=pre_meta_val,pretrained=True,mode='val')
    pretrain_loader = DataLoader(pretrain_dataset, 
                                config.pretrain_batch_size, 
                                collate_fn=pretrain_dataset.collate_fn,
                                pin_memory=True,
                                drop_last=True,
                                num_workers=config.num_cpu_workers)  

    preval_loader = DataLoader(preval_dataset, 
                                config.pretrain_batch_size, 
                                collate_fn=preval_dataset.collate_fn,
                                pin_memory=True,
                                drop_last=True,
                                num_workers=config.num_cpu_workers)    
    ## Loading data
    X, y, meta = Loading_data(args,config)
    print(X.shape, y.shape, meta.shape)
    # task_pretrain_dataset = MRIDataset(config,pre_X,pre_y, meta=pre_meta,pretrained=True)
    # task_pretrain_loader = DataLoader(task_pretrain_dataset, 
    #                             config.pretrain_batch_size, 
    #                             collate_fn=task_pretrain_dataset.collate_fn,
    #                             pin_memory=True,
    #                             drop_last=True,
    #                             num_workers=config.num_cpu_workers)  
    index_trval, index_test = train_test_split(list(range(X.shape[0])), train_size=0.8, test_size=0.2, shuffle=False,random_state=config.base_seed)
    X_trval, y_trval, meta_trval = X[index_trval],y[index_trval],meta[index_trval]
    X_test,y_test,meta_test = X[index_test],y[index_test],meta[index_test]
    te_dataset = MRIDataset(config,X_test,y_test,meta=meta_test,mode='test')
    te_loader = DataLoader(te_dataset, 
                            config.batch_size, 
                            collate_fn=te_dataset.collate_fn,
                            pin_memory=True,
                            drop_last=True,
                            num_workers=config.num_cpu_workers)  
    train_index, val_index = train_test_split(list(range(X_trval.shape[0])), train_size=0.8, test_size=0.2, shuffle=True,random_state=config.base_seed)
    X_train, X_val = X_trval[train_index], X_trval[val_index]
    y_train, y_val = y_trval[train_index], y_trval[val_index] 
    meta_train,meta_val = meta_trval[train_index], meta_trval[val_index]
    print(f"X_train.shape: {X_train.shape}, y_train.shape: {y_train.shape},meta_train.shape: {meta_train.shape}")
    print(f"X_val.shape: {X_val.shape}, y_val.shape: {y_val.shape},meta_val.shape: {meta_val.shape}")
    train_dataset = MRIDataset(config, X_train, y_train, meta=meta_train, mode='train')
    val_dataset = MRIDataset(config, X_val, y_val, meta=meta_val, mode ='val')
    train_loader = DataLoader(train_dataset, 
                            config.batch_size, 
                            collate_fn=train_dataset.collate_fn,
                            pin_memory=True,
                            num_workers=config.num_cpu_workers,
                            drop_last=True)  
    val_loader = DataLoader(val_dataset, 
                            config.batch_size,  
                            collate_fn=val_dataset.collate_fn,
                            pin_memory=True,
                            num_workers=config.num_cpu_workers,
                            drop_last=True)   
    
    print(f"-------------------- Starting pretraining ------------------------")
    model_dict = init_model(config)  
    trainer = MRI_CNNs(args,config,model_dict,pretrain_loader,preval_loader, train_loader,val_loader,pretest_loader=pre_te_loader,test_loader=te_loader)
    # if config.pretrain:
    #     trainer._pretrain()
    if config.finetune: 
        trainer._finetune() 
    ## Occlusion Sensitivity analysis
    trainer._load_model(model_name='finetune') 
    if config.occlusion: 
        print(f'------------------- Starting Occlusion Analysis --------------------')
        relevance_sen_maps = occlusion_sensitivity_analysis(args, model_dict, test_dataset, area_masks,verbose=False)
        print(f'relevance_sen_map_shape:{relevance_sen_maps.shape}')
        relevance_area_maps = occlusion_area_analysis(args, model_dict, test_dataset, area_masks, verbose=False)
        print(f'relevance_area_map_shape:{relevance_area_maps.shape}')

    if config.mapping: 
        print(f'------------------- Creating Occlusion Sensitivity Maps --------------------')
        print(f'relevance_sen_maps_shape:{relevance_sen_maps.shape}') 
        print(f'relevance_area_maps_shape:{relevance_area_maps.shape}')
        reconstruct_brain(args,config,relevance_area_maps,output_filename='Areas_mapping.nii.gz')
        reconstruct_brain(args,config,relevance_sen_maps,output_filename='Saliency_mapping.nii.gz')
        relevance_per_area(args,config,relevance_area_maps, area_masks, area_names,save_file=True)
    
args = parse_arguments()  # You could provide default args here
config = Config()
print(f'[args]:{args}')
print(f'[Config]: {config.to_dict()}')
set_seed(config.base_seed) 
main(args,config)
 