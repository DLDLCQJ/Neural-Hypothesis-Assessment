
import os
from os.path import join as opj
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler,MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader,RandomSampler
import torch.distributed as dist
from sklearn.model_selection import KFold
import torch.nn.functional as F
import torch.multiprocessing as mp
import pickle
import SimpleITK as sitk 
import warnings

##
from config import Config  
from processing import MRIDataset,Loading_data,Loading_pretrain_data,load_nifti
from others import set_seed, reconstruct_brain,relevance_per_area,init_model,init_premodel,loading_altas
from init import parse_arguments
from scripts import PREMRI_CNNs,MRI_CNNs 
from pretrained import get_model
from occlusion import occlusion_sensitivity_analysis,occlusion_area_analysis


def main():
    args = parse_arguments()  # You could provide default args here
    config = Config()
    ## GPU setting
    args.rank = int(os.environ["SLURM_PROCID"]) 
    args.world_size = int(os.environ["SLURM_NTASKS"]) 
    args.distributed = args.world_size > 1
    args.gpus_per_node = torch.cuda.device_count()
    args.gpu = torch.device(f"cuda:{args.rank % args.gpus_per_node}") 
    print(f"[Rank {args.rank} Using gpu/device: {args.gpu}, visible GPUs: {args.gpus_per_node}]")
    dist.init_process_group(backend=args.dist_backend, init_method='env://', rank=args.rank, world_size=args.world_size)

    ## Adjust batch size and workers
    args.batch_size = config.batch_size // args.world_size
    # args.workers = int(args.workers / args.gpus_per_node)
    
    ## Set seed
    set_seed(config.base_seed + args.rank)
    ## Loading atlas
    area_masks, area_names = loading_altas(args)
    ## initialize model
    premodel_dict = init_premodel(config) 
    ## Loading pretrain data 
    pre_X, pre_y, pre_meta = Loading_pretrain_data(args,config)
    print(f"[Rank {args.rank}] pre_X shape: {pre_X.shape}")
    index_tr, index_te = train_test_split(list(range(pre_X.shape[0])), train_size=0.8, test_size=0.2, shuffle=True,random_state=config.base_seed)
    pre_X_tr, pre_y_tr, pre_meta_tr = pre_X[index_tr],pre_y[index_tr],pre_meta[index_tr]
    pre_X_te, pre_y_te, pre_meta_te = pre_X[index_te],pre_y[index_te],pre_meta[index_te]
    pretrain_dataset = MRIDataset(config,pre_X_tr,pre_y_tr, meta=pre_meta_tr,pretrained=True)
    preval_dataset = MRIDataset(config,pre_X_te, pre_y_te,meta=pre_meta_te,pretrained=True,mode='val')
    pretrain_sampler = torch.utils.data.distributed.DistributedSampler(
        pretrain_dataset, num_replicas=args.world_size, rank=args.rank, shuffle=True)
    preval_sampler = torch.utils.data.distributed.DistributedSampler(
        preval_dataset, num_replicas=args.world_size, rank=args.rank, shuffle=False)
    pretrain_loader = DataLoader(pretrain_dataset, 
                                args.batch_size, 
                                sampler=pretrain_sampler,
                                shuffle=False,
                                collate_fn=pretrain_dataset.collate_fn,
                                pin_memory=True,
                                drop_last=True,
                               )  
    preval_loader = DataLoader(preval_dataset, 
                                args.batch_size, 
                                sampler=preval_sampler,
                                shuffle=False,
                                collate_fn=preval_dataset.collate_fn,
                                pin_memory=True,
                               )    
    ## Loading data
    X, y, meta = Loading_data(args,config)
    print(X.shape, y.shape, meta.shape)
    index_trval, index_test = train_test_split(list(range(X.shape[0])), train_size=0.8, test_size=0.2, shuffle=True,random_state=config.base_seed)
    X_trval, y_trval, meta_trval = X[index_trval],y[index_trval],meta[index_trval]
    X_test,y_test,meta_test = X[index_test],y[index_test],meta[index_test]
    test_dataset = MRIDataset(config,X_test,y_test,meta=meta_test,mode='test')
    test_sampler = torch.utils.data.distributed.DistributedSampler(
        test_dataset, num_replicas=args.world_size, rank=args.rank, shuffle=False)
    test_loader = DataLoader(test_dataset, 
                            args.batch_size, 
                            sampler=test_sampler,
                            shuffle=False,
                            collate_fn=test_dataset.collate_fn, 
                            pin_memory=True,
                            )  
    
    if config.pretrain:
        dist.barrier()
        if args.rank == 0:
            print("Starting pretraining...")
        PRECIBYOL = PREMRI_CNNs(args,config,premodel_dict,pretrain_loader,preval_loader)
        PRECIBYOL._pretrain()   
    dist.barrier()
    ## Cross-validation
    kf = KFold(n_splits=args.k, shuffle=True, random_state=config.base_seed)
    for fold, (train_index, val_index) in enumerate(kf.split(X_trval)):
        if args.rank == 0:
            print(f"--- Starting Fold {fold+1}/{args.k} ---")
        X_train, X_val = X_trval[train_index], X_trval[val_index]
        y_train, y_val = y_trval[train_index], y_trval[val_index]
        meta_train,meta_val = meta_trval[train_index], meta_trval[val_index]
        print(f"X_train.shape: {X_train.shape}, y_train.shape: {y_train.shape},meta_train.shape: {meta_train.shape}")
        print(f"X_val.shape: {X_val.shape}, y_val.shape: {y_val.shape},meta_val.shape: {meta_val.shape}")
        print(f"X_test.shape: {X_test.shape}, y_test.shape: {y_test.shape},meta_test.shape: {meta_test.shape}")
        train_dataset = MRIDataset(config, X_train, y_train, meta=meta_train, mode='train')
        val_dataset = MRIDataset(config, X_val, y_val, meta=meta_val, mode ='val')
        train_sampler_fold = torch.utils.data.distributed.DistributedSampler(
            train_dataset, num_replicas=args.world_size, rank=args.rank, shuffle=True)
        val_sampler_fold = torch.utils.data.distributed.DistributedSampler(
            val_dataset, num_replicas=args.world_size, rank=args.rank, shuffle=False)
        train_loader = DataLoader(train_dataset, 
                                args.batch_size, 
                                sampler=train_sampler_fold,
                                shuffle=False,
                                collate_fn=train_dataset.collate_fn,
                                pin_memory=True,
                                drop_last=True)  
        val_loader = DataLoader(val_dataset, 
                                args.batch_size, 
                                sampler=val_sampler_fold,
                                shuffle=False,
                                collate_fn=val_dataset.collate_fn,
                                pin_memory=True,
                                ) 
        model_dict = init_model(config)  
        if config.pretrain:
            for key, module in model_dict.items():
                if key not in ["C"]:
                    module.load_state_dict(torch.load(opj(args.save_dir, f"pretrain{key}.pth")))
                    if args.rank == 0:
                        print(f"Loaded pretrained weights for {key}")
        ##
        dist.barrier()
        if args.rank == 0:
            print(f"Rank {args.rank} starting finetuning for fold {fold}...")
        CIBYOL = MRI_CNNs(args,config,model_dict,train_loader,val_loader,test_loader=test_loader)
        CIBYOL._finetune() 
        dist.barrier()
    # Clean up
    dist.destroy_process_group()
    if args.rank == 0:
        print("Training complete.")
    ## Occlusion Sensitivity analysis 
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
    


if __name__=='__main__':
    main()
 