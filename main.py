
import os
from os.path import join as opj
import builtins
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

##
from config import Config  
from processing import MRIDataset,Pretrain_MRIDataset,Loading_data,Loading_pretrain_data,load_nifti
from others import set_seed, reconstruct_brain,relevance_per_area,init_model,init_premodel,loading_altas, model_summary
from init import parse_arguments
from scripts import MRIPRETRAIN,MRIFINTUNE
from occlusion import occlusion_sensitivity_analysis,occlusion_area_analysis


def main():
    args = parse_arguments()  # You could provide default args here
    config = Config()
    print(f'[args]:{args}')
    print(f'[Config]: {config.to_dict()}')

    if "WORLD_SIZE" in os.environ:
        args.world_size = int(os.environ["WORLD_SIZE"])
    args.distributed = args.world_size > 1
    ngpus_per_node = torch.cuda.device_count()
    per_gpu_batch_size = config.batch_size // args.world_size
    assert config.batch_size % args.world_size == 0, f"Global batch size {config.batch_size} must be divisible by world_size {args.world_size}"

    if args.distributed:
        if args.local_rank != -1:  # for torch.distributed.launch
            args.rank = args.local_rank
            args.gpu = args.local_rank
        elif "SLURM_PROCID" in os.environ:  # for slurm scheduler
            args.rank = int(os.environ["SLURM_PROCID"])
            args.gpu = args.rank % torch.cuda.device_count()
        dist.init_process_group(backend=args.dist_backend, init_method='env://',world_size=args.world_size, rank=args.rank)
        # for reproducibility
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # suppress printing if not on master process
    if args.rank!=0:
        def print_pass(*args):
            pass
        builtins.print = print_pass
    
    ## Set seed
    set_seed(config.base_seed + args.rank)
    ## Loading atlas
    area_masks, area_names = loading_altas(args)
    if config.run_pretrain:
        ## Loading pretrain data 
        pre_file_paths, pre_y, pre_meta = Loading_pretrain_data(args, config)
        print(f"[Rank {args.rank}] Number of pretraining subjects: {len(pre_file_paths)}")
        if config.ssl_val:
            index_tr, index_te = train_test_split(np.arange(len(pre_file_paths)),train_size=0.8, test_size=0.2, shuffle=True, random_state=config.base_seed)
            pretrain_dataset = Pretrain_MRIDataset(config,file_paths=np.array(pre_file_paths)[index_tr],labels=pre_y[index_tr],meta=pre_meta[index_tr],mode='train')
            preval_dataset = Pretrain_MRIDataset(config,file_paths=np.array(pre_file_paths)[index_te],labels=pre_y[index_te],meta=pre_meta[index_te],mode='val')
            pretrain_sampler = torch.utils.data.distributed.DistributedSampler(
                pretrain_dataset, num_replicas=args.world_size, rank=args.rank, shuffle=True)
            preval_sampler = torch.utils.data.distributed.DistributedSampler(
                preval_dataset, num_replicas=args.world_size, rank=args.rank, shuffle=False)
            pretrain_loader = DataLoader(pretrain_dataset, 
                                        per_gpu_batch_size, 
                                        sampler=pretrain_sampler,
                                        shuffle=False,
                                        pin_memory=True,
                                        num_workers=config.num_workers, 
                                        persistent_workers=True,
                                        #drop_last=True
                                    )  
            preval_loader = DataLoader(preval_dataset, 
                                    per_gpu_batch_size, 
                                    sampler=preval_sampler,
                                    shuffle=False,
                                    pin_memory=True,
                                    num_workers=config.num_workers, 
                                    persistent_workers=True,
                                    #drop_last=True
                                    )    
            torch.manual_seed(config.base_seed)
            premodel_dict = init_premodel(config) 
            solver = MRIPRETRAIN(args,config,premodel_dict,pretrain_loader,preval_loader)
            solver.run_pretrain()  
        else:
            pretrain_dataset = Pretrain_MRIDataset(config,file_paths=np.array(pre_file_paths),labels=pre_y,meta=pre_meta,mode='train')
            pretrain_sampler = torch.utils.data.distributed.DistributedSampler(
                pretrain_dataset, num_replicas=args.world_size, rank=args.rank, shuffle=True)
            pretrain_loader = DataLoader(pretrain_dataset, 
                                        per_gpu_batch_size, 
                                        sampler=pretrain_sampler,
                                        shuffle=False,
                                        pin_memory=True,
                                        num_workers=config.num_workers, 
                                        persistent_workers=True,
                                        #drop_last=True
                                    )  
            torch.manual_seed(config.base_seed)
            premodel_dict = init_premodel(config) 
            solver = MRIPRETRAIN(args,config,premodel_dict,pretrain_loader)
            solver.run_pretrain()   

    ## Loading data
    file_paths, y, meta = Loading_data(args, config)
    print(f"[Rank {args.rank}] Number of fine-tuning subjects: {len(file_paths)}")
    # index_trval, index_test = train_test_split(np.arange(len(file_paths)),train_size=0.8, test_size=0.2,shuffle=True, random_state=config.base_seed)
    # X_test_paths,y_test, meta_test = np.array(file_paths)[index_test], y[index_test], meta[index_test]
    # test_dataset = MRIDataset(config,file_paths=X_test_paths,labels=y_test,meta=meta_test,mode='test')
    # test_sampler = torch.utils.data.distributed.DistributedSampler(
    #     test_dataset, num_replicas=args.world_size, rank=args.rank, shuffle=False,drop_last=False)
    # test_loader = DataLoader(test_dataset, 
    #                         per_gpu_batch_size, 
    #                         sampler=test_sampler,
    #                         shuffle=False,
    #                         pin_memory=True,
    #                         num_workers=config.num_workers, 
    #                         persistent_workers=True
    #                         )  
 
    ## Cross-validation
    kf = KFold(n_splits=args.k, shuffle=True, random_state=config.base_seed)
    for fold, (train_index, val_index) in enumerate(kf.split(np.arange(len(file_paths)))):
        if args.rank == 0:
            print(f"--- Starting Fold {fold+1}/{args.k} ---")
        X_train_paths = np.array(file_paths)[train_index]
        X_val_paths = np.array(file_paths)[val_index]
        y_train, y_val = y[train_index], y[val_index]
        meta_train, meta_val = meta[train_index], meta[val_index]
        print(f"y_train.shape: {y_train.shape}, y_val.shape: {y_val.shape}")
        train_dataset = MRIDataset(config, X_train_paths, y_train, meta_train,mode='train')
        val_dataset = MRIDataset(config, X_val_paths, y_val, meta_val,mode='val')
        train_sampler_fold = torch.utils.data.distributed.DistributedSampler(
            train_dataset, num_replicas=args.world_size, rank=args.rank, shuffle=True)
        val_sampler_fold = torch.utils.data.distributed.DistributedSampler(
            val_dataset, num_replicas=args.world_size, rank=args.rank, shuffle=False)
        train_loader = DataLoader(train_dataset, 
                                per_gpu_batch_size, 
                                sampler=train_sampler_fold,
                                shuffle=False,
                                pin_memory=True,
                                num_workers=config.num_workers, 
                                persistent_workers=True
                                )  
        val_loader = DataLoader(val_dataset, 
                                per_gpu_batch_size, 
                                sampler=val_sampler_fold,
                                shuffle=False,
                                pin_memory=True,
                                num_workers=config.num_workers, 
                                persistent_workers=True
                                ) 
        torch.manual_seed(config.base_seed)
        model_dict = init_model(config)  
        if config.run_finetune:
            print("Using pretrained model")
            for key, module in model_dict.items():
                if key in ["B"]:
                    module.load_state_dict(torch.load(opj(args.save_dir, f"pretrain{key}.pth"),
                        map_location='cpu',weights_only=True))
                    if args.rank == 0:
                        print(f"Loaded pretrained weights for {key} to CPU")
        ##
        #model_summary(model_dict)
        fold_dir = os.path.join(args.save_dir, f'fold_{fold}')
        os.makedirs(fold_dir, exist_ok=True)
        solver = MRIFINTUNE(args, config, model_dict, train_loader, val_loader,fold_dir=fold_dir)
        solver.run_finetune() 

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
 