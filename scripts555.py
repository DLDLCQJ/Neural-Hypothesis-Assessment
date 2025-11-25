import os
import time
import shutil
import math
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, TensorDataset
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import get_scheduler 
from os.path import join as opj
import json

# from tqdm import tqdm
from metrics import METRICS
from others import set_seed,reinitialize_retrain,build_optimizer,adjust_learning_rate
from loss import GeneralizedSupervisedNTXenLoss,NTXentLoss
from pretrained import BYOL,SimSiam,SimCLR,MoCo,BarlowTwins,MAE,MAEViT,FinetuneWrapper

class Early_Stopping:
    def __init__(self, save_dir, patience=10, mode='min'):
        self.save_dir = save_dir
        self.patience = patience
        self.mode = mode
        self.best_score = float('-inf') if mode == 'max' else float('inf')
        self.best_metrics = None
        self.counter = 0
        self.early_stop = False 

    def __call__(self, val_score, model, model_name='pretrain',metrics=None):
        improved = (val_score > self.best_score if self.mode == 'max'
            else val_score < self.best_score)
        if improved:
            self.best_score = val_score
            self.best_metrics = metrics
            self.save_model(model, model_name)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

    def save_model(self, model,model_name):
        if isinstance(model, dict):
            for module in model:
                path = opj(self.save_dir, model_name + module + ".pth")
                if os.path.exists(path):
                    os.remove(path)
                torch.save(model[module].state_dict(), path)
        else:
            path = opj(self.save_dir, model_name + "B.pth")
            if os.path.exists(path):
                os.remove(path)
            torch.save(model.state_dict(), path)

     
class BaseSolver:
    def __init__(self, args, config, model_dict, save_dir):
        self.args = args
        self.config = config
        self.model_dict = model_dict
        self.save_dir = save_dir
        self.device = torch.device(f"cuda:{args.gpu}") if args.gpu is not None else torch.device("cpu")
        
    def save_checkpoint(self, epoch, metric, name="model"):
        if self.args.rank == 0:
            state = {
                'epoch': epoch,
                'metric': metric,
                'config': self.config.to_dict() if hasattr(self.config, 'to_dict') else self.config,
            }
            # Save state dicts for all modules in model_dict
            for key, module in self.model_dict.items():
                raw_module = module.module if isinstance(module, DDP) else module
                state[f'state_dict_{key}'] = raw_module.state_dict()
            
            path = opj(self.save_dir, f"{name}_checkpoint.pth")
            torch.save(state, path)
            
            # Save specific backbone for downstream
            if 'B' in self.model_dict:
                raw_backbone = self.model_dict['B'].module if isinstance(self.model_dict['B'], DDP) else self.model_dict['B']
                torch.save(raw_backbone.state_dict(), opj(self.save_dir, f"{name}_backbone.pth"))

    def wrap_ddp(self, module):
        if self.args.distributed:
            return DDP(
                module.to(self.device), 
                device_ids=[self.args.gpu], 
                find_unused_parameters=False
            )
        return module.to(self.device)

    def log(self, msg):
        if self.args.rank == 0:
            print(msg, flush=True)

import torch.distributed as dist

class MRI_Solver(BaseSolver):
    def __init__(self, args, config, model_dict, train_loader, val_loader=None):
        super().__init__(args, config, model_dict, args.save_dir)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = nn.BCEWithLogitsLoss() # For finetuning

    def run_pretrain(self):
        optimizer = build_optimizer(self.model_dict, self.config, stage='pretrain')
        # Wrapping SSL pretrain model
        if self.config.ssl_type == 'MAE':
            pretrainer = MAE(self.config).to(self.device)
        elif self.config.ssl_type == 'MAEViT':
            pretrainer = MAEViT(self.config).to(self.device)
        elif self.config.ssl_type == 'BYOL':
            pretrainer = BYOL(self.model_dict).to(self.device)
        elif self.config.ssl_type =='SimSiam':
            pretrainer = BYOL(self.model_dict).to(self.device)
        elif self.config.ssl_type =='SimCLR':
            pretrainer = SimCLR(self.model_dict).to(self.device)
        elif self.config.ssl_type =='MoCo':
            pretrainer = MoCo(self.model_dict).to(self.device)
        elif self.config.ssl_type =='BarlowTwins':
            pretrainer = BarlowTwins(self.model_dict).to(self.device)
        pretrainer = self.wrap_ddp(pretrainer)
        ## pretraining
        for epoch in range(self.config.pretrain_epochs):
            if self.args.distributed:
                self.train_loader.sampler.set_epoch(epoch)
            curr_lr = adjust_learning_rate(optimizer, epoch, self.config, stage='pretrain')
            train_loss = self._run_epoch(loader=self.train_loader, model=pretrainer, optimizer=optimizer, stage='pretrain')
            val_loss = 0.0
            if self.val_loader:
                val_loss = self._run_epoch(loader=self.val_loader, model=pretrainer, optimizer=None, stage='pretrain_val')
            self.log(f"Epoch [{epoch+1}/{self.config.pretrain_epochs}] "
                     f"LR: {curr_lr:.6f} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            # Checkpointing
            if (epoch + 1) % self.config.save_freq == 0:
                raw_model = pretrainer.module if self.args.distributed else pretrainer
                self.model_dict['B'] = raw_model.get_backbone() 
                self.save_checkpoint(epoch, train_loss, name="pretrain")

    def run_finetune(self):
        if self.config.frozen:
            for p in self.model_dict['B'].parameters():
                p.requires_grad = False
        finetuner = FinetuneWrapper(self.model_dict)
        finetuner = self.wrap_ddp(finetuner)
        optimizer = build_optimizer(self.model_dict, self.config, stage='finetune')
        for epoch in range(self.config.finetune_epochs):
            if self.args.distributed:
                self.train_loader.sampler.set_epoch(epoch)
            curr_lr = adjust_learning_rate(optimizer, epoch, self.config, stage='finetune')
            train_loss = self._run_epoch(self.train_loader, finetuner, optimizer, stage='finetune')
            val_loss = self._run_epoch(self.val_loader, finetuner, None, stage='finetune_val')
            self.log(f"FT Epoch [{epoch+1}] LR: {curr_lr:.6f} Train: {train_loss:.4f} Val: {val_loss:.4f}")

    def _run_epoch(self, loader, model, optimizer, stage):
        is_train = 'val' not in stage
        model.train() if is_train else model.eval()
        total_loss = torch.tensor(0.0).to(self.device)
        context = torch.enable_grad() if is_train else torch.no_grad()
        with context:
            for batch in loader:
                if len(batch) == 3:
                    X, y, meta = batch
                else:
                    X, y = batch
                X = X.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                
                if is_train:
                    optimizer.zero_grad()
                if stage == 'pretrain' or stage == 'pretrain_val':
                    output = model(X)
                    if isinstance(output, tuple):
                        loss = output[0] 
                    else:
                        loss = output  
                    if is_train and self.config.ssl_type == 'BYOL':
                        raw_model = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
                        raw_model.update_teacher_net()
                        
                else: # Finetune
                    preds = model(X)
                    loss = self.criterion(preds, y)
                if loss.numel() > 1:
                    loss = loss.mean()
                
                if is_train:
                    loss.backward()
                    optimizer.step()
                
                total_loss += loss.item() * X.size(0)

        if self.args.distributed:
            dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
            total_loss /= self.args.world_size
            
        return total_loss / len(loader.dataset)