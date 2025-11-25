import os
import time
import shutil
import math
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

from metrics import METRICS
from others import set_seed,reinitialize_retrain,build_optimizer,adjust_learning_rate
from loss import GeneralizedSupervisedNTXenLoss,NTXentLoss
from pretrained import BYOL,SimSiam,SimCLR,MoCo,BarlowTwins,MAE,MAEViT,FinetuneWrapper

class BaseSolver:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(f"cuda:{args.gpu}") if args.gpu is not None else torch.device("cpu")

    def wrap_ddp(self, module):
        if self.args.distributed:
            return DDP(module.to(self.device), device_ids=[self.args.gpu], find_unused_parameters=False)
        return module.to(self.device)


class EarlyStopping:
    def __init__(self, save_dir, patience=20, mode='min'):
        self.save_dir = save_dir
        self.patience = patience
        self.mode = mode
        self.best_score = float('-inf') if mode == 'max' else float('inf')
        self.best_metrics = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, score, model_dict, model_name='pretrain', metrics=None):
        improved = (score < self.best_score) if self.mode == 'min' else (score > self.best_score)
        if improved:
            self.best_score = score
            self.counter = 0
            self.best_metrics = metrics if metrics is not None else None
            self.best_model_dict = model_dict
            self._save_best(model_name)
            print(f" New best {self.mode} score: {score:.6f} → saved")
        else:
            self.counter += 1
            if self.counter >= self.patience:
                print(f"Early stopping: no improvement in {self.patience} epochs")
                return True
        return False

    def _save_best(self, model_name):
        os.makedirs(self.save_dir, exist_ok=True)
        for key, module in self.best_model_dict.items():
            path = opj(self.save_dir, f"{model_name}_{key}.pth")
            state = module.module.state_dict() if hasattr(module, 'module') else module.state_dict()
            torch.save(state, path)
        print(f"Best model saved: {model_name}_B.pth etc.")

def pretrain_epoch(args,config,pretrain_loader,pretrainer, optim_dict):
    pretrainer.train() 
    total_loss = torch.tensor(0.0, device=args.gpu)
    total_samples = 0
    for X_,y_,meta_ in pretrain_loader: 
        X_, y_, meta_ = X_.cuda(args.gpu, non_blocking=True), y_.cuda(args.gpu, non_blocking=True), meta_.cuda(args.gpu, non_blocking=True)
        optim_dict.zero_grad()
        output = pretrainer(X_)
        loss = output[0] if isinstance(output, tuple) else output
        loss.backward()
        optim_dict.step() 
        if config.ssl_type == 'BYOL':
            if isinstance(pretrainer, DDP):
                pretrainer.module.update_teacher_net()
            else:
                pretrainer.update_teacher_net()
        total_loss += loss.item() * y_.shape[0]
        total_samples += y_.size(0)
    return total_loss / total_samples


def preval_epoch(args,preval_loader, pretrainer): 
    pretrainer.eval() 
    total_loss = torch.tensor(0.0, device=args.gpu)
    total_samples = 0
    with torch.no_grad():
        for X, y, meta in preval_loader:
            X, y, meta = X.cuda(args.gpu, non_blocking=True), y.cuda(args.gpu, non_blocking=True), meta.cuda(args.gpu, non_blocking=True)
            loss = pretrainer(X)
            total_loss += loss.item() * y.size(0)
            total_samples += y.size(0)
    return total_loss/total_samples

def train_epoch(args, loader, model, optimizer, criterion):
    model.train()
    total_loss = torch.tensor(0.0, device=args.gpu)
    total_samples = 0
    for X, y, meta in loader:
        X, y = X.to(args.gpu, non_blocking=True), y.to(args.gpu, non_blocking=True)
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        total_samples += y.size(0)
    return total_loss / total_samples


def val_epoch(args, loader, model, criterion):
    model.eval()
    total_loss = torch.tensor(0.0, device=args.gpu)
    total_samples = 0
    preds, labels = [], []
    with torch.no_grad():
        for X, y, meta in loader:
            X, y = X.to(args.gpu, non_blocking=True), y.to(args.gpu, non_blocking=True)
            logits = model(X)
            loss = criterion(logits, y)
            total_loss += loss.item() * y.size(0)
            total_samples += y.size(0)
            preds.append(logits)
            labels.append(y)
    return total_loss / total_samples, torch.cat(preds).contiguous(), torch.cat(labels).contiguous()
     

class MRIPRETRAIN(BaseSolver):  
    def __init__(self,args,config,model_dict,pretrain_loader,preval_loader=None):
        super().__init__(args)
        self.config = config
        self.model_dict = model_dict
        self.pretrain_loader = pretrain_loader
        self.preval_loader = preval_loader
 
    def _extract_backbone(self, pretrainer):
        raw_model = pretrainer.module if self.args.distributed else pretrainer
        if self.config.ssl_type in ['MAE', 'MAEViT']:
            return {'B': raw_model.get_backbone()}
        return None

    def run_pretrain(self):
        pre_optim = build_optimizer(self.model_dict, self.config, stage='pretrain')
        pre_scheduler = None
        if self.config.ssl_type in ['MAE', 'MAEViT']:
            ModelClass = MAE if self.config.ssl_type == 'MAE' else MAEViT
            pretrainer = ModelClass(self.config).to(self.device)
        else:
            ssl_builders = {
                'BYOL': BYOL,
                'SimSiam': SimSiam,
                'SimCLR': SimCLR,
                'MoCo': MoCo,
                'BarlowTwins': BarlowTwins,
            }
            builder = ssl_builders.get(self.config.ssl_type)
            if not builder:
                raise ValueError(f"Unknown SSL type: {self.config.ssl_type}")
            pretrainer = builder(self.model_dict).to(self.device)
        pretrainer = self.wrap_ddp(pretrainer)
        if self.preval_loader is not None:
            self.early_stopper = EarlyStopping(patience=self.config.pretrain_patience,save_dir=self.args.save_dir,mode='min')
        stop_signal = torch.tensor(0.0).to(self.args.gpu)
        for epoch in range(self.config.pretrain_epochs):
            if self.args.distributed:
                self.pretrain_loader.sampler.set_epoch(epoch)
            adjust_learning_rate(pre_optim, epoch, self.config, stage='pretrain')
            pretrain_loss = pretrain_epoch(self.args,self.config,self.pretrain_loader, pretrainer, pre_optim)
            if self.args.distributed:
                dist.all_reduce(pretrain_loss, op=dist.ReduceOp.SUM)
            log_msg = f"Epoch [{epoch+1}/{self.config.pretrain_epochs}] Pretrain Loss: {pretrain_loss.item():.6f}"
            # Validation + early stopping
            if self.preval_loader is not None:
                preval_loss = preval_epoch(self.args,self.preval_loader,pretrainer)
                if self.args.distributed:
                    dist.all_reduce(preval_loss, op=dist.ReduceOp.SUM)
                log_msg += f" | Preval Loss: {preval_loss.item():.6f}"
                if self.args.rank == 0:
                    print(log_msg)
                    backbone = self._extract_backbone(pretrainer)
                    if backbone is not None:
                        self.model_dict['B'] = backbone
                    # Early stopping check
                    should_stop = self.early_stopper(preval_loss.item(), self.model_dict,model_name='pretrain')
                    if should_stop:
                        stop_signal.fill_(1.0)
                if self.args.distributed:
                    dist.broadcast(stop_signal, src=0)
                if stop_signal.item() == 1.0:
                    if self.args.rank == 0:
                        print(f"Early stopping triggered at epoch {epoch+1}")
                    break
            else:
                if self.args.rank == 0:
                    print(log_msg)
                
            if pre_scheduler is not None:
                if isinstance(pre_scheduler, dict):
                    for key in pre_scheduler:
                        pre_scheduler[key].step()
                else:
                    pre_scheduler.step()

        # if self.args.rank == 0 and self.preval_loader is None:
        #     extracted_backbone = self._extract_backbone(pretrainer) if self.config.ssl_type in ['MAE', 'MAEViT'] else None
        #     if extracted_backbone is not None:
        #         self.model_dict['B'] = extracted_backbone['B']
        #     backbone_path = opj(self.save_dir, "pretrainB.pth")
        #     if os.path.exists(backbone_path):
        #         os.remove(opj(backbone_path))
        #     torch.save(self.model_dict['B'].state_dict(), backbone_path)
        #     print(f"Final backbone saved to {backbone_path}")

        if self.args.distributed:
            dist.barrier()
        if self.args.rank == 0:
            print(f"Pretraining completed. Best model saved in {self.args.save_dir}")

class MRIFINTUNE(BaseSolver):  
    def __init__(self,args,config,model_dict,train_loader, val_loader, test_loader=None,fold_dir=None):
        super().__init__(args)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.model_dict = model_dict
        self.fold_dir = fold_dir
        self.metrics = {m: METRICS[m] for m in args.metrics} 
        self.criterion = nn.BCEWithLogitsLoss(reduction='mean') 
        self.early_stopper = EarlyStopping(patience=self.config.finetune_patience,save_dir=self.fold_dir,mode='min')

    def run_finetune(self):
        if self.config.frozen:
            print("Freezing all layers except the last one")
            self._init_freeze()
        finetuner = FinetuneWrapper(self.model_dict)
        finetuner = self.wrap_ddp(finetuner)
        ft_optimizer = build_optimizer(self.model_dict, self.config, stage='finetune')
        ft_scheduler = None
        stop_signal = torch.tensor(0.0, device=self.device)
        self.history = {'train_loss': [], 'val_loss': [], 'metrics': []}
        for epoch in range(self.config.finetune_epochs): 
            if self.args.distributed:
                self.train_loader.sampler.set_epoch(epoch)
            adjust_learning_rate(ft_optimizer, epoch, self.config, stage='finetune')

            train_loss = train_epoch(self.args,self.train_loader, finetuner, ft_optimizer, self.criterion)
            val_loss,preds,labels = val_epoch(self.args,self.val_loader, finetuner, self.criterion)
            # Reduce losses
            if self.args.distributed:
                dist.all_reduce(train_loss, op=dist.ReduceOp.SUM)
                dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
                train_loss /= self.args.world_size
                val_loss /= self.args.world_size
            # Gather predictions
            if self.args.distributed:
                preds_list = [torch.zeros_like(preds) for _ in range(self.args.world_size)]
                labels_list = [torch.zeros_like(labels) for _ in range(self.args.world_size)]
                dist.all_gather(preds_list, preds)
                dist.all_gather(labels_list, labels)
                all_preds = torch.cat(preds_list)
                all_labels = torch.cat(labels_list)
            else:
                all_preds, all_labels = preds, labels

            if self.args.rank == 0:
                probs = torch.sigmoid(all_preds)
                y_pred = (probs > 0.5).float()
                metrics = {name: fn(all_preds, all_labels) for name, fn in self.metrics.items()}
                lrs = [pg['lr'] for pg in ft_optimizer.param_groups]
                log_str = (
                    f"Epoch [{epoch+1}/{self.config.finetune_epochs}] "
                    f"LR: {lrs[0]:.2e} "
                    f"Train Loss: {train_loss.item():.4f} "
                    f"Val Loss: {val_loss.item():.4f} | "
                    + " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
                )
                print(log_str, flush=True)

                # Record
                self.history['train_loss'].append(train_loss.item())
                self.history['val_loss'].append(val_loss.item())
                self.history['metrics'].append({k: v.item() if torch.is_tensor(v) else v for k, v in metrics.items()})

                # Early stopping
                should_stop = self.early_stopper(val_loss.item(), self.model_dict,model_name='finetune', metrics=metrics)
                if should_stop:
                    stop_signal.fill_(1.0)

            # Sync stop signal
            if self.args.distributed:
                dist.broadcast(stop_signal, src=0)
            if stop_signal.item() == 1.0:
                break
        
            # scheduler
            if ft_scheduler is not None:
                if isinstance(ft_scheduler, dict):
                    for key in ft_scheduler:
                        ft_scheduler[key].step()
                else:
                    ft_scheduler.step()
        
        self._load_best_model(model_name='finetune')
        if self.args.rank == 0:
            self._save_results()
        if self.test_loader is not None:
            self._test()
        return self.history

    def _save_results(self):
        hist_path = opj(self.fold_dir,f'history.json')
        cfg_path = opj(self.fold_dir, f'config.json')
        with open(hist_path, 'w') as f:
            json.dump(self.history, f, indent=4)
        with open(cfg_path, 'w') as f:
            json.dump(self.config.to_dict(), f, indent=4)

    def _load_best_model(self,model_name='finetune'): 
        if self.args.rank != 0 and self.args.distributed:
            return
        print("Loading best model for testing...")
        try:
            for key, module in self.model_dict.items():
                map_location = {'cuda:0': f'cuda:{self.args.gpu}'}
                module.load_state_dict(torch.load(opj(self.fold_dir, f"{model_name}_{key}.pth"),
                    map_location=map_location,weights_only=True))
                if self.args.rank == 0:
                    print(f"Loaded finetuned weights for {key}")
        except Exception as e:
            print(f"Could not load best model: {e}")


    def _init_freeze(self):
        for p in self.model_dict['B'].parameters():
            p.requires_grad = False

    def _test(self):
        finetuner = FinetuneWrapper(self.model_dict)
        finetuner = self.wrap_ddp(finetuner)
        val_loss, preds, labels = val_epoch(self.args, self.test_loader, finetuner, self.criterion)

        if self.args.distributed:
            preds_list = [torch.zeros_like(preds) for _ in range(self.args.world_size)]
            labels_list = [torch.zeros_like(labels) for _ in range(self.args.world_size)]
            dist.all_gather(preds_list, preds)
            dist.all_gather(labels_list, labels)
            preds = torch.cat(preds_list)
            labels = torch.cat(labels_list)

        if self.args.rank == 0:
            probs = torch.sigmoid(preds)
            y_pred = (probs > 0.5).float()
            test_metrics = {name: fn(preds, labels) for name, fn in self.metrics.items()}
            metrics_str = " | ".join(f"{k}: {v:.4f}" for k, v in test_metrics.items())
            print(f"\nFINAL TEST RESULTS → {metrics_str}\n")


  





