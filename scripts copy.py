import os
import time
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
from others import set_seed,reinitialize_retrain,init_preoptim,init_optim
from loss import GeneralizedSupervisedNTXenLoss,NTXentLoss
from pretrained import BYOL,SimSiam,SimCLR,MoCo,BarlowTwins,MAE,MAEViT,FinetuneWarpper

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

def pretrain_epoch_mae(args, config, pretrain_loader, pretrainer, optimizer):
    pretrainer.train() 
    train_loss = torch.tensor(0.0).to(args.gpu)
    for X_, y_, meta_ in pretrain_loader: 
        X_, y_, meta_ = X_.cuda(args.gpu, non_blocking=True), y_.cuda(args.gpu, non_blocking=True), meta_.cuda(args.gpu, non_blocking=True)
        optimizer.zero_grad()
        loss = pretrainer(X_) 
        if loss.numel() > 1:
            loss = loss.mean()
        loss.backward()
        optimizer.step() 
        train_loss += loss.item() * y_.shape[0]
    return train_loss / len(pretrain_loader.dataset)

def pretrain_epoch_maevit(args, config, pretrain_loader, pretrainer, optimizer):
    pretrainer.train() 
    train_loss = torch.tensor(0.0).to(args.gpu)
    for X_, y_, meta_ in pretrain_loader: 
        X_ = X_.cuda(args.gpu, non_blocking=True)
        optimizer.zero_grad()
        loss, pred_patches, mask = pretrainer(X_) 
        loss.backward()
        optimizer.step() 
        train_loss += loss.item() * y_.shape[0]
    return train_loss / len(pretrain_loader.dataset)

def preval_epoch_maevit(args,preval_loader, pretrainer): 
    pretrainer.eval() 
    val_loss = torch.tensor(0.0).to(args.gpu)
    with torch.no_grad():
        for X, y, meta in preval_loader:
            X, y, meta = X.cuda(args.gpu, non_blocking=True), y.cuda(args.gpu, non_blocking=True), meta.cuda(args.gpu, non_blocking=True)
            loss, pred_patches, mask = pretrainer(X)
            val_loss += loss.item() * y.shape[0]
    return val_loss/len(preval_loader.dataset)

def pretrain_epoch(args,config,pretrain_loader,pretrainer, optim_dict):
    pretrainer.train() 
    train_loss = torch.tensor(0.0).to(args.gpu)
    for X_,y_,meta_ in pretrain_loader: 
        X_, y_, meta_ = X_.cuda(args.gpu, non_blocking=True), y_.cuda(args.gpu, non_blocking=True), meta_.cuda(args.gpu, non_blocking=True)
        optim_dict["P"].zero_grad()
        loss = pretrainer(X_)
        if loss.numel() > 1:
            loss = loss.mean()
        loss.backward()
        optim_dict["P"].step() 
        if config.ssl_type == 'BYOL':
            if isinstance(pretrainer, DDP):
                pretrainer.module.update_teacher_net()
            else:
                pretrainer.update_teacher_net()
        train_loss += loss.item() * y_.shape[0]
    return train_loss/len(pretrain_loader.dataset)  


def preval_epoch(args,preval_loader, pretrainer): 
    pretrainer.eval() 
    val_loss = torch.tensor(0.0).to(args.gpu)
    with torch.no_grad():
        for X, y, meta in preval_loader:
            X, y, meta = X.cuda(args.gpu, non_blocking=True), y.cuda(args.gpu, non_blocking=True), meta.cuda(args.gpu, non_blocking=True)
            loss = pretrainer(X)
            if loss.numel() > 1:
                loss = loss.mean()
            val_loss += loss.item() * y.shape[0]
    return val_loss/len(preval_loader.dataset)

def train_epoch(args,loader, finetuner, optim_dict,criterion):
    finetuner.train() 
    train_loss = torch.tensor(0.0).to(args.gpu)
    for X_,y_,meta_ in loader:  
        X_, y_, meta_ = X_.cuda(args.gpu, non_blocking=True), y_.cuda(args.gpu, non_blocking=True), meta_.cuda(args.gpu, non_blocking=True)
        optim_dict['F'].zero_grad() 
        out= finetuner(X_)
        loss = criterion(out, y_)
        if loss.numel() > 1:
            loss = loss.mean()
        loss.backward()
        optim_dict['F'].step() 
        train_loss += loss.item() * y_.shape[0]
    return train_loss/len(loader.dataset) 

def val_epoch(args,loader,finetuner, criterion):
    finetuner.eval()  
    val_loss = torch.tensor(0.0).to(args.gpu)
    preds,labels = [], []
    with torch.no_grad():
        for X, y, meta in loader:
            X, y, meta = X.cuda(args.gpu, non_blocking=True), y.cuda(args.gpu, non_blocking=True), meta.cuda(args.gpu, non_blocking=True)
            out= finetuner(X)
            loss = criterion(out, y)
            val_loss += loss.item() * y.shape[0]
            preds.append(out)
            labels.append(y)
        return val_loss/len(loader.dataset) ,torch.cat(preds).contiguous(),torch.cat(labels).contiguous()
     


class PREMRI_CNNs:  
    def __init__(self,args,config,model_dict,pretrain_loader,preval_loader=None,sampler=None):
        self.pretrain_loader = pretrain_loader
        self.preval_loader = preval_loader
        self.save_dir = args.save_dir
        self.args = args
        self.config = config
        self.model_dict = model_dict

    def _pretrain(self):
        if self.config.ssl_type in ['MAE', 'MAEViT']:
            ModelClass = MAE if self.config.ssl_type == 'MAE' else MAEViT
            pretrainer = ModelClass(self.config).to(self.args.gpu)
            pre_optim = torch.optim.AdamW(pretrainer.parameters(), lr=self.config.lr_p)
            pre_scheduler = torch.optim.lr_scheduler.StepLR(pre_optim, self.config.step_size_scheduler, self.config.gamma_scheduler)
        else:
            if self.config.ssl_type =='BYOL':
                pretrainer = BYOL(self.model_dict)
            elif self.config.ssl_type =='SimSiam':
                pretrainer = BYOL(self.model_dict)
            elif self.config.ssl_type =='SimCLR':
                pretrainer = SimCLR(self.model_dict)
            elif self.config.ssl_type =='MoCo':
                pretrainer = MoCo(self.model_dict)
            elif self.config.ssl_type =='BarlowTwins':
                pretrainer = BarlowTwins(self.model_dict)
            pre_optim = init_preoptim(self.config,self.model_dict)
            pre_scheduler = {key: torch.optim.lr_scheduler.StepLR(optimizer=optimizer, gamma=self.config.gamma_scheduler, step_size=self.config.step_size_scheduler) for key, optimizer in pre_optim.items()}
        
        if self.args.distributed:
            if self.args.gpu is not None:
                torch.cuda.set_device(self.args.gpu)
                pretrainer.cuda(self.args.gpu)
                pretrainer = DDP(pretrainer, device_ids=[self.args.gpu], find_unused_parameters=False)
                pretrainer_without_ddp = pretrainer.module
            else:
                pretrainer.cuda()
                pretrainer = DDP(pretrainer)
                pretrainer_without_ddp = pretrainer.module

        if self.preval_loader is not None:
            early_stopping = Early_Stopping(self.save_dir, patience=self.config.patience, mode='min')
            stop_signal = torch.tensor(0.0).to(self.args.gpu)

        for epoch in range(self.config.pretrain_epochs):
            self.pretrain_loader.sampler.set_epoch(epoch)
            if self.config.ssl_type == 'MAE':
                pretrain_loss = pretrain_epoch_mae(self.args, self.config, self.pretrain_loader, pretrainer, pre_optim)
            elif self.config.ssl_type == 'MAEViT':
                pretrain_loss = pretrain_epoch_maevit(self.args, self.config, self.pretrain_loader, pretrainer, pre_optim)
            else:
                pretrain_loss = pretrain_epoch(self.args,self.config,self.pretrain_loader, pretrainer, pre_optim)

            if self.args.distributed:
                dist.all_reduce(pretrain_loss, op=dist.ReduceOp.SUM)
                pretrain_loss /= self.args.world_size
           
            if self.preval_loader is not None:
                if self.config.ssl_type == 'MAEViT':
                    preval_loss = preval_epoch_maevit(self.args,self.preval_loader,pretrainer)
                else:
                    preval_loss = preval_epoch(self.args,self.preval_loader,pretrainer)
                dist.all_reduce(pretrain_loss, op=dist.ReduceOp.SUM)
                dist.all_reduce(preval_loss, op=dist.ReduceOp.SUM)
                pretrain_loss /= self.args.world_size
                preval_loss /= self.args.world_size
                if self.args.rank == 0:
                    print("Epoch [{}/{}] Pretraining loss = {:.4f}\t Prevalidation loss = {:.4f}\t".format(
                            epoch+1, self.config.pretrain_epochs, pretrain_loss, preval_loss))
                    if self.config.ssl_type in ['MAE', 'MAEViT']:
                        raw_model = pretrainer.module if self.args.distributed else pretrainer
                        self.model_dict = {'B': raw_model.get_backbone()}
                    if early_stopping(preval_loss, self.model_dict, model_name='pretrain'):
                        print(f"Early stopping at epoch {epoch+1}")
                        stop_signal.fill_(1.0)
                dist.broadcast(stop_signal, src=0)
                if stop_signal.item() == 1.0:
                    break
            else:
                if self.args.rank == 0:
                    print(f"Epoch [{epoch+1}/{self.config.pretrain_epochs}] Pretraining loss = {pretrain_loss.item():.4f}")
            if isinstance(pre_scheduler, dict):
                for key in pre_scheduler:
                    pre_scheduler[key].step()
            else:
                pre_scheduler.step()

        if self.args.rank == 0 and self.preval_loader is None:
            if self.config.ssl_type in ['MAE', 'MAEViT']:
                raw_model = pretrainer.module if self.args.distributed else pretrainer
                self.model_dict = {'B': raw_model.get_backbone()}
            ##
            backbone_path = opj(self.save_dir, "pretrainB.pth")
            if os.path.exists(backbone_path):
                os.remove(opj(backbone_path))
            torch.save(self.model_dict['B'].state_dict(), backbone_path)
            print(f"Final backbone saved to {backbone_path}")
        if self.args.distributed:
            dist.barrier()

class MRI_CNNs:  
    def __init__(self,args,config,model_dict,train_loader, val_loader, test_loader=None,fold_dir=None):
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.metrics = {m: METRICS[m] for m in args.metrics} 
        self.fold_dir = fold_dir
        self.label_file = args.label_file
        self.args = args
        self.config = config
        self.model_dict = model_dict

    def _finetune(self):
        if self.config.frozen:
            print("Freezing all layers except the last one")
            self._init_freeze()
        finetuner = FinetuneWrapper(self.model_dict)
        ft_optimizer = init_optim(self.config,self.model_dict)
        ft_scheduler = {key: torch.optim.lr_scheduler.StepLR(optimizer=optimizer, gamma=self.config.gamma_scheduler, step_size=self.config.step_size_scheduler) for key, optimizer in ft_optimizer.items()}
       
        # lr_func = lambda epoch: min(
        #     (epoch + 1) / (self.config.warmup_epochs + 1e-8),
        #     0.5 * (math.cos(epoch / self.config.scaling_factor * math.pi) + 1),
        #     )
        # ft_scheduler = {key: torch.optim.lr_scheduler.LambdaLR(
        #                 optimizer=optimizer, 
        #                 lr_lambda=lr_func,
        #                 ) for key, optimizer in ft_optimizer.items()}
        if self.args.distributed:
            torch.cuda.set_device(self.args.gpu)
            finetuner.cuda(self.args.gpu)
            find_unused = self.config.frozen
            finetuner = DDP(finetuner, device_ids=[self.args.gpu], find_unused_parameters=find_unused) # True: resolving deadlocks caused by parameters that don't receive gradients
        self.criterion = nn.BCEWithLogitsLoss(reduction='mean') 
        early_stopping = Early_Stopping(self.fold_dir, patience=self.config.patience, mode='min')
        stop_signal = torch.tensor(0.0).to(self.args.gpu)
        self.history = {'train_loss': [], 'val_loss': [], 'metrics': []}
        for epoch in range(self.config.finetune_epochs): 
            self.train_loader.sampler.set_epoch(epoch)
            train_loss = train_epoch(self.args,self.train_loader, finetuner, ft_optimizer, self.criterion)
            val_loss,preds,labels = val_epoch(self.args,self.val_loader, finetuner, self.criterion)
            dist.all_reduce(train_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
            train_loss /= self.args.world_size
            val_loss /= self.args.world_size
            preds_list = [torch.zeros_like(preds) for _ in range(self.args.world_size)]
            labels_list = [torch.zeros_like(labels) for _ in range(self.args.world_size)]
            dist.all_gather(preds_list, preds)
            dist.all_gather(labels_list, labels)
            ## logging 
            if self.args.rank == 0:
                all_preds = torch.cat(preds_list)
                all_labels = torch.cat(labels_list)
                y_pred = torch.sigmoid(all_preds) > 0.5
                #print(all_preds,y_pred.float(),all_labels) 
                all_metrics = {name: metric(all_preds, all_labels) for name, metric in self.metrics.items()}
                current_lrs = [param_group['lr'] for param_group in ft_optimizer['F'].param_groups]
                print(f"Epoch [{epoch+1}/{self.config.finetune_epochs}] LRs: {current_lrs}"
                    f"Train Loss: {train_loss.item():.4f} | "
                    f"Val Loss: {val_loss.item():.4f} | "
                    f"{' | '.join([f'{k}: {v:.4f}' for k,v in all_metrics.items()])}", flush=True)
                self.history['train_loss'].append(train_loss.item())
                self.history['val_loss'].append(val_loss.item())
                metrics_to_save = {name: m.item() if isinstance(m, torch.Tensor) else m 
                                   for name, m in all_metrics.items()}
                self.history['metrics'].append(metrics_to_save)
    
                if early_stopping(val_loss, self.model_dict, model_name='finetune',metrics=metrics_to_save):
                    print(f"Early stopping at epoch {epoch+1}")
                    print(f"Best metrics: {early_stopping.best_metrics}")
                    stop_signal.fill_(1.0)
            # All ranks participate in broadcast
            dist.broadcast(stop_signal, src=0)
            if stop_signal.item() == 1.0:
                break   
  
            # scheduler
            if isinstance(ft_scheduler, dict):
                for key in ft_scheduler:
                    ft_scheduler[key].step()
            else:
                ft_scheduler.step()
        
        self._load_model(model_name='finetune') 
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

    def _load_model(self,model_name): 
        try:
            for key, module in self.model_dict.items():
                map_location = {'cuda:0': f'cuda:{self.args.gpu}'}
                module.load_state_dict(torch.load(opj(self.fold_dir, f"finetune{key}.pth"),
                    map_location=map_location,weights_only=True))
                if self.args.rank == 0:
                    print(f"Loaded finetuned weights for {key}")
        except Exception as e:
            print(f"Could not load best model: {e}")


    def _init_freeze(self):
        for p in self.model_dict['B'].parameters():
            p.requires_grad = False

    def _test(self):
        finetuner = FinetuneModel(self.model_dict)
        finetuner.to(self.args.gpu)
        val_loss,preds,labels = val_epoch(self.args,self.test_loader,finetuner, self.criterion)
        preds_list = [torch.zeros_like(preds) for _ in range(self.args.world_size)]
        labels_list = [torch.zeros_like(labels) for _ in range(self.args.world_size)]
        dist.all_gather(preds_list, preds)
        dist.all_gather(labels_list, labels)
        if self.args.rank == 0:
            all_preds = torch.cat(preds_list)
            all_labels = torch.cat(labels_list)
            y_pred = torch.sigmoid(all_preds) > 0.5
            print(all_preds, y_pred.float(), all_labels)
            test_metrics = {name: fn(all_preds, all_labels) for name, fn in self.metrics.items()}
            metrics_str = '\t'.join(f"{k}={v:.4f}" for k, v in test_metrics.items())
            print(f"Test metrics: {metrics_str}")


  





