import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, TensorDataset
from transformers import get_scheduler 
from os.path import join as opj
import json

from metrics import METRICS
 
class Early_Stopping:
    def __init__(self, patience=10, model_path=None, mode='min'):
        self.patience = patience
        self.model_path = model_path
        self.mode = mode
        self.best_score = float('-inf') if mode == 'max' else float('inf')
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_score, model):
        improved = (val_score > self.best_score if self.mode == 'max'
            else val_score < self.best_score)

        if improved:
            self.best_score = val_score
            self.save_model(model)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop

    def save_model(self, model):
        """Saves the model state to the specified path.""" 
        if self.model_path is not None:
            if os.path.exists(self.model_path):
                os.remove(self.model_path)
            torch.save(model.state_dict(), self.model_path)

class MRI_CNNs: 
    def __init__(self,args,config,model,train_loader, val_loader, test_loader=None):
        self.model = model.to(args.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        if test_loader is not None:
            self.test_loader = test_loader
        self.device = args.device
        self.metrics = {m: METRICS[m] for m in args.metrics}
        self.save_dir = args.save_dir
        self.label_file = args.label_file
        self.args = args
        self.config = config
        self.model.max_step = self.config.num_epochs * len(self.train_loader)
        self.pretrain_path = opj(self.save_dir, "pretrain_best.pth")
        self.finetune_path = opj(self.save_dir, "finetune_best.pth") 

    def _pretrain(self):
        early_stopping = Early_Stopping(patience=self.config.patience, model_path=self.pretrain_path,mode='min')
        optimizer = optim.Adam(self.model.parameters(), lr=self.config.pre_lr, weight_decay=self.config.weight_decay)
        scheduler = lr_scheduler.StepLR(optimizer, gamma=self.config.gamma_scheduler,step_size=self.config.step_size_scheduler)
        num_training_steps = self.config.num_epochs * len(self.train_loader)
        num_warmup_steps = int(num_training_steps * self.config.lr_scheduler_warmup_ratio)
        self.history = {'train_loss': [], 'val_loss': [], 'metrics': []}
        for epoch in range(self.config.num_epochs): 
            ## Training step
            self.model.train() 
            train_loss = 0.0
            for i, (X_,y_,meta_) in enumerate(self.train_loader): 
                X_, y_, meta_ = X_.to(self.device), y_.to(self.device), meta_.to(self.device)
                optimizer.zero_grad()
                loss = self.model(X_,meta=meta_)
                loss.backward()
                optimizer.step()
                ## EMA update
                self.model.update_teacher_net()
                train_loss += loss.item()/ len(self.train_loader) 
            ## Validation step
            self.model.eval() 
            val_loss = 0.0
            with torch.no_grad():
                for X, y,meta in self.val_loader:
                    X, y, meta = X.to(self.device), y.to(self.device), meta.to(self.device)
                    loss = self.model(X,meta=meta)
                    val_loss += loss.item() / len(self.val_loader)
            # scheduler
            scheduler.step() 
            # early_stopping
            if early_stopping(val_loss, self.model):
                print(f"Early stopping at epoch {epoch+1}")
                break
            ## Statistic results
            print("Epoch [{}/{}] Training loss = {:.4f}\t Validation loss = {:.4f}\t".format(
                epoch+1, self.config.num_epochs, train_loss, val_loss))
        # Loading and saving
        self._load_model(self.pretrain_path) 

    def _finetune(self):
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.config.lr, weight_decay=self.config.weight_decay)
        scheduler = lr_scheduler.StepLR(optimizer, gamma=self.config.gamma_scheduler,step_size=self.config.step_size_scheduler)
        criterion = nn.BCEWithLogitsLoss(reduction='mean') 
        early_stopping = Early_Stopping(patience=self.config.finetune_patience, model_path=self.finetune_path,mode='min')
        num_training_steps = self.config.num_epochs * len(self.train_loader)
        num_warmup_steps = int(num_training_steps * self.config.lr_scheduler_warmup_ratio)
        self.history = {'train_loss': [], 'val_loss': [], 'metrics': []}
        for epoch in range(self.config.num_epochs): 
            ## Training step
            self.model.train()  
            train_loss = 0.0  
            for X_,y_,meta_ in self.train_loader:
                X_, y_, meta_ = X_.to(self.device), y_.to(self.device), meta_.to(self.device)
                optimizer.zero_grad()
                output = self.model(X_, meta=meta_)
                loss = criterion(output, y_)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()/ len(self.train_loader) 

            ## Validation step
            self.model.eval()  
            val_loss = 0.0
            with torch.no_grad():
                preds,labels = [], []
                for X, y,meta in self.val_loader:
                    X, y, meta = X.to(self.device), y.to(self.device), meta.to(self.device)
                    output = self.model(X, meta=meta)
                    loss = criterion(output, y)
                    val_loss += loss.item() / len(self.val_loader)
                    preds.append(output)
                    labels.append(y)
            # logging
            preds = torch.cat(preds)
            labels = torch.cat(labels)
            all_metrics = dict()
            for name, metric in self.metrics.items():
                all_metrics[name] = metric(preds, labels)
            all_metrics_str = "\t".join(["{}={:.2f}".format(name, m) for (name, m)in all_metrics.items()])
            print("Epoch [{}/{}] Training loss = {:.4f}\t Validation loss = {:.4f}\t".format(
                epoch+1, self.config.num_epochs, train_loss, val_loss)+all_metrics_str,flush=True)
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['metrics'].append(all_metrics)
            # scheduler
            scheduler.step()
            ##early_stopping
            if early_stopping(val_loss, self.model):
                print(f"Early stopping at epoch {epoch+1}")
                break

        # Loading and saving
        self._load_model(self.finetune_path) 
        self._save_results()
        if self.test_loader is not None:
            self._test()
        return self.history

    def _save_results(self):
        hist_path = opj(self.save_dir,f'history.json')
        cfg_path = opj(self.save_dir, 'config.json')
        with open(hist_path, 'w') as f:
            json.dump(self.history, f, indent=4)
        with open(cfg_path, 'w') as f:
            json.dump(self.config.to_dict(), f, indent=4)

    def _load_model(self,model_path):
        try:
            self.model.load_state_dict(torch.load(model_path))
            print(f"Loaded best model from {model_path}")
        except Exception as e:
            print(f"Could not load best model: {e}")

    def _test(self):
        self.model.eval()
        all_preds, all_labels = [], [] 
        with torch.no_grad():
            for X, y, meta in self.test_loader:
                X, y, meta = X.to(self.device), y.to(self.device), meta.to(self.device)
                output = self.model(X, meta=meta)
                all_preds.extend(output)
                all_labels.extend(y)
        preds = torch.cat(all_preds)
        labels = torch.cat(all_labels)
        test_metrics = {name: fn(preds, labels) for name, fn in self.metrics.items()}
        metrics_str = '\t'.join(f"{k}={v:.4f}" for k, v in test_metrics.items())
        print(f"Test metrics: {metrics_str}")


  





