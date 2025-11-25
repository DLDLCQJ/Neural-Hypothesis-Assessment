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

# from tqdm import tqdm
from metrics import METRICS
from others import reinitialize_retrain, init_optim
from loss import GeneralizedSupervisedNTXenLoss,NTXentLoss
from pretrained import get_pretrain

class Early_Stopping:
    def __init__(self, save_dir, patience=10, mode='min'):
        self.save_dir = save_dir
        self.patience = patience
        self.mode = mode
        self.best_score = float('-inf') if mode == 'max' else float('inf')
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_score, model_dict, model_name='pretrain'):
        improved = (val_score > self.best_score if self.mode == 'max'
            else val_score < self.best_score)
        if improved:
            self.best_score = val_score
            self.save_model(model_dict, model_name)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

    def save_model(self, model_dict,model_name):
        """Saves the model state to the specified path.""" 
        for module in model_dict:
            if os.path.exists(opj(self.save_dir, model_name+module+".pth")):
                os.remove(opj(self.save_dir, model_name+module+".pth"))
            torch.save(model_dict[module].state_dict(), opj(self.save_dir, model_name+module+".pth"))

# def pretrain_epoch(pretrain_loader, model_dict, optim_dict, batch_size, temperature, device):
#     criterion1 = NTXentLoss(device,batch_size,temperature)
#     train_loss = 0.0
#     for X_,y_,meta_ in pretrain_loader: 
#         X_, y_, meta_ = X_.to(device), y_.to(device), meta_.to(device)
#         optim_dict["E"].zero_grad()
#         feat1 = model_dict["E"](model_dict["B"](X_[:,0,:]))
#         feat2 = model_dict["E"](model_dict["B"](X_[:,1,:]))
#         loss = criterion1(feat1,feat2)
#         loss.backward()
#         optim_dict["E"].step()
#         train_loss += loss.item() / len(pretrain_loader)   
#     return train_loss

# def preval_epoch(preval_loader, model_dict, batch_size, temperature, device): 
#     criterion1 = NTXentLoss(device,batch_size,temperature)
#     val_loss = 0.0
#     with torch.no_grad():
#         for X, y, meta in preval_loader:
#             X, y, meta = X.to(device), y.to(device), meta.to(device)
#             feat1 = model_dict["E"](model_dict["B"](X[:,0,:]))
#             feat2 = model_dict["E"](model_dict["B"](X[:,1,:]))
#             loss = criterion1(feat1,feat2)
#             val_loss += loss.item() / len(preval_loader)
#     return val_loss

def pretrain_epoch(pretrain_loader,pretrainer, optim_dict,device):
    pretrainer.train() 
    train_loss = 0.0
    for X_,y_,meta_ in pretrain_loader: 
        X_, y_, meta_ = X_.to(device), y_.to(device), meta_.to(device)
        optim_dict["B"].zero_grad()
        loss = pretrainer(X_)
        loss.backward()
        optim_dict["B"].step() 
        pretrainer.update_teacher_net()
        train_loss += loss.item() / len(pretrain_loader)   
    return train_loss

def preval_epoch(preval_loader, pretrainer, device): 
    pretrainer.eval() 
    val_loss = 0.0
    with torch.no_grad():
        for X, y, meta in preval_loader:
            X, y, meta = X.to(device), y.to(device), meta.to(device)
            loss = pretrainer(X)
            val_loss += loss.item() / len(preval_loader)
    return val_loss



def train_epoch(loader, model_dict, optim_dict, batch_size, temperature, device):
    #criterion1 = GeneralizedSupervisedNTXenLoss(temperature=temperature)
    criterion1 = NTXentLoss(device,batch_size,temperature)
    criterion2 = nn.BCEWithLogitsLoss(reduction='mean') 
    for m in model_dict:
        model_dict[m].train() 
    loss1, loss2 = 0.0, 0.0
    for X_,y_,meta_ in loader:  
        X_, y_, meta_ = X_.to(device), y_.to(device), meta_.to(device)
        optim_dict["E"].zero_grad()
        feat1 = model_dict["E"](model_dict["B"](X_[:,0,:]))
        feat2 = model_dict["E"](model_dict["B"](X_[:,1,:]))
        c_loss = criterion1(feat1,feat2)
        c_loss.backward()
        optim_dict["E"].step()
        loss1 += c_loss.item() / len(loader) 

        optim_dict["A"].zero_grad()
        feat_ = model_dict["E"](model_dict["B"](X_[:,1,:]))
        out_ = model_dict["A"](feat_)
        e_loss = criterion2(out_, y_)
        e_loss.backward()
        optim_dict["A"].step()
        loss2 += e_loss.item() / len(loader) 
    loss_dict = {"E": loss1}
    loss_dict["A"] = loss2
    return loss_dict


def val_epoch(loader, model_dict, batch_size, temperature, device):
    #criterion1 = GeneralizedSupervisedNTXenLoss(temperature=temperature)
    criterion1 = NTXentLoss(device,batch_size,temperature)
    criterion2 = nn.BCEWithLogitsLoss(reduction='mean') 
    for m in model_dict:
        model_dict[m].eval() 
    loss1, loss2 = 0.0, 0.0
    preds,labels = [], []
    with torch.no_grad():
        for X_,y_,meta_ in loader: 
            X_, y_, meta_ = X_.to(device), y_.to(device), meta_.to(device)
            feat1 = model_dict["E"](model_dict["B"](X_[:,0,:]))
            feat2 = model_dict["E"](model_dict["B"](X_[:,1,:]))
            c_loss = criterion1(feat1,feat2)
            loss1 += c_loss.item() / len(loader) 

            feat_ = model_dict["E"](model_dict["B"](X_[:,1,:]))
            out_ = model_dict["A"](feat_)
            epoch_loss = criterion2(out_, y_)
            loss2 += epoch_loss.item() / len(loader)
            preds.append(out_)
            labels.append(y_)
    loss_dict = {"E": loss1}
    loss_dict["A"] = loss2
    return loss_dict,torch.cat(preds),torch.cat(labels)

class MRI_CNNs:  
    def __init__(self,args,config,model_dict,pretrain_loader,preval_loader,train_loader, val_loader, pretest_loader=None,test_loader=None):
        for m in model_dict:
            model_dict[m].to(args.device)
        self.pretrain_loader = pretrain_loader
        self.preval_loader = preval_loader
        if pretest_loader is not None:
            self.pretest_loader = pretest_loader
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

        self.model_dict = model_dict

    # def _pretrain(self):
    #     pretrain_optim_dict = init_optim(self.config,self.model_dict)
    #     pretrain_early_stopping = Early_Stopping(self.save_dir, patience=self.config.patience, mode='min')
    #     for epoch in range(self.config.pretrain_epochs): 
    #         pretrain_loss = pretrain_epoch(self.pretrain_loader, self.model_dict, pretrain_optim_dict,
    #                             self.config.batch_size, self.config.temperature, self.device)
    #         preval_loss = preval_epoch(self.preval_loader, self.model_dict,
    #                             self.config.batch_size, self.config.temperature, self.device)
    #         if pretrain_early_stopping(preval_loss, self.model_dict, model_name='pretrain'):
    #             print(f"Early stopping at epoch {epoch+1}")
    #             break 
    #         print("Epoch [{}/{}] Pretraining loss = {:.4f}\t Prevalidation loss = {:.4f}\t".format(
    #                 epoch+1, self.config.pretrain_epochs, pretrain_loss, preval_loss))
        
    def _pretrain(self):
        pretrainer = get_pretrain(self.args,self.config,self.model_dict)
        pretrain_optim_dict = init_optim(self.config,self.model_dict)
        pretrain_early_stopping = Early_Stopping(self.save_dir, patience=self.config.patience, mode='min')
        for epoch in range(self.config.pretrain_epochs): 
            pretrain_loss = pretrain_epoch(self.pretrain_loader,pretrainer, pretrain_optim_dict,self.device)
            preval_loss = preval_epoch(self.preval_loader,pretrainer,self.device)
            if pretrain_early_stopping(preval_loss, self.model_dict, model_name='pretrain'):
                print(f"Early stopping at epoch {epoch+1}")
                break 
            print("Epoch [{}/{}] Pretraining loss = {:.4f}\t Prevalidation loss = {:.4f}\t".format(
                    epoch+1, self.config.pretrain_epochs, pretrain_loss, preval_loss))

    def _finetune(self):
        #self._load_model(model_name='pretrain') 
        optim_dict = init_optim(self.config,self.model_dict)
        if self.config.frozen:
            self._init_freeze()
        early_stopping = Early_Stopping(self.save_dir, patience=self.config.patience, mode='min')
        self.history = {'train_loss': [], 'val_loss': [], 'metrics': []}
        for epoch in range(self.config.finetune_epochs): 
            train_loss = train_epoch(self.train_loader, self.model_dict, optim_dict, 
                            self.config.batch_size, self.config.temperature, self.device)
            val_loss,preds,labels = val_epoch(self.val_loader, self.model_dict, 
                            self.config.batch_size, self.config.temperature, self.device)
            ## logging 
            y_pred = torch.sigmoid(preds) > 0.5
            print(preds, y_pred.float(), labels) 
            all_metrics = dict()
            for name, metric in self.metrics.items():
                all_metrics[name] = metric(preds, labels)
            all_metrics_str = "\t".join(["{}={:.2f}".format(name, m) for (name, m)in all_metrics.items()])
            print("Epoch [{}/{}] Training loss = {:.4f}\t Validation loss = {:.4f}\t".format(
                epoch+1, self.config.finetune_epochs, train_loss["A"], val_loss["A"])+all_metrics_str,flush=True)
            self.history['train_loss'].append(train_loss["A"])
            self.history['val_loss'].append(val_loss["A"])
            self.history['metrics'].append(all_metrics)
            if early_stopping(val_loss["A"], self.model_dict, model_name='finetune'):
                print(f"Early stopping at epoch {epoch+1}")
                break
   
        self._load_model(model_name='finetune') 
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

    def _load_model(self,model_name):
        try:
            for module in self.model_dict:
                self.model_dict[module].load_state_dict(torch.load(opj(self.save_dir, model_name+module+".pth")))
            print(f"Loaded best model:{model_name}")
        except Exception as e:
            print(f"Could not load best model: {e}")

    def _init_freeze(self):
        for p in self.model_dict['B'].parameters():
            p.requires_grad = False

    def _test(self):
        for m in self.model_dict:
            self.model_dict[m].eval()  
        val_loss,preds,labels = val_epoch(self.test_loader,self.model_dict, self.config.batch_size, self.config.temperature, self.device)
        y_pred = torch.sigmoid(preds) > 0.5
        print(preds, y_pred.float(), labels)
        test_metrics = {name: fn(preds, labels) for name, fn in self.metrics.items()}
        metrics_str = '\t'.join(f"{k}={v:.4f}" for k, v in test_metrics.items())
        print(f"Test metrics: {metrics_str}")


  





