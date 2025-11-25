import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from copy import deepcopy
import torch.distributed as dist

from attention import Bilnear_Attention
from models import resnets, densenets, mobilenets, vggs
from loss import GeneralizedSupervisedNTXenLoss,NTXentLoss

class MLPDecoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim,p=0.5):
        super(MLPDecoder, self).__init__()
        self.block_forward = nn.Sequential(
                nn.Dropout(p=p),
                nn.Linear(in_dim, hidden_dim, bias=False),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=p),
                nn.Linear(hidden_dim, hidden_dim, bias=False),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=p),
                nn.Linear(hidden_dim, out_dim, bias=True))
    def forward(self, x):
        if x.dim() == 1: 
            x = x.unsqueeze(0)
        logits = self.block_forward(x)
        return logits

def clf(in_dim, num_classes, p=0.5):
    layers = [
        nn.Linear(in_dim, 128), 
        nn.BatchNorm1d(128),
        nn.ReLU(inplace=True),
        nn.Dropout(p=p),
        nn.Linear(128, num_classes)
        ]
    return nn.Sequential(*layers)

class build_model(nn.Module):
    def __init__(self, config):
        super(build_model, self).__init__()
        self.config = config
        self.ex_feat_dim = None
        if config.model_name == 'ResNet':
            self.model = resnets.generate_model(
                model_depth=config.model_depth,
                output_size=config.num_classes,
                input_channels=1)
            self.backbone = nn.Sequential(*list(self.model.children())[:-1])
            self.ex_feat_dim = self.model.get_classifier().in_features
            self.model.fc = nn.Identity()  # Identity layer to skip the head layer

        elif config.model_name == 'DenseNet':
            self.model = densenets.generate_model(
                model_depth=config.model_depth,
                output_size=config.num_classes,
                input_channels=1,) 
            self.backbone = self.model.features
            self.ex_feat_dim = self.model.classifier.in_features
            self.model.classifier = nn.Identity()  # Identity layer to skip the head layer
           
        elif config.model_name == 'MobileNet':
            self.model = mobilenets.generate_model(
                output_size=config.num_classes,
                input_channels=1)
            self.backbone = self.model.features
            self.avgpool = nn.AdaptiveAvgPool3d(1)
            self.ex_feat_dim = self.avgpool(self.backbone(torch.rand(*self.config.input_dim))).shape[1]
            self.model.classifier = nn.Identity()  # Identity layer to skip the head layer
            
        elif config.model_name == 'VGG':
            self.model = vggs.generate_model(
                model_depth=config.model_depth,
                output_size=config.num_classes,
                input_channels=1)
            self.backbone = self.model.features
            self.avgpool = self.model.avgpool
            self.ex_feat_dim = self.model.get_classifier().in_features
            self.model.fc = nn.Identity()  # Identity layer to skip the head layer

    def forward(self, x): 
        if self.config.model_name in ['AlexNet','MobileNet']:
            outs = torch.flatten(self.avgpool(self.backbone(x)),1)
        else:
            outs = self.backbone(x)
        return outs

class get_model(nn.Module):
    def __init__(self, args,config):
        super(get_model, self).__init__()
        self.args=args
        self.config = config
        self.backbone = build_model(config)
        self.projector = MLPDecoder(in_dim=self.backbone.ex_feat_dim,hidden_dim=self.config.hidden_dim,out_dim=self.config.project_dim)
        self.finetune_head = Bilnear_Attention(self.backbone.ex_feat_dim, self.config.meta_dim, self.config.hidden_dim, self.config.pool_dim, 
                                               act='ReLU', dropout=0.2, k=3,num_classes=self.config.num_classes)
        self.student_net = nn.Sequential(self.backbone,self.projector)
        self.teacher_net = deepcopy(self.student_net)
        self.predictor = MLPDecoder(in_dim=self.config.project_dim,hidden_dim=self.config.hidden_dim,out_dim=self.config.project_dim)
        self.byol_tau = 0.99
        self.num_step = 0
        self.max_step = 99999 
        self._next_stage = len(self.backbone.model.features) - 1  
        self.freeze_stages = list(self.backbone.model.features) 
        #self.criterion = GeneralizedSupervisedNTXenLoss(temperature=self.config.temperature)
        #self.criterion = NTXentLoss(self.args.device,self.config.batch_size,self.config.temperature)
       
    def byol_loss(self, x1, x2,meta=None):
        z1 = self.predictor(self.student_net(x1))
        with torch.no_grad():
            z2 = self.teacher_net(x2).detach()
        query = F.normalize(z1, dim=-1,p=2)
        target = F.normalize(z2, dim=-1,p=2)
        loss = 2 - 2 * (query * target).sum(dim=-1)
        return loss
        
    def update_teacher_net(self): 
        self.num_step += 1
        tau = 1 - (1 - self.byol_tau) * (math.cos(math.pi * self.num_step / self.max_step) + 1) / 2
        for student_param, teacher_param in zip(self.student_net.parameters(), self.teacher_net.parameters()):
            teacher_param.data.copy_(tau * teacher_param.data + (1 - tau) * student_param.data)
       
    def _init_freeze(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
    
    def gradual_unfreeze(self, stages=1):
        start = self._next_stage
        end = max(self._next_stage - stages, -1)
        for idx in range(start, end, -1):  
            for p in self.freeze_stages[idx].parameters():
                p.requires_grad = True
        self._next_stage = end 
        if self._next_stage < 0:
            print("All backbone layers are now unfrozen.")
        else:
            print(f"Unfroze layers {start} down to {end+1}")

    def forward(self, x, meta=None):  
        if self.config.pretrain:
            loss_one = self.byol_loss(x[:,0,:], x[:,1,:],meta=meta)
            loss_two = self.byol_loss(x[:,1,:], x[:,0,:],meta=meta)
            loss = loss_one + loss_two
            return loss.mean()
        elif self.config.finetune:
            feats = self.backbone(x)
            logits,_,_ = self.finetune_head(feats, meta) 
            return logits
       

