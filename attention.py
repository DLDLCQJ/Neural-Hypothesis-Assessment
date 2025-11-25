import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class MLPDecoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim,p=0.1):
        super(MLPDecoder, self).__init__()
        self.block_forward = nn.Sequential(
                nn.Dropout(p=p),
                nn.Linear(in_dim, hidden_dim, bias=False),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=p),
                nn.Linear(hidden_dim, out_dim, bias=True),
            )
    def forward(self, x):
        if x.dim() == 1: 
            x = x.unsqueeze(0)
        logits = self.block_forward(x)
        return logits

class FCNet(nn.Module):
    def __init__(self, dims, act='ReLU', dropout=0.0):
        super(FCNet, self).__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if act:
                layers.append(getattr(nn, act)())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

class Bilnear_Attention(nn.Module):
    def __init__(self, v_dim, q_dim, h_dim, h_out, act='ReLU', dropout=0.2, k=3,num_classes=None):
        super(Bilnear_Attention, self).__init__()
        self.c = 32
        self.k = k
        self.v_dim = v_dim
        self.q_dim = q_dim
        self.h_dim = h_dim
        self.h_out = h_out
        self.num_classes = num_classes
        self.v_net = FCNet([v_dim, h_dim * self.k], act=act, dropout=dropout)
        self.q_net = FCNet([q_dim, h_dim * self.k], act=act, dropout=dropout)
        if 1 < k:
            self.p_net = nn.AvgPool1d(self.k, stride=self.k)
        if h_out <= self.c:
            self.h_mat = nn.Parameter(torch.Tensor(1, h_out, 1, h_dim * self.k).normal_())
            self.h_bias = nn.Parameter(torch.Tensor(1, h_out, 1, 1).normal_())
        else:
            self.h_net = nn.Linear(h_dim * self.k, h_out)
        self.bn = nn.BatchNorm1d(h_dim)
        ##
        if self.num_classes is not None:
            self.mlp_classifier = MLPDecoder(h_dim, h_dim*2, self.num_classes)

    def attention_pooling(self, v, q, att_map):
        fusion_logits = torch.einsum('bvk,bvq,bqk->bk', (v, att_map, q))
        if 1 < self.k:
            fusion_logits = fusion_logits.unsqueeze(1)  # b x 1 x (h_dim*K)
            fusion_logits = self.p_net(fusion_logits).squeeze(1) * self.k  # sum-pooling b x h_dim
        return fusion_logits

    def forward(self, v, q, softmax=False):
        if v.dim() == 2:
            v = v.unsqueeze(1)
        if q.dim() == 2:
            q = q.unsqueeze(1)
        v_num = v.size(1)
        q_num = q.size(1)
        if self.h_out <= self.c:
            v_ = self.v_net(v) #b x 1 x v
            q_ = self.q_net(q) #b x 1 x q
            att_maps = torch.einsum('xhyk,bvk,bqk->bhvq', (self.h_mat, v_, q_)) + self.h_bias
        else:
            v_ = self.v_net(v).transpose(1, 2).unsqueeze(3) 
            q_ = self.q_net(q).transpose(1, 2).unsqueeze(2) 
            d_ = torch.matmul(v_, q_)  # b x h_dim x v x q
            att_maps = self.h_net(d_.transpose(1, 2).transpose(2, 3))  # b x v x q x h_out
            att_maps = att_maps.transpose(2, 3).transpose(1, 2)  # b x h_out x v x q
        if softmax:
            p = F.softmax(att_maps.reshape(-1, self.h_out, v_num * q_num), 2)
            att_maps = p.view(-1, self.h_out, v_num, q_num)
        logits = self.attention_pooling(v_, q_, att_maps[:, 0, :, :])
        for i in range(1, self.h_out):
            logits_i = self.attention_pooling(v_, q_, att_maps[:, i, :, :])
            logits += logits_i
        logits = self.bn(logits)
        if self.num_classes is not None:
            outs = self.mlp_classifier(logits)
            return outs,logits, att_maps
        else:
            return logits