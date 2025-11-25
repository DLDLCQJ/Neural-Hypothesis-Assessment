import os
import math
from copy import deepcopy
import einops
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from monai.networks.blocks import TransformerBlock
from monai.networks.layers import trunc_normal_

from attention import Bilnear_Attention
from backbones import resnets, densenets, mobilenets, vggs, unets,maevit
from mask import random_mask
from tokenizer import MRITokenizer

# def make_gaussian_kernel(sigma):
#     ks = int(sigma * 5)
#     if ks % 2 == 0:
#         ks += 1
#     ts = torch.linspace(-ks // 2, ks // 2 + 1, ks)
#     gauss = torch.exp((-(ts / sigma) ** 2 / 2))
#     kernel = gauss / gauss.sum()
#     return kernel

# def perform_3d_gaussian_blur(original_vol, blur_sigma=2):
#     # Expects input: (B, C, D, H, W)
#     if original_vol.dim() == 3: # Handle single patch case if necessary
#         original_vol = original_vol.unsqueeze(0).unsqueeze(0)
        
#     _, in_ch, _, _, _ = original_vol.shape
#     return_vol = []
#     for idx in range(in_ch):
#         input_vol = original_vol[:, idx:idx+1]
#         k = make_gaussian_kernel(blur_sigma)
#         k3d = torch.einsum('i,j,k->ijk', k, k, k).to(input_vol.device)
#         k3d = k3d / k3d.sum()
#         # Reshape kernel for conv3d: (out_channels, in_channels/groups, kD, kH, kW)
#         vol_3d = F.conv3d(input_vol, k3d.reshape(1, 1, *k3d.shape), stride=1, padding=len(k) // 2)
#         return_vol.append(vol_3d)
#     return torch.cat(return_vol, dim=1)

# # --- Sobel Filter ---
# class SobelFilter3d(nn.Module):
#     def __init__(self):
#         super(SobelFilter3d, self).__init__()
#         self.sobel_filter = self.setup_filter()

#     def setup_filter(self):
#         sobel_filter = nn.Conv3d(1, 3, kernel_size=3, stride=1, padding=1, bias=False)
#         sobel_filter.weight.data[0, 0].copy_(torch.FloatTensor([[[1, 0, -1], [2, 0, -2], [1, 0, -1]], [[2, 0, -2], [4, 0, -4], [2, 0, -2]], [[1, 0, -1], [2, 0, -2], [1, 0, -1]]]))
#         sobel_filter.weight.data[1, 0].copy_(torch.FloatTensor([[[-1, -2, -1], [0, 0, 0], [1, 2, 1]], [[-2, -4, -2], [0, 0, 0], [2, 4, 2]], [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]))
#         sobel_filter.weight.data[2, 0].copy_(torch.FloatTensor([[[-1, -2, -1], [-2, -4, -2], [-1, -2, -1]], [[0, 0, 0], [0, 0, 0], [0, 0, 0]], [[1, 2, 1], [2, 4, 2], [1, 2, 1]]]))
        
#         for p in sobel_filter.parameters():
#             p.requires_grad = False
#         return sobel_filter

#     def forward(self, x):
#         # x: (B, C, D, H, W)
#         bs, ch, l, h, w = x.shape
#         combined_edge_map = 0
#         for idx in range(ch):
#             out = self.sobel_filter(x[:, idx:idx+1]) 
#             g_x = out[:, 0]
#             g_y = out[:, 1]
#             g_z = out[:, 2]
#             combined_edge_map += torch.sqrt((g_x ** 2 + g_y ** 2 + g_z ** 2) + 1e-6)
#         return combined_edge_map


# class VGGPerceptualLoss(nn.Module):
#     def __init__(self, resize=False):
#         super(VGGPerceptualLoss, self).__init__()
#         blocks = []
#         blocks.append(models.vgg16(weights="DEFAULT").features[:4].eval())
#         blocks.append(models.vgg16(weights="DEFAULT").features[4:9].eval())
#         blocks.append(models.vgg16(weights="DEFAULT").features[9:16].eval())
#         blocks.append(models.vgg16(weights="DEFAULT").features[16:23].eval())
#         for bl in blocks:
#             for p in bl.parameters():
#                 p.requires_grad = False
#         self.blocks = torch.nn.ModuleList(blocks)
#         self.transform = torch.nn.functional.interpolate
#         self.resize = resize
#         self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
#         self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

#     def forward(self, input, target):
#         # Input shape: (B, 1, D, H, W) -> Rearrange to (B*D, 3, H, W)
#         if input.dim() == 5:
#             b, c, d, h, w = input.shape
#             input = input.permute(0, 2, 1, 3, 4).reshape(-1, c, h, w)
#             target = target.permute(0, 2, 1, 3, 4).reshape(-1, c, h, w)
        
#         # Repeat channels if grayscale
#         if input.shape[1] != 3:
#             input = input.repeat(1, 3, 1, 1)
#             target = target.repeat(1, 3, 1, 1)

#         # Normalize for VGG
#         input = (input - self.mean) / self.std
#         target = (target - self.mean) / self.std

#         if self.resize:
#             input = self.transform(input, mode='bilinear', size=(224, 224), align_corners=False)
#             target = self.transform(target, mode='bilinear', size=(224, 224), align_corners=False)

#         loss = 0.0
#         x = input
#         y = target
#         for block in self.blocks:
#             x = block(x)
#             y = block(y)
#             loss += F.mse_loss(x, y)
#         return loss

class pre_block(nn.Module):
    def __init__(self, in_dim, hidden_dim,p=0.1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm1d(in_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p),
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p),
            nn.Linear(hidden_dim, in_dim)
        )
    def forward(self, x):
        features = self.layers(x)
        return features+x


class pro_block(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim,p=0.1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm1d(in_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p),
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p),
            nn.Linear(hidden_dim, hidden_dim), 
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p),
            nn.Linear(hidden_dim, out_dim),
        )
    def forward(self, x):
        features = self.layers(x)
        return features

class clf_block(nn.Module):
    def __init__(self, in_dim,num_classes, hidden_dim=None, p=0.1):
        super().__init__()
        if hidden_dim is not None:
            self.layers = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.ReLU(),
                nn.Dropout(p),
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(p),
                nn.Linear(hidden_dim, num_classes))
        else:
            self.layers = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        return self.layers(x)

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
            self.feature = nn.Sequential(*list(self.model.children())[:-1])
            self.ex_feat_dim = self.model.fc.in_features
            self.model.fc = nn.Identity() 

        elif config.model_name == 'DenseNet':
            self.model = densenets.generate_model( 
                model_depth=config.model_depth,
                output_size=config.num_classes,
                input_channels=1) 
            self.feature = self.model.features
            self.ex_feat_dim = self.model.classifier.in_features
            self.avgpool = nn.AdaptiveAvgPool3d(1)
            self.model.classifier = nn.Identity()  
           
        elif config.model_name == 'MobileNet':
            self.model = mobilenets.generate_model(
                output_size=config.num_classes,
                input_channels=1)
            self.feature = self.model.features
            self.avgpool = nn.AdaptiveAvgPool3d(1)
            self.ex_feat_dim = self.avgpool(self.feature(torch.rand(*self.config.input_dim))).shape[1]
            self.model.classifier = nn.Identity() 

        elif config.model_name == 'VGG':
            self.model = vggs.generate_model(
                model_depth=config.model_depth,
                output_size=config.num_classes,
                input_channels=1)
            self.feature = nn.Sequential(*self.model.features)
            self.avgpool = self.model.avgpool
            self.ex_feat_dim = self.model.fc.in_features
            self.model.fc = nn.Identity()  
        
        elif config.model_name == 'SFCN':
            self.model = sfcn.generate_model(
                output_size=config.num_classes,
                input_channels=1)
            self.feature = self.model.features
            self.avgpool = nn.AdaptiveAvgPool3d(1)
            self.ex_feat_dim = self.avgpool(self.feature(torch.rand(*self.config.input_dim))).shape[1]
            self.model.classifier = nn.Identity()  # Identity layer to skip the head layer

    def forward(self, x): 
        if self.config.model_name in ['MobileNet','VGG','DenseNet','SFCN']:
            outs = torch.flatten(self.avgpool(self.feature(x)),1) # 2876-DenseNet
        else:
            outs = torch.flatten(self.feature(x),1) #2048-ResNet
        return outs



class FCNs(nn.Module):
    def __init__(self, config,ex_feat_dim,swift=None):
        super().__init__()
        self.swift = swift
        self.config = config
        if self.swift =='projector':
            self.projector = pro_block(in_dim=ex_feat_dim,hidden_dim=self.config.hidden_dim,out_dim=self.config.projection_dim,p=config.dropout_rate)
        elif self.swift =='predictor':
            self.predictor = pre_block(in_dim=self.config.projection_dim,hidden_dim=self.config.hidden_dim,p=config.dropout_rate)
        elif self.swift == 'clf': 
            self.clf = clf_block(in_dim=ex_feat_dim,num_classes=self.config.num_classes, hidden_dim=self.config.o_dim,p=config.dropout_rate)
        elif self.swift == 'attention':
            self.attn = Bilnear_Attention(ex_feat_dim, ex_feat_dim,ex_feat_dim, self.config.o_dim, act='ReLU', dropout=config.dropout_rate, k=3,num_classes=self.config.num_classes)
    def forward(self, x, meta=None):  
        if self.swift =='projector':
            outs = self.projector(x)
        elif self.swift =='predictor':
            outs = self.predictor(x)
        elif self.swift == 'clf':
            outs = self.clf(x)
        elif self.swift == 'attention':
            outs,_,_ = self.attn(x,meta)
        return outs


class BYOL(nn.Module):
    def __init__(self, model_dict):
        super().__init__()
        self.backbone = model_dict['B'] 
        self.student_projector = model_dict['P']
        self.predictor = model_dict['E']
        self.teacher_backbone = deepcopy(model_dict['B'])
        self.teacher_projector = deepcopy(model_dict['P'])
        for p in self.teacher_backbone.parameters():
            p.requires_grad = False
        for p in self.teacher_projector.parameters():
            p.requires_grad = False
            
        self.byol_tau = 0.996
        self.num_step = 0
        self.max_step = 99999 

    def byol_loss(self, x1, x2):
        x1 = self.student_projector(self.backbone(x1))
        p1 = self.predictor(x1)
  
        with torch.no_grad():
            z2 = self.teacher_projector(self.teacher_backbone(x2))

        p1 = F.normalize(p1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        loss = 2 - 2 * (p1 * z2).sum(dim=-1)
        return loss

    def update_teacher_net(self):
        tau = 1 - (1 - self.byol_tau) * (math.cos(math.pi * self.num_step / self.max_step) + 1) / 2
        self.num_step += 1
        
        for s, t in zip(self.backbone.parameters(), self.teacher_backbone.parameters()):
            t.data.copy_(tau * t.data + (1 - tau) * s.data)
        for s, t in zip(self.student_projector.parameters(), self.teacher_projector.parameters()):
            t.data.copy_(tau * t.data + (1 - tau) * s.data)

    def forward(self, x, meta=None):
        loss1 = self.byol_loss(x[:, 0], x[:, 1])
        loss2 = self.byol_loss(x[:, 1], x[:, 0])
        total_loss = loss1 + loss2
        return total_loss.mean()

class SimSiam(nn.Module):
    def __init__(self, model_dict):
        super().__init__()
        self.backbone = model_dict['B']
        self.projector = model_dict['P']
        self.predictor = model_dict['E'] 

    def simsiam_loss(self, x1, x2):
        z1 = self.projector(self.backbone(x1))
        z2 = self.projector(self.backbone(x2))
        p1 = self.predictor(z1)
        p2 = self.predictor(z2)
        z1 = z1.detach()
        z2 = z2.detach()
        p1 = F.normalize(p1, dim=-1)
        z1 = F.normalize(z1, dim=-1)
        p2 = F.normalize(p2, dim=-1)
        z2 = F.normalize(z2, dim=-1)

        loss1 = -(p1 * z2).sum(dim=-1).mean()
        loss2 = -(p2 * z1).sum(dim=-1).mean()
        return loss1 + loss2

    def forward(self, x, meta=None):
        loss = self.simsiam_loss(x[:, 0], x[:, 1])
        return loss


class SimCLR(nn.Module):
    def __init__(self, model_dict,temperature=0.1):
        super(SimCLR, self).__init__()
        self.backbone = model_dict['B']
        self.projector = model_dict['P']
        self.temperature = temperature
        self.INF = 1e8

    def info_nce_loss(self, x1, x2):
        N = len(x1)
        x1 = F.normalize(x1, p=2, dim=-1) 
        x2 = F.normalize(x2, p=2, dim=-1) 
        sim_zii= (x1 @ x1.T) / self.temperature 
        sim_zjj = (x2 @ x2.T) / self.temperature 
        sim_zij = (x1 @ x2.T) / self.temperature 
        sim_zii = sim_zii - self.INF * torch.eye(N, device=x1.device)
        sim_zjj = sim_zjj - self.INF * torch.eye(N, device=x1.device)
        correct_pairs = torch.arange(N, device=x1.device).long()
        loss_i = F.cross_entropy(torch.cat([sim_zij, sim_zii], dim=1), correct_pairs)
        loss_j = F.cross_entropy(torch.cat([sim_zij.T, sim_zjj], dim=1), correct_pairs)
        return (loss_i + loss_j)

    def forward(self, x):
        feat1 = self.backbone(x[:,0,:])
        feat2 = self.backbone(x[:,1,:])
        z1 = self.projector(feat1)
        z2 = self.projector(feat2)
        total_loss = self.info_nce_loss(z1,z2)
        return total_loss.mean()

class MoCo(nn.Module):
    def __init__(self, model_dict, emb_dim=256, num_negatives=65536, encoder_momentum=0.999, temperature=0.1):
        super(MoCo, self).__init__()

        self.num_negatives = num_negatives
        self.encoder_momentum = encoder_momentum
        self.temperature = temperature
        self.encoder_q = nn.Sequential(model_dict['B'], model_dict['P'])
        self.encoder_k = nn.Sequential(deepcopy(model_dict['B']),deepcopy(model_dict['P']))

        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        self.register_buffer("queue", torch.randn(emb_dim, num_negatives))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            em = self.encoder_momentum
            param_k.data.mul_(em).add_(param_q.data, alpha=1 - em)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        keys = keys.detach()     
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)

        assert self.num_negatives % batch_size == 0, f"Queue size must be divisible by batch size"
        self.queue[:, ptr:ptr + batch_size] = keys.T

        ptr = (ptr + batch_size) % self.num_negatives
        self.queue_ptr[0] = ptr

    def forward(self, x):
        img_q = x[:, 0, :]
        img_k = x[:, 1, :]
        
        q = self.encoder_q(img_q)
        q = F.normalize(q, dim=1)
        
        with torch.no_grad():
            self._momentum_update_key_encoder()
            
            k = self.encoder_k(img_k)
            k = F.normalize(k, dim=1)
            
        l_pos = torch.einsum("nc,nc->n", [q, k]).unsqueeze(-1)
        l_neg = torch.einsum("nc,ck->nk", [q, self.queue.clone().detach()])
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.temperature
        
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=x.device)
        loss = F.cross_entropy(logits, labels)

        self._dequeue_and_enqueue(k)
            
        return loss 


class BarlowTwins(nn.Module):
    def __init__(self, model_dict,lambd =0.5):
        super().__init__()
        self.backbone = model_dict['B']
        self.projector = model_dict['P']
        self.lambd =lambd
    def off_diagonal(self, x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()
    def forward(self, x):
        feat1 = self.backbone(x[:,0,:])
        feat2 = self.backbone(x[:,1,:])
        z1 = self.projector(feat1)
        z2 = self.projector(feat2)
        c = F.normalize(z1, dim=-1).T @ F.normalize(z2, dim=-1)
        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = self.off_diagonal(c).pow_(2).sum()
        loss = on_diag + self.lambd * off_diag
        return loss

class MAE(nn.Module):
    def __init__(self,config,input_channels=1,output_channels=1):
        super(MAE, self).__init__()
        self.config =config
        self.mask_ratio = self.config.mask_ratio
        self.patch_size = self.config.patch_size
        self.model = unets.generate_model(
            reconstruction=True,
            input_channels=input_channels,
            output_channels=output_channels,
            use_skip_connections=True, ## U-net -> AE
            )
        self.loss_fn = nn.MSELoss(reduction="none")

    def forward(self, x):
        target = x.clone()
        img_masked, mask_bool = random_mask(x, mask_ratio=self.mask_ratio, token_size=self.patch_size)
        reconstruction, _ = self.model(img_masked)
        loss = self.loss_fn(reconstruction, target)
        mask_float = mask_bool.float()
        loss = (loss * mask_float).sum() / mask_float.sum()
        return loss
    
    def get_backbone(self):
        return self.model.encoder

class MAEViT(nn.Module):
    def __init__(self, config, input_channels=1):
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size if isinstance(config.patch_size, tuple) else (config.patch_size,)*3
        self.img_size = config.img_size if isinstance(config.img_size, tuple) else (config.img_size,)*3

        # Calculate Grid Sizes explicitly
        self.grid_d = self.img_size[0] // self.patch_size[0]
        self.grid_h = self.img_size[1] // self.patch_size[1]
        self.grid_w = self.img_size[2] // self.patch_size[2]
        self.grid_size_tuple = (self.grid_d, self.grid_h, self.grid_w)
        self.num_patches = self.grid_d * self.grid_h * self.grid_w

        self.tokenizer = MRITokenizer(
            patch_size=self.patch_size,
            img_size=self.img_size,
            hidden_size=config.encoder_hidden_size,
            in_channels=input_channels,
            pos_embed_type="sincos",
            spatial_dims=3
        )

        self.encoder = maevit.MAEViTEncoder(
            tokenizer=self.tokenizer,
            grid_size_tuple=self.grid_size_tuple,
            embed_dim=config.encoder_hidden_size,
            num_patches=self.num_patches,
            depth=config.num_encoder_layers,
            num_heads=config.num_heads,
            mlp_dim=config.mlp_dim,
        )

        self.decoder = maevit.MAEViTDecoder(
            grid_size_tuple=self.grid_size_tuple,
            encoder_dim=config.encoder_hidden_size,
            decoder_dim=config.decoder_hidden_size,
            num_patches=self.num_patches,
            patch_size=self.patch_size,
            depth=config.num_decoder_layers,
            num_heads=config.decoder_num_heads,
            mlp_dim=config.decoder_mlp_dim,
        )

        # # Loss helpers remain the same
        # self.sobel_filter3D = SobelFilter3d()
        # self.perceptual_loss = VGGPerceptualLoss()
        # self.edge_map_weight = getattr(config, 'edge_map_weight', 0.01)
        # self.perceptual_weight = getattr(config, 'perceptual_weight', 0.01)

    def patchify(self,images, patch_size, img_size):
        pd, ph, pw = patch_size
        d, h, w = img_size
        n_d, n_h, n_w = d // pd, h // ph, w // pw
        
        unfolded = einops.rearrange(
            images,
            'b c (d pd) (h ph) (w pw) -> b (d h w) (pd ph pw c)',
            pd=pd, ph=ph, pw=pw,
            d=n_d, h=n_h, w=n_w
        )
        return unfolded

    def unpatchify(self,x, patch_size, img_size):
        pd, ph, pw = patch_size
        d, h, w = img_size
        n_d, n_h, n_w = d // pd, h // ph, w // pw
        
        images = einops.rearrange(
            x,
            'b (d h w) (pd ph pw c) -> b c (d pd) (h ph) (w pw)',
            pd=pd, ph=ph, pw=pw,
            d=n_d, h=n_h, w=n_w,
            c=1 
        )
        return images

    def forward_loss(self, imgs, pred, mask):
        target = self.patchify(imgs,self.patch_size, self.img_size)
        # Reconstruction Loss for masked patches
        reconstruction_loss = ((pred - target) ** 2).mean(dim=-1)
        reconstruction_loss = (reconstruction_loss * mask).sum() / mask.sum() 
        # pred_vol = self.unpatchify(pred,self.patch_size, self.img_size)
        # target_vol = imgs 
        # # Sobel Edge Loss
        # blur_target = perform_3d_gaussian_blur(target_vol, blur_sigma=2)
        # target_edge = self.sobel_filter3D(blur_target)
        # pred_edge = self.sobel_filter3D(pred_vol)
        # edge_loss = F.mse_loss(pred_edge, target_edge)
        # # Perceptual loss
        # percep_loss = self.perceptual_loss(pred_vol, target_vol)
        # # Total
        # total_loss = reconstruction_loss + (self.edge_map_weight * edge_loss) + (self.perceptual_weight * percep_loss)
        
        return reconstruction_loss

    def forward(self, imgs):
        latent, ids_restore = self.encoder(imgs, mask_ratio=self.config.mask_ratio)
        pred = self.decoder(latent, ids_restore)  
        #
        B, N, _ = pred.shape
        mask = torch.ones([B, N], device=imgs.device)
        len_keep = int(N * (1 - self.config.mask_ratio))
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)  
        #             
        rec_loss = self.forward_loss(imgs, pred, mask)
        return rec_loss, pred, mask

    def get_backbone(self):
        return self.encoder

class FinetuneModel(nn.Module):
    def __init__(self, model_dict):
        super().__init__()
        self.backbone = model_dict['B']
        self.classifier = model_dict['C']
    def forward(self, x, meta=None):
        features = self.backbone(x)
        if isinstance(features, tuple):
            features = features[0]
            features = features[:, 0, :] #Extract CLS token
        elif isinstance(features, list): 
            bottleneck = features[-1]
            pooled = nn.AdaptiveAvgPool3d(1)(bottleneck)
            features = torch.flatten(pooled, 1)
        logits = self.classifier(features)
        return logits

