import torch
import torch.nn as nn
import numpy as np
from typing import Tuple

from timm.models.layers import trunc_normal_
from monai.networks.blocks import TransformerBlock

def get_3d_sincos_pos_embed(embed_dim, grid_size_tuple, cls_token=False):
    grid_d, grid_h, grid_w = grid_size_tuple
    grid_d_range = np.arange(grid_d, dtype=np.float32)
    grid_h_range = np.arange(grid_h, dtype=np.float32)
    grid_w_range = np.arange(grid_w, dtype=np.float32)
    
    grid = np.meshgrid(grid_d_range, grid_h_range, grid_w_range, indexing='ij') 
    grid = np.stack(grid, axis=0) # (3, D, H, W)

    grid = grid.reshape([3, 1, int(grid_d), int(grid_h), int(grid_w)])
    pos_embed = get_3d_sincos_pos_embed_from_grid(embed_dim, grid)
    
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed

def get_3d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0
    # use one third of dimensions to encode grid_d, grid_h and final dim for grid_w
    res = embed_dim // 3
    if res % 2 != 0: res += 1
    factor_w = embed_dim - 2 * res
    
    emb_d = get_1d_sincos_pos_embed_from_grid(res, grid[0])
    emb_h = get_1d_sincos_pos_embed_from_grid(res, grid[1])
    emb_w = get_1d_sincos_pos_embed_from_grid(factor_w, grid[2])
    
    emb = np.concatenate([emb_d, emb_h, emb_w], axis=1) # (L, D)
    return emb

def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb

import math


class MAEViTEncoder(nn.Module):
    def __init__(self, tokenizer, grid_size_tuple, embed_dim, num_patches, depth, num_heads, mlp_dim, dropout_rate=0.0, qkv_bias=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.grid_size_tuple = grid_size_tuple
        self.patch_embed = tokenizer # Conv3d-based embed
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        trunc_normal_(self.cls_token, std=0.02)

        # Positional embedding for patches only (no cls here — cls has its own learnable)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim), requires_grad=False)
        self._init_pos_embed()

        self.blocks = nn.ModuleList([
            TransformerBlock(
                hidden_size=embed_dim,
                mlp_dim=mlp_dim,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
                qkv_bias=qkv_bias,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def _init_pos_embed(self):
        pos_embed = get_3d_sincos_pos_embed(self.pos_embed.shape[-1], self.grid_size_tuple, cls_token=False)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

    def forward(self, x, mask_ratio=0.75):
        x = self.patch_embed(x)                   
        x = x + self.pos_embed

        # Random masking
        B, N, D = x.shape
        len_keep = int(N * (1 - mask_ratio))
        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x_masked = torch.cat((cls_tokens, x_masked), dim=1)  

        # Apply Transformer blocks
        for blk in self.blocks:
            x_masked = blk(x_masked)
        x_masked = self.norm(x_masked)

        return x_masked,ids_restore

class MAEViTDecoder(nn.Module):
    def __init__(self, grid_size_tuple, encoder_dim, decoder_dim, num_patches, patch_size, depth, num_heads, mlp_dim, dropout_rate=0.0, qkv_bias=True):
        super().__init__()
        self.grid_size_tuple = grid_size_tuple
        self.patch_dim = np.prod(patch_size) * 1  # assuming in_channels=1

        self.decoder_embed = nn.Linear(encoder_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        trunc_normal_(self.mask_token, std=0.02)

        # Positional embedding for ALL patches (including masked ones) — NO cls token
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches, decoder_dim), requires_grad=False)
        self._init_decoder_pos_embed()

        self.blocks = nn.ModuleList([
            TransformerBlock(
                hidden_size=decoder_dim,
                mlp_dim=mlp_dim,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
                qkv_bias=qkv_bias,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(decoder_dim)
        self.pred = nn.Linear(decoder_dim, self.patch_dim)

    def _init_decoder_pos_embed(self):
        pos_embed = get_3d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], self.grid_size_tuple, cls_token=False)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

    def unshuffle(self, x, ids_restore):
        # x: (B, N_visible, D)
        B, L, D = x.shape
        num_masked = ids_restore.shape[1] - L
        mask_tokens = self.mask_token.repeat(B, num_masked, 1)
        x_full = torch.cat([x, mask_tokens], dim=1)
        x_full = torch.gather(x_full, dim=1,index=ids_restore.unsqueeze(-1).repeat(1, 1, D))
        return x_full  

    def forward(self, latent, ids_restore):
        x = self.decoder_embed(latent[:, 1:])           # (B, N_visible, decoder_dim)
        x = self.unshuffle(x, ids_restore)              # (B, total_patches, decoder_dim)
        x = x + self.decoder_pos_embed                  # add pos embed to all positions
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        x = self.pred(x)                                # (B, total_patches, patch_dim)
        return x
