import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy


class MultiLayerConvDropoutNormNonlin(nn.Module):
    def __init__(self, in_channels, out_channels, num_conv_layers=2,
                 kernel_size=3, stride=1, padding=1, dropout=0.0,
                 norm_layer=nn.BatchNorm3d, nonlin=nn.LeakyReLU):
        super().__init__()
        layers = []
        mid_channels = out_channels
        for i in range(num_conv_layers):
            ic = in_channels if i == 0 else mid_channels
            oc = out_channels if i == num_conv_layers - 1 else mid_channels
            layers.append(nn.Conv3d(ic, oc, kernel_size=kernel_size, stride=stride, padding=padding, bias=False))
            if norm_layer is not None:
                layers.append(norm_layer(oc))
            layers.append(nonlin(inplace=True))
            if dropout and dropout > 0 and i == num_conv_layers - 1:
                layers.append(nn.Dropout3d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

    @staticmethod
    def get_block_constructor(num_conv_layers=2, **default_kwargs):
        def constructor(in_ch, out_ch):
            return MultiLayerConvDropoutNormNonlin(in_ch, out_ch, num_conv_layers=num_conv_layers, **default_kwargs)
        return constructor


class UNetEncoder(nn.Module):
    def __init__(self, input_channels: int = 1, starting_filters: int = 32, basic_block=None):
        super().__init__()
        if basic_block is None:
            basic_block = MultiLayerConvDropoutNormNonlin.get_block_constructor(2)

        f = starting_filters
        self.enc0 = basic_block(input_channels, f)
        self.pool0 = nn.MaxPool3d(2, 2)

        self.enc1 = basic_block(f, f * 2)
        self.pool1 = nn.MaxPool3d(2, 2)

        self.enc2 = basic_block(f * 2, f * 4)
        self.pool2 = nn.MaxPool3d(2, 2)

        self.enc3 = basic_block(f * 4, f * 8)
        self.bottleneck = basic_block(f * 8, f * 8)

    def forward(self, x):
        x0 = self.enc0(x)          # (B, f, D, H, W)
        x1 = self.pool0(x0)
        x1 = self.enc1(x1)         # (B, f*2, D/2, H/2, W/2)
        x2 = self.pool1(x1)
        x2 = self.enc2(x2)         # (B, f*4, D/4, H/4, W/4)
        x3 = self.pool2(x2)
        x3 = self.enc3(x3)         # (B, f*8, D/8, H/8, W/8)
        bottleneck = self.bottleneck(x3)
        return [x0, x1, x2, x3, bottleneck]

class UNetDecoder(nn.Module):
    def __init__(self, output_channels: int = 1, starting_filters: int = 32,
                 basic_block=None, use_skip_connections: bool = True):
        super().__init__()
        if basic_block is None:
            basic_block = MultiLayerConvDropoutNormNonlin.get_block_constructor(2)

        f = starting_filters
        self.use_skip = use_skip_connections
        self.up3 = nn.ConvTranspose3d(f * 8, f * 8, kernel_size=2, stride=2)
        self.dec3 = basic_block(f * 8 + (f * 4 if self.use_skip else 0), f * 4)
        self.up2 = nn.ConvTranspose3d(f * 4, f * 4, kernel_size=2, stride=2)
        self.dec2 = basic_block(f * 4 + (f * 2 if self.use_skip else 0), f * 2)
        self.up1 = nn.ConvTranspose3d(f * 2, f * 2, kernel_size=2, stride=2)
        self.dec1 = basic_block(f * 2 + (f * 1 if self.use_skip else 0), f)
        self.out_conv = nn.Conv3d(f, output_channels, kernel_size=1)

    def forward(self, encoder_features):
        x0, x1, x2, x3, bottleneck = encoder_features
        u3 = self.up3(bottleneck)  
        if self.use_skip:
            u3 = torch.cat([u3, x2], dim=1)
        d3 = self.dec3(u3)        
        u2 = self.up2(d3)      
        if self.use_skip:
            u2 = torch.cat([u2, x1], dim=1)
        d2 = self.dec2(u2)        
        u1 = self.up1(d2)          
        if self.use_skip:
            u1 = torch.cat([u1, x0], dim=1)
        d1 = self.dec1(u1)        
        out = self.out_conv(d1)
        return out

class create_unet_model(nn.Module):
    def __init__(
        self,
        reconstruction: bool = False,
        input_channels: int = 1,
        output_channels: int = 1,
        starting_filters: int = 32,
        encoder_block: nn.Module = None,
        decoder_block: nn.Module = None,
        use_skip_connections: bool = True,
    ):
        super().__init__()
        if encoder_block is None:
            encoder_block = MultiLayerConvDropoutNormNonlin.get_block_constructor(2)
        if decoder_block is None:
            decoder_block = MultiLayerConvDropoutNormNonlin.get_block_constructor(2)

        self.encoder = UNetEncoder(input_channels=input_channels, starting_filters=starting_filters, basic_block=encoder_block)
        self.decoder = UNetDecoder(output_channels=output_channels, starting_filters=starting_filters, basic_block=decoder_block, use_skip_connections=use_skip_connections)

        self.reconstruction = reconstruction

    def forward(self, x):
        enc_feats = self.encoder(x)
        rec = self.decoder(enc_feats)
        return rec,enc_feats[-1]
                   
def generate_model(reconstruction: bool = False, input_channels: int = 1, output_channels: int = 1, starting_filters: int = 32,use_skip_connections: bool = False):
    encoder_block = MultiLayerConvDropoutNormNonlin.get_block_constructor(2)
    decoder_block = MultiLayerConvDropoutNormNonlin.get_block_constructor(2)
    unet_model = create_unet_model(reconstruction=reconstruction,
                      input_channels=input_channels,
                      output_channels=output_channels,
                      starting_filters=starting_filters,
                      encoder_block=encoder_block,
                      decoder_block=decoder_block,
                      use_skip_connections=use_skip_connections)
    return unet_model