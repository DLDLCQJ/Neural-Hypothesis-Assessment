import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy


class MultiLayerConvDropoutNormNonlin(nn.Module):
    def __init__(self, in_channels, out_channels, num_conv_layers=2,
                 kernel_size=3, stride=1, padding=1, dropout=0.1,
                 norm_layer=nn.InstanceNorm3d, nonlin=nn.LeakyReLU):
        super().__init__()
        layers = []
        mid_channels = out_channels
        for i in range(num_conv_layers):
            ic = in_channels if i == 0 else mid_channels
            oc = out_channels if i == num_conv_layers - 1 else mid_channels
            layers.append(nn.Conv3d(ic, oc, kernel_size=kernel_size, stride=stride, padding=padding, bias=norm_layer is None))
            if norm_layer is not None:
                layers.append(norm_layer(oc))
            layers.append(nonlin(inplace=True))
            if dropout and dropout > 0 and i == num_conv_layers - 1:
                layers.append(nn.Dropout3d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return out

    @staticmethod
    def get_block_constructor(num_conv_layers=2, **default_kwargs):
        def constructor(in_ch, out_ch):
            return MultiLayerConvDropoutNormNonlin(in_ch, out_ch, num_conv_layers=num_conv_layers, **default_kwargs)
        return constructor


class UNetEncoder(nn.Module):
    def __init__(self, input_channels: int = 1, starting_filters: int = 32, basic_block=None):
        super().__init__()
        if basic_block is None:
            basic_block = MultiLayerConvDropoutNormNonlin.get_block_constructor(
                num_conv_layers=2,
                norm_layer=nn.InstanceNorm3d,
                nonlin=nn.LeakyReLU,
                dropout=0.1)

        self.filters = starting_filters
        self.pool_op = nn.MaxPool3d(2, 2)

        self.in_conv = basic_block(input_channels, self.filters)
        self.encoder_conv1 = basic_block(self.filters, self.filters * 2)
        self.encoder_conv2 = basic_block(self.filters * 2, self.filters * 4)
        self.encoder_conv3 = basic_block(self.filters * 4, self.filters * 8)
        self.encoder_conv4 = basic_block(self.filters * 8, self.filters * 16)

    def forward(self, x):
        x0 = self.in_conv(x)
        x1 = self.encoder_conv1(self.pool_op(x0))
        x2 = self.encoder_conv2(self.pool_op(x1))
        x3 = self.encoder_conv3(self.pool_op(x2))
        x4 = self.encoder_conv4(self.pool_op(x3))
        return [x0, x1, x2, x3, x4]


class UNetDecoder(nn.Module):
    def __init__(self, output_channels: int = 1, starting_filters: int = 32,
                 basic_block=None, use_skip_connections: bool = True):
        super().__init__()
        if basic_block is None:
            basic_block = MultiLayerConvDropoutNormNonlin.get_block_constructor(
                num_conv_layers=2,
                norm_layer=nn.InstanceNorm3d,
                nonlin=nn.LeakyReLU,
                dropout=0.1)

        f = starting_filters
        self.use_skip = use_skip_connections

        self.upsample1 = nn.ConvTranspose3d(f * 16, f * 8, kernel_size=2, stride=2)
        self.decoder_conv1 = basic_block(f * (16 if self.use_skip else 8), f * 8)
        self.upsample2 = nn.ConvTranspose3d(f * 8, f * 4, kernel_size=2, stride=2)
        self.decoder_conv2 = basic_block(f * (8 if self.use_skip else 4), f * 4)
        self.upsample3 = nn.ConvTranspose3d(f * 4, f * 2, kernel_size=2, stride=2)
        self.decoder_conv3 = basic_block(f * (4 if self.use_skip else 2), f * 2)
        self.upsample4 = nn.ConvTranspose3d(f * 2, f, kernel_size=2, stride=2)
        self.decoder_conv4 = basic_block(f * (2 if self.use_skip else 1), f)
        self.out_conv = nn.Conv3d(f, output_channels, kernel_size=1, bias=True)

    def forward(self, skips):
        assert isinstance(skips, list) and len(skips) == 5, "Expected [x0, x1, x2, x3, x4]"
        x0, x1, x2, x3, x4 = skips
        x = self.upsample1(x4)
        if self.use_skip:
            x = torch.cat([x, x3], dim=1)
        x = self.decoder_conv1(x)
        x = self.upsample2(x)
        if self.use_skip:
            x = torch.cat([x, x2], dim=1)
        x = self.decoder_conv2(x)
        x = self.upsample3(x)
        if self.use_skip:
            x = torch.cat([x, x1], dim=1)
        x = self.decoder_conv3(x)
        x = self.upsample4(x)
        if self.use_skip:
            x = torch.cat([x, x0], dim=1)
        x = self.decoder_conv4(x)
        logits = self.out_conv(x)
        return logits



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

        self.encoder = UNetEncoder(input_channels=input_channels, starting_filters=starting_filters, basic_block=encoder_block)
        self.decoder = UNetDecoder(output_channels=output_channels, starting_filters=starting_filters, basic_block=decoder_block, use_skip_connections=use_skip_connections)

        self.reconstruction = reconstruction

    def forward(self, x):
        enc_feats = self.encoder(x)
        rec = self.decoder(enc_feats)
        return rec,enc_feats[-1] # Returns (Reconstruction/Prediction, Bottleneck Feature Map)
                   
def generate_model(reconstruction: bool = False, input_channels: int = 1, output_channels: int = 1, starting_filters: int = 32,use_skip_connections: bool = False):
    block_kwargs = dict(norm_layer=nn.InstanceNorm3d, nonlin=nn.LeakyReLU, dropout=0.1)
    encoder_block = MultiLayerConvDropoutNormNonlin.get_block_constructor(2, **block_kwargs)
    decoder_block = MultiLayerConvDropoutNormNonlin.get_block_constructor(2, **block_kwargs)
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