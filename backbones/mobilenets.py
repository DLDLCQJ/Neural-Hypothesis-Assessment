import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable

# Helper function for 3D convolution with batch normalization and ReLU6
def conv_bn(inp, oup, stride):
    return nn.Sequential(
        nn.Conv3d(inp, oup, kernel_size=3, stride=stride, padding=(1,1,1), bias=False),
        nn.BatchNorm3d(oup),
        nn.ReLU6(inplace=True)
    )

# Helper function for 1x1x1 convolution with batch normalization and ReLU6
def conv_1x1x1_bn(inp, oup):
    return nn.Sequential(
        nn.Conv3d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm3d(oup),
        nn.ReLU6(inplace=True)
    )

# Inverted Residual block for 3D inputs
class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        hidden_dim = round(inp * expand_ratio)
        # Residual connection is used if stride is (1,1,1) and input/output channels match
        self.use_res_connect = self.stride == (1,1,1) and inp == oup

        if expand_ratio == 1:
            # Special case: no expansion, directly depthwise followed by pointwise
            self.conv = nn.Sequential(
                # Depthwise convolution
                nn.Conv3d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm3d(hidden_dim),
                nn.ReLU6(inplace=True),
                # Pointwise convolution (linear, no activation after)
                nn.Conv3d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm3d(oup),
            )
        else:
            # Standard inverted residual: expand, depthwise, project
            self.conv = nn.Sequential(
                # Pointwise expansion
                nn.Conv3d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm3d(hidden_dim),
                nn.ReLU6(inplace=True),
                # Depthwise convolution
                nn.Conv3d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm3d(hidden_dim),
                nn.ReLU6(inplace=True),
                # Pointwise projection (linear)
                nn.Conv3d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm3d(oup),
            )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)

# MobileNetV2 adapted for 3D inputs
class MobileNetV2(nn.Module):
    def __init__(self, input_channels=1, output_size=1):
        super(MobileNetV2, self).__init__()
        block = InvertedResidual
        input_channel = 32  # Initial number of channels
        last_channel = 1280  # Final number of channels before classifier
        # Architecture settings: [expansion factor, output channels, num blocks, stride]
        interverted_residual_setting = [
            [1,  16, 1, (1,1,1)],  # No downsampling
            [6,  24, 2, (2,2,2)],  # Downsample all dimensions
            [6,  32, 3, (2,2,2)],
            [6,  64, 4, (2,2,2)],
            [6,  96, 3, (1,1,1)],
            [6, 160, 3, (2,2,2)],
            [6, 320, 1, (1,1,1)],
        ]
    
        # First layer with spatial-only downsampling (optional adjustment)
        self.features = [conv_bn(input_channels, input_channel,  stride=(1,2,2))] 

        # Build inverted residual blocks
        for t, c, n, s in interverted_residual_setting:
            output_channel = int(c)
            for i in range(n):
                stride = s if i == 0 else (1,1,1)  # Stride only on first block of each group
                self.features.append(block(input_channel, output_channel, stride, t))
                input_channel = output_channel

        # Final expansion layer before classifier
        self.features.append(conv_1x1x1_bn(input_channel, last_channel))
        self.features = nn.Sequential(*self.features)

        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),  # Reduce to [batch, last_channel, 1, 1, 1]
            nn.Flatten(),             # To [batch, last_channel]
            nn.Dropout(0.2),
            nn.Linear(last_channel,output_size), 
        )

        #self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    # def _initialize_weights(self):
    #     for m in self.modules():
    #         if isinstance(m, nn.Conv3d):
    #             n = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
    #             m.weight.data.normal_(0, math.sqrt(2. / n))  # Kaiming-like initialization
    #             if m.bias is not None:
    #                 m.bias.data.zero_()
    #         elif isinstance(m, nn.BatchNorm3d):
    #             m.weight.data.fill_(1)
    #             m.bias.data.zero_()
    #         elif isinstance(m, nn.Linear):
    #             m.weight.data.normal_(0, 0.01)
    #             m.bias.data.zero_()

# Factory function to create the model
def generate_model(**kwargs):
    return MobileNetV2(**kwargs)