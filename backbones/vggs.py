import torch
import torch.nn as nn
import torch.nn.functional as F

class VGG(nn.Module):
    def __init__(self, input_channels, num_classes, model_depth):
        super(VGG, self).__init__()
        
        self.model_depth = model_depth
        self.features = nn.ModuleList()
        
        # Define convolutional blocks based on model_depth
        if model_depth >= 1:
            self.features.append(nn.Sequential(
                nn.Conv3d(input_channels, 64, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.Conv3d(64, 64, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool3d(kernel_size=2, stride=2)
            ))
        
        if model_depth >= 2:
            self.features.append(nn.Sequential(
                nn.Conv3d(64, 128, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.Conv3d(128, 128, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool3d(kernel_size=2, stride=2)
            ))
        
        if model_depth >= 3:
            self.features.append(nn.Sequential(
                nn.Conv3d(128, 256, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.Conv3d(256, 256, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.Conv3d(256, 256, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool3d(kernel_size=2, stride=2)
            ))
        
        if model_depth >= 4:
            self.features.append(nn.Sequential(
                nn.Conv3d(256, 512, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.Conv3d(512, 512, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.Conv3d(512, 512, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool3d(kernel_size=2, stride=2)
            ))
        
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        
        # Determine the number of channels after the last convolutional block
        if model_depth == 1:
            last_channels = 64
        elif model_depth == 2:
            last_channels = 128
        elif model_depth == 3:
            last_channels = 256
        elif model_depth >= 4:
            last_channels = 512
        
        self.fc1 = nn.Linear(last_channels, 4096)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(4096, num_classes)
        #self.dropout2 = nn.Dropout(0.5)
        
    def forward(self, x):
        for layer in self.features:
            x = layer(x)
        x = self.global_avg_pool(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = self.fc2(x)
        # x = self.dropout2(x)
        return x

def generate_model(model_depth, output_size, input_channels):
    assert model_depth in [1, 2, 3, 4], "model_depth must be between 1 and 4"
    model = VGG(input_channels, output_size, model_depth)
    return model