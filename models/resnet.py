"""ResNet descriptor scaffold with GeM or average pooling."""

import torch
import torch.nn.functional as F
from torchvision import models

from models.gem import GeM
from models.netvlad import NetVLAD
from models.salad import SALAD 


class ResNetDescriptor(torch.nn.Module):
    def __init__(
        self,
        aggregation="gem",
        pretrained=False,
        backbone_training="full",
        backbone_name="resnet50",
        num_clusters=64,
        crop_layer="layer3",
        # SALAD parameters
        cluster_dim=128,     
        token_dim=256,      
        salad_dropout=0.3, 
    ):
        super().__init__()
        if backbone_training not in {"frozen", "full", "layer3"}:
            raise ValueError(f"Unsupported backbone training mode: {backbone_training}")
        if aggregation not in {"gem", "avg","netvlad", "salad"}:
            raise ValueError(f"Unsupported aggregation: {aggregation}")
        if crop_layer not in {"layer3", "layer4"}:
            raise ValueError(f"Unsupported crop layer: {crop_layer}")

        if backbone_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            resnet = models.resnet50(weights=weights)
            self.output_dim = 2048 if crop_layer == "layer4" else 1024
        elif backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            resnet = models.resnet18(weights=weights)
            self.output_dim = 512 if crop_layer == "layer4" else 256
            if aggregation == "netvlad":
                self.netvlad = NetVLAD(num_clusters=num_clusters, dim=self.output_dim)
                self.output_dim = num_clusters * self.output_dim
            if aggregation == "gem":
                self.gem = GeM()
            if aggregation == "salad":
                self.salad = SALAD(
                    num_channels=self.output_dim,
                    num_clusters=num_clusters,
                    cluster_dim=cluster_dim,
                    token_dim=token_dim,
                    dropout=salad_dropout
                )
                self.output_dim = self.salad.output_dim

        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.backbone_training = backbone_training
        self.backbone_name = backbone_name
        self.crop_layer = crop_layer
        self.backbone = resnet
        self.aggregation = aggregation
       
        if backbone_training == "layer3":
            for parameter in self.backbone.parameters():
                parameter.requires_grad_(False)
            for parameter in self.backbone.layer3.parameters():
                parameter.requires_grad_(True)
        else:
             for parameter in self.backbone.parameters():
                        parameter.requires_grad_(backbone_training == "full")
            

    def forward(self, images):
        features = self.extract_features(images)
        descriptors = self.pool_features(features)
        return F.normalize(descriptors.flatten(1), p=2, dim=1)

    def extract_features(self, images):
        """Return the required spatial feature map from the ResNet backbone."""
        x = self.backbone.conv1(images)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        if self.crop_layer == "layer4":
            x = self.backbone.layer4(x)
        return x
        

    def pool_features(self, features):
        """Aggregate a spatial feature map into one vector per image."""
        if self.aggregation == "avg":
            return F.adaptive_avg_pool2d(features, 1)
        elif self.aggregation == "netvlad":
            return self.netvlad(features)
        elif self.aggregation == "gem":
            return self.gem_pool(features)
        elif self.aggregation == "salad":
            return self.salad(features)
        raise ValueError(f"Unsupported aggregation: {self.aggregation}")

    def gem_pool(self, features):
        return self.gem(features)

    def train(self, mode=True):
        super().train(mode)
        if self.backbone_training == "frozen":
            for module in self.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.eval()
        elif self.backbone_training == "layer3":
            for block in (self.backbone.bn1, self.backbone.layer1, self.backbone.layer2):
                for module in block.modules():
                    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                        module.eval()            
        return self
