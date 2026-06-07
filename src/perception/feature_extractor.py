"""
CNN Feature Extraction — ResNet-50 / EfficientNet-B4 backbone for driving scene understanding.
Extracts rich visual embeddings used by both detection and trajectory prediction modules.
"""

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from typing import Dict, List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ResNetFeatureExtractor(nn.Module):
    """ResNet-50 backbone that returns multi-scale feature maps."""

    def __init__(self, pretrained: bool = True, freeze_layers: int = 2):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)

        self.stem = nn.Sequential(*list(resnet.children())[:4])    # 64ch
        self.layer1 = resnet.layer1   # 256ch
        self.layer2 = resnet.layer2   # 512ch
        self.layer3 = resnet.layer3   # 1024ch
        self.layer4 = resnet.layer4   # 2048ch

        # Freeze early layers to retain general ImageNet features
        for i, child in enumerate(list(resnet.children())[:freeze_layers + 4]):
            for p in child.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        c1 = self.stem(x)
        c2 = self.layer1(c1)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return {'c2': c2, 'c3': c3, 'c4': c4, 'c5': c5}


class EfficientNetFeatureExtractor(nn.Module):
    """EfficientNet-B4 backbone for higher accuracy at lower latency."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        efficientnet = models.efficientnet_b4(
            weights=models.EfficientNet_B4_Weights.DEFAULT if pretrained else None
        )
        self.features = efficientnet.features
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)
        return self.pool(feats).flatten(1)   # (B, 1792)


class SceneFeatureExtractor(nn.Module):
    """
    Multi-task scene understanding head on top of a CNN backbone.
    Produces embeddings for: scene classification, depth estimation, lane detection.
    """

    def __init__(self, backbone: str = 'resnet50', embed_dim: int = 512):
        super().__init__()
        self.backbone_name = backbone

        if backbone == 'resnet50':
            self.backbone = ResNetFeatureExtractor()
            feat_dim = 2048
        else:
            self.backbone = EfficientNetFeatureExtractor()
            feat_dim = 1792

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.scene_head = nn.Sequential(
            nn.Linear(feat_dim, embed_dim), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(embed_dim, embed_dim)
        )
        # Depth estimation (single channel map)
        self.depth_head = nn.Sequential(
            nn.ConvTranspose2d(1024, 256, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1), nn.Sigmoid()
        )
        # Lane probability head
        self.lane_head = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.ReLU(inplace=True),
            nn.Linear(256, 5)   # 5-lane probability scores
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.backbone_name == 'resnet50':
            feats = self.backbone(x)
            c5 = feats['c5']
            c4 = feats['c4']
            global_feat = self.pool(c5).flatten(1)
            depth_map = self.depth_head(c4)
        else:
            global_feat = self.backbone(x)
            depth_map = None

        scene_embed = self.scene_head(global_feat)
        lane_scores = self.lane_head(global_feat)

        return {
            'embedding': scene_embed,      # (B, embed_dim)
            'lane_scores': lane_scores,    # (B, 5)
            'depth_map': depth_map,        # (B, 1, H, W) or None
        }


class FeatureExtractionPipeline:
    """Inference-ready wrapper for scene feature extraction."""

    def __init__(self, backbone: str = 'resnet50', embed_dim: int = 512):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = SceneFeatureExtractor(backbone, embed_dim).to(self.device)
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((640, 640)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        n_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Feature extractor ({backbone}) on {self.device} | Params: {n_params:,}")

    @torch.no_grad()
    def extract(self, image: np.ndarray) -> Dict:
        """Extract features from a single RGB image (H, W, 3)."""
        self.model.eval()
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        outputs = self.model(tensor)
        return {k: v.cpu().numpy() if v is not None else None for k, v in outputs.items()}

    def train(self, epochs: int = 10, batch_size: int = 16):
        """Train the feature extractor with synthetic data."""
        logger.info("=" * 60)
        logger.info("TRAINING FEATURE EXTRACTOR")
        logger.info("=" * 60)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4, weight_decay=0.01)
        scene_loss_fn = nn.MSELoss()
        lane_loss_fn = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0.0
            for _ in range(50):
                imgs = torch.randn(batch_size, 3, 640, 640).to(self.device)
                gt_embed = torch.randn(batch_size, 512).to(self.device)
                gt_lanes = torch.randint(0, 5, (batch_size,)).to(self.device)

                out = self.model(imgs)
                loss = scene_loss_fn(out['embedding'], gt_embed) + \
                       lane_loss_fn(out['lane_scores'], gt_lanes)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            logger.info(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/50:.4f}")

        logger.info("Feature extractor training complete!")


if __name__ == '__main__':
    pipeline = FeatureExtractionPipeline(backbone='resnet50')
    pipeline.train(epochs=3)

    test_img = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
    features = pipeline.extract(test_img)
    print(f"\nEmbedding shape: {features['embedding'].shape}")
    print(f"Lane scores: {features['lane_scores']}")
    if features['depth_map'] is not None:
        print(f"Depth map shape: {features['depth_map'].shape}")
