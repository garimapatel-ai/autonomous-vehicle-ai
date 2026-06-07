"""
Multi-Modal Sensor Fusion
Fuses camera, LiDAR, and radar data into unified scene representation.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CameraEncoder(nn.Module):
    """Encodes camera RGB features."""
    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(3, 2, 1),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(256, out_dim)

    def forward(self, x):
        x = self.conv(x).flatten(1)
        return self.fc(x)


class LiDAREncoder(nn.Module):
    """PointNet-inspired encoder for LiDAR point clouds."""
    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.mlp1 = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU())
        self.mlp2 = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, out_dim))

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """points: (B, N, 4) — x, y, z, intensity"""
        feat = self.mlp1(points)
        feat = feat.max(dim=1)[0]  # Max pooling (global feature)
        return self.mlp2(feat)


class RadarEncoder(nn.Module):
    """Encodes radar range-doppler features."""
    def __init__(self, input_dim: int = 5, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, out_dim)
        )

    def forward(self, x):
        return self.net(x)


class SensorFusionNetwork(nn.Module):
    """Late fusion of camera, LiDAR, and radar features."""

    def __init__(self, fusion_dim: int = 512, n_classes: int = 8):
        super().__init__()
        self.camera_enc = CameraEncoder(256)
        self.lidar_enc = LiDAREncoder(256)
        self.radar_enc = RadarEncoder(5, 128)

        # Cross-attention fusion
        self.cross_attn = nn.MultiheadAttention(embed_dim=256, num_heads=8, batch_first=True)

        # Fusion MLP
        self.fusion = nn.Sequential(
            nn.Linear(256 + 256 + 128, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(fusion_dim, 256),
            nn.ReLU()
        )

        # Scene classification head
        self.classifier = nn.Linear(256, n_classes)

        # Depth estimation head
        self.depth_head = nn.Linear(256, 1)

    def forward(self, camera_img: torch.Tensor, lidar_points: torch.Tensor,
                radar_data: torch.Tensor) -> Dict[str, torch.Tensor]:
        cam_feat = self.camera_enc(camera_img)
        lidar_feat = self.lidar_enc(lidar_points)
        radar_feat = self.radar_enc(radar_data)

        # Cross-attention between camera and LiDAR
        cam_lidar = torch.stack([cam_feat, lidar_feat], dim=1)
        attn_out, _ = self.cross_attn(cam_lidar, cam_lidar, cam_lidar)
        fused_cam_lidar = attn_out.mean(dim=1)

        # Concatenate all modalities
        fused = torch.cat([fused_cam_lidar, lidar_feat, radar_feat], dim=-1)
        scene_feat = self.fusion(fused)

        return {
            'scene_features': scene_feat,
            'class_logits': self.classifier(scene_feat),
            'depth_estimate': self.depth_head(scene_feat).squeeze(-1),
        }


class SensorFusionPipeline:
    """Complete sensor fusion pipeline."""

    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = SensorFusionNetwork().to(self.device)
        logger.info(f"Sensor Fusion Network on {self.device}")
        logger.info(f"Parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def fuse(self, camera: np.ndarray, lidar: np.ndarray, radar: np.ndarray) -> Dict:
        """Fuse multi-modal sensor inputs."""
        self.model.eval()
        with torch.no_grad():
            cam_t = torch.FloatTensor(camera).permute(0, 3, 1, 2).to(self.device) if camera.ndim == 4 \
                else torch.FloatTensor(camera).unsqueeze(0).permute(0, 3, 1, 2).to(self.device)
            lid_t = torch.FloatTensor(lidar).to(self.device) if lidar.ndim == 3 \
                else torch.FloatTensor(lidar).unsqueeze(0).to(self.device)
            rad_t = torch.FloatTensor(radar).to(self.device) if radar.ndim == 2 \
                else torch.FloatTensor(radar).unsqueeze(0).to(self.device)

            outputs = self.model(cam_t, lid_t, rad_t)

        return {k: v.cpu().numpy() for k, v in outputs.items()}


if __name__ == '__main__':
    pipeline = SensorFusionPipeline()

    # Simulate sensor inputs
    camera = np.random.rand(1, 224, 224, 3).astype(np.float32)
    lidar = np.random.rand(1, 10000, 4).astype(np.float32)
    radar = np.random.rand(1, 5).astype(np.float32)

    result = pipeline.fuse(camera, lidar, radar)
    print(f"Scene features shape: {result['scene_features'].shape}")
    print(f"Class logits shape: {result['class_logits'].shape}")
    print(f"Depth estimate: {result['depth_estimate']}")
