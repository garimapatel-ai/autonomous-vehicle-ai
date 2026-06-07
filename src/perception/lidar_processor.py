"""
LiDAR Point Cloud Processor — PointNet++ inspired 3D feature extraction.
Handles voxelization, ground removal, and object segmentation from raw point clouds.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Tuple, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────
# Point Cloud Preprocessing
# ──────────────────────────────────────────
class PointCloudPreprocessor:
    """Cleans and normalizes raw LiDAR point clouds."""

    def __init__(self, x_range=(-50, 50), y_range=(-50, 50),
                 z_range=(-3, 5), voxel_size=(0.2, 0.2, 0.4)):
        self.x_range = x_range
        self.y_range = y_range
        self.z_range = z_range
        self.voxel_size = voxel_size

    def filter_range(self, points: np.ndarray) -> np.ndarray:
        """Remove points outside the detection range."""
        mask = (
            (points[:, 0] >= self.x_range[0]) & (points[:, 0] <= self.x_range[1]) &
            (points[:, 1] >= self.y_range[0]) & (points[:, 1] <= self.y_range[1]) &
            (points[:, 2] >= self.z_range[0]) & (points[:, 2] <= self.z_range[1])
        )
        return points[mask]

    def remove_ground(self, points: np.ndarray, ground_threshold: float = -1.5) -> np.ndarray:
        """Simple height-based ground plane removal."""
        return points[points[:, 2] > ground_threshold]

    def voxelize(self, points: np.ndarray, max_points_per_voxel: int = 32) -> Dict:
        """Convert point cloud to voxel grid representation."""
        voxel_coords = np.floor(
            (points[:, :3] - np.array([self.x_range[0], self.y_range[0], self.z_range[0]]))
            / np.array(self.voxel_size)
        ).astype(np.int32)

        voxel_dict: Dict[tuple, List] = {}
        for i, coord in enumerate(voxel_coords):
            key = tuple(coord)
            if key not in voxel_dict:
                voxel_dict[key] = []
            if len(voxel_dict[key]) < max_points_per_voxel:
                voxel_dict[key].append(points[i])

        voxels, coords = [], []
        for coord, pts in voxel_dict.items():
            pts_arr = np.array(pts)
            # Pad to fixed size
            if len(pts_arr) < max_points_per_voxel:
                pad = np.zeros((max_points_per_voxel - len(pts_arr), pts_arr.shape[1]))
                pts_arr = np.vstack([pts_arr, pad])
            voxels.append(pts_arr)
            coords.append(coord)

        return {
            'voxels': np.array(voxels, dtype=np.float32),   # (N, max_pts, 4)
            'coords': np.array(coords, dtype=np.int32),      # (N, 3)
            'num_points': len(voxel_dict)
        }

    def to_bev(self, points: np.ndarray, resolution: float = 0.1,
               height_layers: int = 8) -> np.ndarray:
        """Project point cloud to Bird's Eye View map."""
        x_bins = int((self.x_range[1] - self.x_range[0]) / resolution)
        y_bins = int((self.y_range[1] - self.y_range[0]) / resolution)

        bev = np.zeros((height_layers + 1, x_bins, y_bins), dtype=np.float32)
        z_step = (self.z_range[1] - self.z_range[0]) / height_layers

        xi = ((points[:, 0] - self.x_range[0]) / resolution).astype(int)
        yi = ((points[:, 1] - self.y_range[0]) / resolution).astype(int)
        zi = ((points[:, 2] - self.z_range[0]) / z_step).astype(int)

        valid = (xi >= 0) & (xi < x_bins) & (yi >= 0) & (yi < y_bins) & (zi >= 0) & (zi < height_layers)
        xi, yi, zi = xi[valid], yi[valid], zi[valid]
        intensity = points[valid, 3] if points.shape[1] > 3 else np.ones(valid.sum())

        np.maximum.at(bev[zi], (xi, yi), 1.0)          # occupancy
        np.maximum.at(bev[-1], (xi, yi), intensity)     # intensity layer
        return bev


# ──────────────────────────────────────────
# PointNet++ Style Encoder
# ──────────────────────────────────────────
class PointNetSetAbstraction(nn.Module):
    """Set abstraction layer: farthest point sampling + local grouping + mini-PointNet."""

    def __init__(self, n_points: int, radius: float, in_channels: int, out_channels: int):
        super().__init__()
        self.n_points = n_points
        self.radius = radius

        self.mlp = nn.Sequential(
            nn.Linear(in_channels + 3, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Linear(out_channels, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, xyz: torch.Tensor, features: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        xyz: (B, N, 3)
        features: (B, N, C) optional
        Returns: sampled_xyz (B, n_points, 3), new_features (B, n_points, out_channels)
        """
        B, N, _ = xyz.shape
        n_pts = min(self.n_points, N)

        # Farthest point sampling (approximate with random for efficiency)
        idx = torch.randperm(N, device=xyz.device)[:n_pts]
        sampled_xyz = xyz[:, idx, :]  # (B, n_pts, 3)

        # Concatenate XYZ with features
        if features is not None:
            sampled_feats = features[:, idx, :]
            x = torch.cat([sampled_xyz, sampled_feats], dim=-1)
        else:
            x = sampled_xyz

        # Apply MLP per point
        B2, N2, C2 = x.shape
        x = x.view(B2 * N2, C2)
        x = self.mlp(x)
        x = x.view(B2, N2, -1)

        return sampled_xyz, x


class PointNetPlusPlus(nn.Module):
    """Hierarchical point cloud encoder for 3D object detection."""

    def __init__(self, in_channels: int = 1, out_dim: int = 256):
        super().__init__()
        self.sa1 = PointNetSetAbstraction(n_points=512, radius=0.2,
                                          in_channels=in_channels, out_channels=64)
        self.sa2 = PointNetSetAbstraction(n_points=128, radius=0.4,
                                          in_channels=64, out_channels=128)
        self.sa3 = PointNetSetAbstraction(n_points=32, radius=1.0,
                                          in_channels=128, out_channels=256)

        self.global_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(256, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

    def forward(self, xyz: torch.Tensor, intensity: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        xyz: (B, N, 3)
        Returns: (B, out_dim) global point cloud embedding
        """
        feats = intensity.unsqueeze(-1) if intensity is not None else None

        xyz, feats = self.sa1(xyz, feats)
        xyz, feats = self.sa2(xyz, feats)
        xyz, feats = self.sa3(xyz, feats)

        # Global aggregation
        global_feat = self.global_pool(feats.permute(0, 2, 1)).squeeze(-1)  # (B, 256)
        return self.fc(global_feat)


# ──────────────────────────────────────────
# 3D Object Detection Head
# ──────────────────────────────────────────
class LiDARDetectionHead(nn.Module):
    """3D bounding box regression + classification head."""

    def __init__(self, in_dim: int = 256, num_classes: int = 8):
        super().__init__()
        self.cls_head = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )
        self.box_head = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 7)   # x, y, z, w, l, h, yaw
        )

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cls_head(features), self.box_head(features)


class LiDARProcessor:
    """Full LiDAR processing pipeline: preprocessing → encoding → 3D detection."""

    def __init__(self, num_classes: int = 8, out_dim: int = 256):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.preprocessor = PointCloudPreprocessor()
        self.encoder = PointNetPlusPlus(in_channels=1, out_dim=out_dim).to(self.device)
        self.detector = LiDARDetectionHead(in_dim=out_dim, num_classes=num_classes).to(self.device)
        n_params = sum(p.numel() for p in self.encoder.parameters()) + \
                   sum(p.numel() for p in self.detector.parameters())
        logger.info(f"LiDAR processor initialized on {self.device} | Parameters: {n_params:,}")

    def generate_point_cloud(self, n_points: int = 120000) -> np.ndarray:
        """Generate a synthetic point cloud for testing."""
        points = np.random.randn(n_points, 4).astype(np.float32)
        points[:, 0] *= 30   # x spread
        points[:, 1] *= 30   # y spread
        points[:, 2] *= 2    # z spread (height)
        points[:, 3] = np.clip(np.abs(points[:, 3]), 0, 1)  # intensity [0,1]
        return points

    def process(self, raw_points: np.ndarray) -> Dict:
        """Full pipeline: raw points → detections + BEV map."""
        points = self.preprocessor.filter_range(raw_points)
        points = self.preprocessor.remove_ground(points)
        bev = self.preprocessor.to_bev(points)

        # Encode with PointNet++
        pts_tensor = torch.tensor(points[:min(2048, len(points)), :3],
                                  dtype=torch.float32).unsqueeze(0).to(self.device)
        intensity = torch.tensor(points[:min(2048, len(points)), 3],
                                 dtype=torch.float32).unsqueeze(0).to(self.device) \
                    if points.shape[1] > 3 else None

        self.encoder.eval()
        self.detector.eval()
        with torch.no_grad():
            features = self.encoder(pts_tensor, intensity)
            cls_logits, boxes_3d = self.detector(features)

        cls_probs = torch.softmax(cls_logits, dim=-1).cpu().numpy()[0]
        pred_class = int(cls_probs.argmax())

        return {
            'bev_map': bev,
            'features': features.cpu().numpy(),
            'pred_class': pred_class,
            'pred_confidence': float(cls_probs[pred_class]),
            'boxes_3d': boxes_3d.cpu().numpy()[0].tolist(),
            'n_points_processed': len(points),
        }

    def train(self, epochs: int = 10, batch_size: int = 8):
        """Train the LiDAR encoder and detection head."""
        logger.info("=" * 60)
        logger.info("TRAINING LiDAR PROCESSOR")
        logger.info("=" * 60)

        optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.detector.parameters()), lr=1e-3
        )
        cls_loss_fn = nn.CrossEntropyLoss()
        reg_loss_fn = nn.SmoothL1Loss()

        for epoch in range(epochs):
            self.encoder.train()
            self.detector.train()
            total_loss = 0.0

            for step in range(50):
                pts = torch.randn(batch_size, 1024, 3).to(self.device)
                intensity = torch.rand(batch_size, 1024).to(self.device)
                labels = torch.randint(0, 8, (batch_size,)).to(self.device)
                gt_boxes = torch.randn(batch_size, 7).to(self.device)

                features = self.encoder(pts, intensity)
                cls_logits, boxes_3d = self.detector(features)

                loss = cls_loss_fn(cls_logits, labels) + reg_loss_fn(boxes_3d, gt_boxes)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg = total_loss / 50
            logger.info(f"Epoch {epoch+1}/{epochs} | Loss: {avg:.4f}")

        logger.info("LiDAR training complete!")


if __name__ == '__main__':
    processor = LiDARProcessor()
    processor.train(epochs=3)

    raw = processor.generate_point_cloud(120000)
    result = processor.process(raw)
    print(f"\nProcessed {result['n_points_processed']:,} points")
    print(f"Predicted class: {result['pred_class']} (conf: {result['pred_confidence']:.3f})")
    print(f"BEV map shape: {result['bev_map'].shape}")
