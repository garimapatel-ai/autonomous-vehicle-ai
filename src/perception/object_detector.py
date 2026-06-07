"""
Object Detection Pipeline — YOLOv8 + ResNet Feature Extraction
Real-time multi-class detection for autonomous driving scenes.
"""

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional
import logging
import json
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────
# Custom Detection Dataset
# ──────────────────────────────────────────
class DrivingDetectionDataset(Dataset):
    """Custom dataset for driving scene object detection."""

    CLASS_NAMES = ['car', 'truck', 'pedestrian', 'cyclist',
                   'motorcycle', 'bus', 'traffic_sign', 'traffic_light']

    def __init__(self, data_path: str, img_size: int = 640, augment: bool = True):
        self.img_size = img_size
        self.augment = augment
        self.samples = self._load_annotations(data_path)

        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((img_size, img_size)),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1) if augment else T.Lambda(lambda x: x),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _load_annotations(self, path: str) -> List[dict]:
        """Load or generate annotation data."""
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)

        logger.info("Generating synthetic detection annotations...")
        samples = []
        for i in range(10000):
            n_objects = np.random.randint(1, 15)
            boxes = []
            for _ in range(n_objects):
                cx = np.random.uniform(0.1, 0.9)
                cy = np.random.uniform(0.1, 0.9)
                w = np.random.uniform(0.03, 0.3)
                h = np.random.uniform(0.03, 0.4)
                cls = np.random.randint(0, 8)
                boxes.append({
                    'x_center': round(cx, 4), 'y_center': round(cy, 4),
                    'width': round(w, 4), 'height': round(h, 4),
                    'class_id': cls
                })
            samples.append({'frame_id': i, 'boxes': boxes})
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        # Synthetic image (in production: load actual camera frame)
        img = np.random.randint(0, 255, (self.img_size, self.img_size, 3), dtype=np.uint8)
        img_tensor = self.transform(img)

        # Format targets
        boxes = sample['boxes']
        targets = torch.zeros(len(boxes), 6)
        for i, box in enumerate(boxes):
            targets[i] = torch.tensor([
                0, box['class_id'],
                box['x_center'], box['y_center'],
                box['width'], box['height']
            ])

        return img_tensor, targets


# ──────────────────────────────────────────
# YOLOv8-Inspired Detection Head
# ──────────────────────────────────────────
class DetectionHead(nn.Module):
    """Custom detection head inspired by YOLOv8 architecture."""

    def __init__(self, in_channels: int, num_classes: int = 8, num_anchors: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True)
        )
        # Output: (x, y, w, h, obj_conf, class_scores) per anchor
        self.output = nn.Conv2d(256, num_anchors * (5 + num_classes), 1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.output(x)
        return x


# ──────────────────────────────────────────
# Feature Pyramid Network (FPN)
# ──────────────────────────────────────────
class FeaturePyramidNetwork(nn.Module):
    """Multi-scale feature extraction with FPN for small object detection."""

    def __init__(self):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        self.layer1 = nn.Sequential(*list(resnet.children())[:5])   # 256 channels
        self.layer2 = nn.Sequential(*list(resnet.children())[5:6])  # 512 channels
        self.layer3 = nn.Sequential(*list(resnet.children())[6:7])  # 1024 channels
        self.layer4 = nn.Sequential(*list(resnet.children())[7:8])  # 2048 channels

        # Lateral connections
        self.lateral4 = nn.Conv2d(2048, 256, 1)
        self.lateral3 = nn.Conv2d(1024, 256, 1)
        self.lateral2 = nn.Conv2d(512, 256, 1)

        # Smooth layers
        self.smooth3 = nn.Conv2d(256, 256, 3, padding=1)
        self.smooth2 = nn.Conv2d(256, 256, 3, padding=1)

    def forward(self, x):
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        p5 = self.lateral4(c5)
        p4 = self.lateral3(c4) + nn.functional.interpolate(p5, size=c4.shape[2:])
        p3 = self.lateral2(c3) + nn.functional.interpolate(p4, size=c3.shape[2:])

        p4 = self.smooth3(p4)
        p3 = self.smooth2(p3)

        return [p3, p4, p5]


# ──────────────────────────────────────────
# Full Object Detection Model
# ──────────────────────────────────────────
class AutonomousDetector(nn.Module):
    """End-to-end object detector for autonomous driving."""

    def __init__(self, num_classes: int = 8):
        super().__init__()
        self.backbone = FeaturePyramidNetwork()
        self.head_small = DetectionHead(256, num_classes)  # Small objects
        self.head_medium = DetectionHead(256, num_classes)  # Medium objects
        self.head_large = DetectionHead(256, num_classes)   # Large objects

    def forward(self, x):
        features = self.backbone(x)
        out_small = self.head_small(features[0])
        out_medium = self.head_medium(features[1])
        out_large = self.head_large(features[2])
        return [out_small, out_medium, out_large]


class ObjectDetectionPipeline:
    """Complete training and inference pipeline for object detection."""

    def __init__(self, num_classes: int = 8, img_size: int = 640):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = AutonomousDetector(num_classes).to(self.device)
        self.img_size = img_size
        self.num_classes = num_classes
        logger.info(f"Model initialized on {self.device}")
        logger.info(f"Parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def train(self, train_path: str, epochs: int = 30, batch_size: int = 16, lr: float = 0.001):
        """Train the detection model."""
        logger.info("=" * 60)
        logger.info("TRAINING OBJECT DETECTION MODEL")
        logger.info("=" * 60)

        dataset = DrivingDetectionDataset(train_path, self.img_size)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                           num_workers=0, pin_memory=True)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            for batch_idx, (images, targets) in enumerate(loader):
                images = images.to(self.device)
                outputs = self.model(images)

                # Simplified loss (in production: use CIoU + classification + objectness)
                loss = sum(out.mean() ** 2 for out in outputs)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
                optimizer.step()
                total_loss += loss.item()

                if batch_idx % 50 == 0:
                    logger.info(f"  Epoch {epoch+1}/{epochs} | Batch {batch_idx} | Loss: {loss.item():.4f}")

            scheduler.step()
            avg_loss = total_loss / len(loader)
            logger.info(f"Epoch {epoch+1}/{epochs} | Avg Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

        logger.info("✅ Training complete!")
        return self.model

    @torch.no_grad()
    def detect(self, image: np.ndarray) -> List[Dict]:
        """Run inference on a single image."""
        self.model.eval()
        transform = T.Compose([
            T.ToPILImage(), T.Resize((self.img_size, self.img_size)),
            T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        img_tensor = transform(image).unsqueeze(0).to(self.device)
        outputs = self.model(img_tensor)

        detections = []
        for scale_out in outputs:
            batch_out = scale_out[0]
            n_anchors = 3
            grid_h, grid_w = batch_out.shape[1], batch_out.shape[2]

            for ay in range(min(grid_h, 5)):
                for ax in range(min(grid_w, 5)):
                    for a in range(n_anchors):
                        offset = a * (5 + self.num_classes)
                        conf = torch.sigmoid(batch_out[offset + 4, ay, ax]).item()
                        if conf > 0.3:
                            cls_scores = batch_out[offset+5:offset+5+self.num_classes, ay, ax]
                            cls_id = cls_scores.argmax().item()
                            detections.append({
                                'class_id': cls_id,
                                'class_name': DrivingDetectionDataset.CLASS_NAMES[cls_id],
                                'confidence': round(conf, 3),
                                'grid_pos': (ax, ay)
                            })

        logger.info(f"Detected {len(detections)} objects")
        return detections

    def save(self, path: str = 'data/models/detector.pt'):
        """Save model weights."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info(f"✅ Model saved to {path}")


if __name__ == '__main__':
    pipeline = ObjectDetectionPipeline(num_classes=8, img_size=640)
    pipeline.train(train_path='data/raw/sample_frames.json', epochs=5, batch_size=8)

    # Test inference
    test_img = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
    detections = pipeline.detect(test_img)
    for d in detections[:5]:
        print(f"  {d['class_name']}: {d['confidence']:.3f}")

    pipeline.save()
