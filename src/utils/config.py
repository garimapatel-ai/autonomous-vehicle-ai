"""
Global configuration constants for the autonomous vehicle AI pipeline.
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class DataConfig:
    n_frames: int = 50000
    img_size: int = 640
    lidar_points: int = 120000
    num_classes: int = 8
    class_names: List[str] = field(default_factory=lambda: [
        'car', 'truck', 'pedestrian', 'cyclist',
        'motorcycle', 'bus', 'traffic_sign', 'traffic_light'
    ])
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    data_dir: str = 'data'


@dataclass
class PerceptionConfig:
    img_size: int = 640
    num_classes: int = 8
    fpn_out_channels: int = 256
    num_anchors: int = 3
    conf_threshold: float = 0.3
    nms_threshold: float = 0.45
    max_detections: int = 100
    # LiDAR
    lidar_range: float = 100.0
    voxel_size: Tuple[float, float, float] = (0.2, 0.2, 0.4)
    max_points_per_voxel: int = 32
    # Fusion
    fusion_method: str = 'attention'  # 'concat', 'attention', 'weighted'


@dataclass
class PredictionConfig:
    max_objects: int = 32
    feature_dim: int = 64
    hidden_dim: int = 256
    num_layers: int = 2
    prediction_horizon: int = 10   # timesteps
    history_length: int = 20
    dt: float = 0.1                # seconds per timestep
    # Transformer
    num_heads: int = 8
    num_transformer_layers: int = 3
    dropout: float = 0.1


@dataclass
class DecisionConfig:
    state_dim: int = 128
    action_dim: int = 8
    hidden_dim: int = 256
    # PPO
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coeff: float = 0.01
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    # Safety
    emergency_brake_ttc: float = 2.0   # time-to-collision threshold (s)
    min_follow_distance: float = 5.0    # meters


@dataclass
class TrainingConfig:
    epochs: int = 30
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 0.01
    grad_clip: float = 10.0
    scheduler: str = 'cosine'
    warmup_epochs: int = 3
    save_dir: str = 'data/models'
    log_interval: int = 50


@dataclass
class DeploymentConfig:
    onnx_opset: int = 17
    trt_fp16: bool = True
    trt_int8: bool = False
    max_batch_size: int = 4
    max_latency_ms: float = 50.0
    model_dir: str = 'data/models'


@dataclass
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    prediction: PredictionConfig = field(default_factory=PredictionConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    deployment: DeploymentConfig = field(default_factory=DeploymentConfig)
    seed: int = 42
    device: str = 'auto'  # 'auto', 'cpu', 'cuda'
    mlflow_uri: str = 'mlruns'
    wandb_project: str = 'autonomous-vehicle-ai'


CONFIG = AppConfig()
