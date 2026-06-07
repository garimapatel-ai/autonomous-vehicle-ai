"""
Visualization utilities — BEV maps, trajectory plots, detection overlays, training curves.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from typing import List, Dict, Optional, Tuple
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CLASS_COLORS = {
    'car': '#2196F3', 'truck': '#FF5722', 'pedestrian': '#4CAF50',
    'cyclist': '#FFC107', 'motorcycle': '#9C27B0', 'bus': '#F44336',
    'traffic_sign': '#00BCD4', 'traffic_light': '#FF9800', 'unknown': '#9E9E9E'
}


def plot_bev_scene(ego_state: Dict, objects: List[Dict],
                   trajectories: Optional[List[List[Tuple[float, float]]]] = None,
                   path: Optional[List[Tuple[float, float]]] = None,
                   save_path: Optional[str] = None) -> plt.Figure:
    """
    Bird's Eye View scene plot showing ego vehicle, objects, predicted trajectories, and planned path.
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    ax.set_facecolor('#1a1a2e')
    ax.set_aspect('equal')

    # Road grid
    for x in range(-50, 51, 10):
        ax.axvline(x, color='#2a2a4e', linewidth=0.5, alpha=0.5)
    for y in range(-50, 51, 10):
        ax.axhline(y, color='#2a2a4e', linewidth=0.5, alpha=0.5)

    # Ego vehicle
    ego_x = ego_state.get('x', 0)
    ego_y = ego_state.get('y', 0)
    heading = ego_state.get('heading', 0)
    ego_rect = patches.FancyArrow(ego_x, ego_y,
                                   2.5 * np.cos(heading), 2.5 * np.sin(heading),
                                   width=2.0, color='#00E5FF', zorder=5)
    ax.add_patch(ego_rect)
    ax.plot(ego_x, ego_y, 'o', color='#00E5FF', markersize=10, zorder=6)
    ax.text(ego_x + 1, ego_y + 2, 'EGO', color='#00E5FF', fontsize=8, fontweight='bold')

    # Objects
    for i, obj in enumerate(objects):
        pos = obj.get('position', [0, 0])
        vel = obj.get('velocity', [0, 0])
        cls = obj.get('class_name', 'unknown')
        color = CLASS_COLORS.get(cls, '#9E9E9E')
        size = 4.0 if cls in ['truck', 'bus'] else 2.0

        rect = patches.Rectangle((pos[0] - size/2, pos[1] - size/2),
                                   size, size,
                                   linewidth=2, edgecolor=color,
                                   facecolor=color + '44', zorder=4)
        ax.add_patch(rect)
        # Velocity arrow
        speed = np.sqrt(vel[0]**2 + vel[1]**2)
        if speed > 0.5:
            ax.annotate('', xy=(pos[0] + vel[0], pos[1] + vel[1]),
                        xytext=(pos[0], pos[1]),
                        arrowprops=dict(arrowstyle='->', color=color, lw=1.5))
        ax.text(pos[0], pos[1] + size/2 + 0.5, cls[:3].upper(),
                color=color, fontsize=6, ha='center')

    # Predicted trajectories
    if trajectories:
        for i, traj in enumerate(trajectories):
            xs = [p[0] for p in traj]
            ys = [p[1] for p in traj]
            ax.plot(xs, ys, '--', color='#FF6B6B', alpha=0.6, linewidth=1.5, label='Predicted' if i == 0 else '')
            ax.scatter(xs[-1], ys[-1], color='#FF6B6B', s=40, zorder=3)

    # Planned path
    if path:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax.plot(xs, ys, '-', color='#69FF47', linewidth=2.5, alpha=0.8, label='Planned path', zorder=3)
        ax.scatter(xs[0], ys[0], color='#69FF47', s=80, marker='D', zorder=5)
        ax.scatter(xs[-1], ys[-1], color='#69FF47', s=100, marker='*', zorder=5)

    # Legend
    legend_elements = [patches.Patch(facecolor=c, label=cls.capitalize())
                       for cls, c in CLASS_COLORS.items() if cls != 'unknown']
    ax.legend(handles=legend_elements, loc='upper right', fontsize=7,
              facecolor='#1a1a2e', labelcolor='white', framealpha=0.8)

    ax.set_xlim(-55, 55)
    ax.set_ylim(-55, 55)
    ax.set_xlabel('X (m)', color='white')
    ax.set_ylabel('Y (m)', color='white')
    ax.set_title('Bird\'s Eye View — Autonomous Vehicle Scene', color='white', fontsize=14)
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_edgecolor('#444')
    fig.patch.set_facecolor('#0f0f1e')

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
        logger.info(f"BEV scene saved: {save_path}")

    return fig


def plot_training_curves(history: Dict[str, List[float]],
                          title: str = 'Training Progress',
                          save_path: Optional[str] = None) -> plt.Figure:
    """Plot loss and metric curves from training history."""
    metrics = list(history.keys())
    n = len(metrics)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows))
    axes = np.array(axes).flatten() if n > 1 else [axes]

    colors = ['#2196F3', '#4CAF50', '#FF5722', '#9C27B0', '#FFC107']

    for i, (key, values) in enumerate(history.items()):
        ax = axes[i]
        ax.plot(values, color=colors[i % len(colors)], linewidth=2)
        # Smoothed trend
        if len(values) > 5:
            window = max(3, len(values) // 10)
            smoothed = np.convolve(values, np.ones(window)/window, mode='valid')
            ax.plot(smoothed, color=colors[i % len(colors)], linewidth=2.5,
                    linestyle='--', alpha=0.7, label='smoothed')
        ax.set_title(key.replace('_', ' ').title(), fontsize=11)
        ax.set_xlabel('Epoch')
        ax.grid(True, alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Training curves saved: {save_path}")

    return fig


def plot_detection_results(image: np.ndarray, detections: List[Dict],
                            save_path: Optional[str] = None) -> plt.Figure:
    """Overlay bounding boxes and labels on a camera frame."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.imshow(image if image.max() <= 1.0 else image.astype(np.uint8))
    ax.axis('off')

    for det in detections:
        bbox = det.get('bbox', [0, 0, 100, 100])
        cls = det.get('class_name', 'unknown')
        conf = det.get('confidence', 0.0)
        color = CLASS_COLORS.get(cls, '#9E9E9E')

        x1, y1, x2, y2 = bbox
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                   linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
        ax.text(x1, y1 - 5, f"{cls} {conf:.2f}",
                color='white', fontsize=8,
                bbox=dict(facecolor=color, alpha=0.7, pad=2, edgecolor='none'))

    ax.set_title(f"Object Detection — {len(detections)} detections", fontsize=12)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_trajectory_prediction(history: List[Tuple[float, float]],
                                 predictions: List[List[Tuple[float, float]]],
                                 ground_truth: Optional[List[Tuple[float, float]]] = None,
                                 save_path: Optional[str] = None) -> plt.Figure:
    """Visualize multi-modal trajectory predictions vs ground truth."""
    fig, ax = plt.subplots(figsize=(10, 8))

    # History
    hx = [p[0] for p in history]
    hy = [p[1] for p in history]
    ax.plot(hx, hy, 'o-', color='#607D8B', linewidth=2, label='History', markersize=4)

    # Predicted modes
    cmap = plt.cm.Reds
    for i, pred in enumerate(predictions):
        px = [p[0] for p in pred]
        py = [p[1] for p in pred]
        alpha = 0.3 + 0.5 * (i / max(1, len(predictions) - 1))
        ax.plot(px, py, '--', color=cmap(0.4 + 0.5 * alpha), linewidth=1.5,
                alpha=alpha, label=f'Mode {i+1}' if i < 3 else '')
        ax.scatter(px[-1], py[-1], color=cmap(0.4 + 0.5 * alpha), s=60, zorder=4)

    # Ground truth
    if ground_truth:
        gx = [p[0] for p in ground_truth]
        gy = [p[1] for p in ground_truth]
        ax.plot(gx, gy, '-', color='#4CAF50', linewidth=2.5, label='Ground Truth', zorder=5)
        ax.scatter(gx[-1], gy[-1], color='#4CAF50', s=100, marker='*', zorder=6)

    ax.scatter(hx[0], hy[0], color='#2196F3', s=100, marker='D',
               label='Start', zorder=6)
    ax.legend(fontsize=9)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title('Multi-Modal Trajectory Prediction', fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Trajectory plot saved: {save_path}")

    return fig


if __name__ == '__main__':
    os.makedirs('data/plots', exist_ok=True)

    # BEV demo
    ego = {'x': 0, 'y': 0, 'heading': 0.3}
    objects = [
        {'position': [15, 3], 'velocity': [8, 0], 'class_name': 'car'},
        {'position': [-5, 12], 'velocity': [0, -5], 'class_name': 'pedestrian'},
        {'position': [30, -5], 'velocity': [12, 1], 'class_name': 'truck'},
        {'position': [8, -8], 'velocity': [0, 0], 'class_name': 'traffic_light'},
    ]
    path = [(i * 1.5, np.sin(i * 0.1) * 3) for i in range(30)]
    trajectories = [[(15 + i * 1.0, 3 + i * 0.2) for i in range(10)]]

    fig = plot_bev_scene(ego, objects, trajectories, path, 'data/plots/bev_scene.png')
    plt.close(fig)

    # Training curves demo
    epochs = 30
    history = {
        'train_loss': [2.0 * np.exp(-i/10) + np.random.uniform(0, 0.05) for i in range(epochs)],
        'val_loss': [2.2 * np.exp(-i/10) + np.random.uniform(0, 0.08) for i in range(epochs)],
        'mAP@50': [0.3 + 0.6 * (1 - np.exp(-i/8)) + np.random.uniform(-0.02, 0.02) for i in range(epochs)],
    }
    fig = plot_training_curves(history, 'Object Detection Training', 'data/plots/training_curves.png')
    plt.close(fig)

    # Trajectory prediction demo
    hist = [(i * 0.5, i * 0.1) for i in range(20)]
    preds = [[(20 + i * 0.5 + np.random.randn() * 0.3, 2 + i * j * 0.1) for i in range(15)]
             for j in range(3)]
    gt = [(20 + i * 0.5, 2 + i * 0.05) for i in range(15)]
    fig = plot_trajectory_prediction(hist, preds, gt, 'data/plots/trajectory_prediction.png')
    plt.close(fig)

    print("All visualizations generated in data/plots/")
