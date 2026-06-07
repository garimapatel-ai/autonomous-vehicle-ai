"""
Trajectory Prediction Module
LSTM + Transformer hybrid for multi-agent trajectory forecasting.
"""

import numpy as np
import torch
import torch.nn as nn
import math
from torch.utils.data import Dataset, DataLoader
from typing import Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for Transformer."""
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TrajectoryTransformer(nn.Module):
    """Transformer encoder for trajectory sequence modeling."""
    def __init__(self, input_dim: int = 6, d_model: int = 128, nhead: int = 8,
                 num_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 4, dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        return self.norm(x)


class HybridTrajectoryPredictor(nn.Module):
    """LSTM + Transformer hybrid model for trajectory prediction.
    
    Input: Past trajectory (T_obs timesteps × features)
    Output: Future trajectory (T_pred timesteps × 2 [x, y])
    """
    def __init__(self, input_dim: int = 6, hidden_dim: int = 128,
                 obs_len: int = 20, pred_len: int = 30):
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len

        # LSTM branch — captures sequential motion patterns
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2,
                           batch_first=True, dropout=0.2, bidirectional=True)
        self.lstm_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        # Transformer branch — captures long-range dependencies
        self.transformer = TrajectoryTransformer(input_dim, hidden_dim)

        # Fusion + prediction head
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, pred_len * 2)
        )

    def forward(self, x):
        # LSTM branch
        lstm_out, _ = self.lstm(x)
        lstm_feat = self.lstm_proj(lstm_out[:, -1, :])

        # Transformer branch
        trans_out = self.transformer(x)
        trans_feat = trans_out[:, -1, :]

        # Fuse both branches
        fused = self.fusion(torch.cat([lstm_feat, trans_feat], dim=-1))

        # Predict future trajectory
        pred = self.predictor(fused)
        pred = pred.view(-1, self.pred_len, 2)

        return pred


class TrajectoryDataset(Dataset):
    """Synthetic trajectory dataset for training."""

    def __init__(self, n_samples: int = 20000, obs_len: int = 20, pred_len: int = 30):
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.total_len = obs_len + pred_len
        self.trajectories = self._generate(n_samples)

    def _generate(self, n: int):
        """Generate realistic vehicle trajectories."""
        trajs = []
        for _ in range(n):
            # Random motion pattern
            pattern = np.random.choice(['straight', 'curve', 'lane_change', 'stop'])
            t = np.arange(self.total_len) * 0.1  # 100ms timesteps

            if pattern == 'straight':
                speed = np.random.uniform(5, 25)
                x = speed * t + np.random.normal(0, 0.1, self.total_len).cumsum()
                y = np.random.normal(0, 0.05, self.total_len).cumsum()
            elif pattern == 'curve':
                radius = np.random.uniform(20, 100)
                angle = t * np.random.uniform(0.3, 1.5)
                x = radius * np.sin(angle) + np.random.normal(0, 0.1, self.total_len)
                y = radius * (1 - np.cos(angle)) + np.random.normal(0, 0.1, self.total_len)
            elif pattern == 'lane_change':
                speed = np.random.uniform(10, 20)
                x = speed * t
                y = 3.7 * np.tanh((t - t[self.total_len//2]) * 2) + np.random.normal(0, 0.05, self.total_len)
            else:  # stop
                decel_point = np.random.randint(self.obs_len // 2, self.obs_len)
                speed = np.random.uniform(5, 15)
                x = np.zeros(self.total_len)
                for i in range(self.total_len):
                    if i < decel_point:
                        x[i] = speed * t[i]
                    else:
                        remaining_speed = max(0, speed * (1 - (i - decel_point) / 10))
                        x[i] = x[i-1] + remaining_speed * 0.1
                y = np.random.normal(0, 0.03, self.total_len).cumsum()

            # Compute velocities and accelerations
            vx = np.gradient(x, 0.1)
            vy = np.gradient(y, 0.1)
            ax = np.gradient(vx, 0.1)
            ay = np.gradient(vy, 0.1)

            traj = np.stack([x, y, vx, vy, ax, ay], axis=-1).astype(np.float32)
            trajs.append(traj)

        return np.array(trajs)

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        traj = self.trajectories[idx]
        obs = torch.FloatTensor(traj[:self.obs_len])
        future = torch.FloatTensor(traj[self.obs_len:, :2])  # Only x, y
        return obs, future


class TrajectoryPredictor:
    """Training and inference pipeline for trajectory prediction."""

    def __init__(self, obs_len: int = 20, pred_len: int = 30):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = HybridTrajectoryPredictor(obs_len=obs_len, pred_len=pred_len).to(self.device)
        self.obs_len = obs_len
        self.pred_len = pred_len
        logger.info(f"Trajectory Predictor on {self.device}")
        logger.info(f"Parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def train(self, n_samples: int = 20000, epochs: int = 30, batch_size: int = 64):
        """Train the trajectory prediction model."""
        logger.info("=" * 60)
        logger.info("TRAINING TRAJECTORY PREDICTOR")
        logger.info("=" * 60)

        dataset = TrajectoryDataset(n_samples, self.obs_len, self.pred_len)
        train_size = int(0.85 * len(dataset))
        val_size = len(dataset) - train_size
        train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

        train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_dl = DataLoader(val_ds, batch_size=batch_size)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
        criterion = nn.MSELoss()

        best_val_loss = float('inf')
        for epoch in range(epochs):
            # Train
            self.model.train()
            train_loss = 0
            for obs, future in train_dl:
                obs, future = obs.to(self.device), future.to(self.device)
                pred = self.model(obs)
                loss = criterion(pred, future)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
                train_loss += loss.item()

            # Validate
            self.model.eval()
            val_loss = 0
            with torch.no_grad():
                for obs, future in val_dl:
                    obs, future = obs.to(self.device), future.to(self.device)
                    pred = self.model(obs)
                    val_loss += criterion(pred, future).item()

            train_loss /= len(train_dl)
            val_loss /= len(val_dl)
            scheduler.step()

            # Average Displacement Error (ADE)
            ade = np.sqrt(val_loss) * 2  # Approximate
            if val_loss < best_val_loss:
                best_val_loss = val_loss

            if (epoch + 1) % 5 == 0:
                logger.info(f"  Epoch {epoch+1}/{epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | ADE: {ade:.3f}m")

        logger.info(f"\n✅ Training complete | Best Val Loss: {best_val_loss:.4f}")
        return self.model

    @torch.no_grad()
    def predict(self, past_trajectory: np.ndarray) -> np.ndarray:
        """Predict future trajectory from observed past."""
        self.model.eval()
        obs = torch.FloatTensor(past_trajectory).unsqueeze(0).to(self.device)
        pred = self.model(obs).cpu().numpy()[0]
        return pred


if __name__ == '__main__':
    predictor = TrajectoryPredictor(obs_len=20, pred_len=30)
    predictor.train(n_samples=10000, epochs=15, batch_size=64)

    # Test prediction
    test_obs = np.random.randn(20, 6).astype(np.float32)
    future = predictor.predict(test_obs)
    print(f"\nPredicted {future.shape[0]} future positions:")
    print(f"  Start: ({future[0, 0]:.2f}, {future[0, 1]:.2f})")
    print(f"  End:   ({future[-1, 0]:.2f}, {future[-1, 1]:.2f})")
