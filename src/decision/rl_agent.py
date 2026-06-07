"""
PPO Reinforcement Learning Driving Agent
Proximal Policy Optimization for autonomous driving decisions.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from typing import List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────
# Driving Environment (Simplified Simulation)
# ──────────────────────────────────────────
class DrivingEnvironment:
    """Simplified autonomous driving environment for RL training."""

    ACTIONS = ['go_straight', 'turn_left', 'turn_right', 'slow_down',
               'lane_change_left', 'lane_change_right', 'stop', 'emergency_brake']

    def __init__(self):
        self.state_dim = 20  # Observation space dimension
        self.action_dim = len(self.ACTIONS)
        self.reset()

    def reset(self) -> np.ndarray:
        """Reset environment to initial state."""
        self.ego_x, self.ego_y = 0.0, 0.0
        self.ego_speed = np.random.uniform(5, 20)
        self.ego_heading = 0.0
        self.step_count = 0
        self.done = False

        # Random scene configuration
        self.n_vehicles = np.random.randint(2, 15)
        self.vehicle_distances = np.random.uniform(5, 100, self.n_vehicles)
        self.has_pedestrian_near = np.random.random() < 0.15
        self.traffic_light = np.random.choice(['green', 'yellow', 'red'], p=[0.5, 0.1, 0.4])
        self.road_type = np.random.choice(['highway', 'urban', 'intersection'])
        self.weather_visibility = np.random.uniform(0.3, 1.0)

        return self._get_state()

    def _get_state(self) -> np.ndarray:
        """Encode current state as observation vector."""
        closest_vehicle = min(self.vehicle_distances) if len(self.vehicle_distances) > 0 else 100
        state = np.array([
            self.ego_speed / 30.0,
            self.ego_heading / np.pi,
            self.n_vehicles / 20.0,
            closest_vehicle / 100.0,
            float(self.has_pedestrian_near),
            1.0 if self.traffic_light == 'green' else (0.5 if self.traffic_light == 'yellow' else 0.0),
            1.0 if self.road_type == 'highway' else (0.5 if self.road_type == 'urban' else 0.0),
            self.weather_visibility,
            np.mean(self.vehicle_distances[:3]) / 100.0 if len(self.vehicle_distances) >= 3 else 1.0,
            np.std(self.vehicle_distances) / 50.0 if len(self.vehicle_distances) > 1 else 0.0,
            float(closest_vehicle < 10),
            float(closest_vehicle < 5),
            float(self.ego_speed > 25),
            float(self.ego_speed < 5),
            self.ego_x / 1000.0,
            self.ego_y / 100.0,
            float(self.road_type == 'intersection'),
            self.step_count / 500.0,
            np.random.normal(0, 0.1),  # Sensor noise
            np.random.normal(0, 0.1),
        ], dtype=np.float32)
        return state

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """Execute action and return next state, reward, done, info."""
        action_name = self.ACTIONS[action]
        reward = 0.0
        self.step_count += 1

        closest = min(self.vehicle_distances) if len(self.vehicle_distances) > 0 else 100

        # === Reward Shaping ===
        # Collision penalty
        if closest < 2:
            reward -= 50
            self.done = True

        # Correct traffic light behavior
        if self.traffic_light == 'red' and action_name == 'stop':
            reward += 10
        elif self.traffic_light == 'red' and action_name in ['go_straight', 'turn_left', 'turn_right']:
            reward -= 20

        # Pedestrian safety
        if self.has_pedestrian_near:
            if action_name in ['emergency_brake', 'stop', 'slow_down']:
                reward += 15
            elif action_name == 'go_straight':
                reward -= 25

        # Smooth driving reward
        if action_name == 'go_straight' and closest > 20 and self.traffic_light == 'green':
            reward += 3
        if action_name == 'slow_down' and closest < 15:
            reward += 5

        # Intersection behavior
        if self.road_type == 'intersection' and action_name in ['turn_left', 'turn_right']:
            reward += 2

        # Penalize unnecessary braking
        if action_name == 'emergency_brake' and closest > 20 and not self.has_pedestrian_near:
            reward -= 5

        # Progress reward
        if action_name != 'stop':
            self.ego_x += self.ego_speed * 0.1
            reward += 0.5

        # Update environment
        self.vehicle_distances += np.random.normal(0, 2, len(self.vehicle_distances))
        self.vehicle_distances = np.clip(self.vehicle_distances, 1, 150)

        if self.step_count >= 500:
            self.done = True

        return self._get_state(), reward, self.done, {'action': action_name}


# ──────────────────────────────────────────
# Actor-Critic Network
# ──────────────────────────────────────────
class ActorCritic(nn.Module):
    """Shared backbone with separate actor and critic heads."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )

        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, state):
        shared = self.shared(state)
        action_probs = self.actor(shared)
        value = self.critic(shared)
        return action_probs, value

    def act(self, state):
        action_probs, value = self.forward(state)
        dist = Categorical(action_probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action), value


# ──────────────────────────────────────────
# PPO Agent
# ──────────────────────────────────────────
class PPOAgent:
    """Proximal Policy Optimization agent for driving decisions."""

    def __init__(self, state_dim: int = 20, action_dim: int = 8,
                 lr: float = 3e-4, gamma: float = 0.99, eps_clip: float = 0.2):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.gamma = gamma
        self.eps_clip = eps_clip

        # Rollout buffer
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def select_action(self, state: np.ndarray) -> int:
        """Select action using current policy."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        action, log_prob, value = self.model.act(state_tensor)

        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)

        return action

    def store_reward(self, reward: float, done: bool):
        """Store reward and done flag."""
        self.rewards.append(reward)
        self.dones.append(done)

    def _compute_gae(self, next_value: float, lam: float = 0.95) -> torch.Tensor:
        """Compute Generalized Advantage Estimation."""
        advantages = []
        gae = 0
        values = [v.item() for v in self.values] + [next_value]

        for t in reversed(range(len(self.rewards))):
            delta = self.rewards[t] + self.gamma * values[t + 1] * (1 - self.dones[t]) - values[t]
            gae = delta + self.gamma * lam * (1 - self.dones[t]) * gae
            advantages.insert(0, gae)

        return torch.FloatTensor(advantages).to(self.device)

    def update(self, ppo_epochs: int = 4, batch_size: int = 64):
        """Update policy using PPO."""
        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions = torch.LongTensor(self.actions).to(self.device)
        old_log_probs = torch.stack(self.log_probs).detach().squeeze()

        advantages = self._compute_gae(0)
        returns = advantages + torch.stack(self.values).detach().squeeze()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(ppo_epochs):
            for start in range(0, len(states), batch_size):
                end = start + batch_size
                batch_states = states[start:end]
                batch_actions = actions[start:end]
                batch_old_log_probs = old_log_probs[start:end]
                batch_advantages = advantages[start:end]
                batch_returns = returns[start:end]

                action_probs, values = self.model(batch_states)
                dist = Categorical(action_probs)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                # PPO clipped objective
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()

                critic_loss = nn.MSELoss()(values.squeeze(), batch_returns)
                loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()

        # Clear buffer
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()

    def train(self, env: DrivingEnvironment, n_episodes: int = 1000,
              update_every: int = 2048):
        """Train the PPO agent."""
        logger.info("=" * 60)
        logger.info("TRAINING PPO DRIVING AGENT")
        logger.info("=" * 60)

        total_steps = 0
        episode_rewards = []

        for episode in range(n_episodes):
            state = env.reset()
            ep_reward = 0
            ep_steps = 0

            while not env.done:
                action = self.select_action(state)
                next_state, reward, done, info = env.step(action)
                self.store_reward(reward, done)

                state = next_state
                ep_reward += reward
                ep_steps += 1
                total_steps += 1

                if total_steps % update_every == 0:
                    self.update()

            episode_rewards.append(ep_reward)

            if (episode + 1) % 50 == 0:
                avg_reward = np.mean(episode_rewards[-50:])
                logger.info(f"  Episode {episode+1}/{n_episodes} | "
                           f"Avg Reward: {avg_reward:.1f} | "
                           f"Steps: {ep_steps} | "
                           f"Total Steps: {total_steps:,}")

        # Final update
        if self.states:
            self.update()

        final_avg = np.mean(episode_rewards[-100:])
        logger.info(f"\n✅ Training complete | Final Avg Reward: {final_avg:.1f}")
        return episode_rewards

    def save(self, path: str = 'data/models/ppo_driver.pt'):
        """Save model."""
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info(f"✅ Model saved to {path}")


if __name__ == '__main__':
    env = DrivingEnvironment()
    agent = PPOAgent(state_dim=20, action_dim=8)
    rewards = agent.train(env, n_episodes=500, update_every=1024)
    agent.save()

    # Test the trained agent
    state = env.reset()
    total_reward = 0
    while not env.done:
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0)
            probs, _ = agent.model(state_t)
            action = probs.argmax(dim=-1).item()
        state, reward, done, info = env.step(action)
        total_reward += reward
        print(f"  Action: {info['action']:20s} | Reward: {reward:+.1f}")

    print(f"\nTest Episode Total Reward: {total_reward:.1f}")
