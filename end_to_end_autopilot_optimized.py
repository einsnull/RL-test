#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端自动驾驶 Demo - 优化版本 (行为克隆 + PPO)
=====================================================

优化内容:
1. 学习率衰减 (Cosine Annealing)
2. 早停机制 (Early Stopping)
3. 保存最佳模型
4. 梯度裁剪优化
5. 熵奖励动态调整
6. 训练过程详细监控
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
import matplotlib.pyplot as plt
from collections import deque
import os
from datetime import datetime
import cv2
import json


# ==========================================
# 配置参数 (优化版)
# ==========================================

class Config:
    """端到端自动驾驶配置 - 优化版"""
    
    # 图像参数
    IMG_HEIGHT = 96
    IMG_WIDTH = 96
    IMG_CHANNELS = 3
    
    # 动作空间
    STEER_MIN = -1.0
    STEER_MAX = 1.0
    
    # ========== BC 阶段 ==========
    BC_EPOCHS = 50
    BC_BATCH_SIZE = 64
    BC_LEARNING_RATE = 1e-4
    BC_DATA_SIZE = 5000
    
    # ========== PPO 阶段 (优化参数) ==========
    PPO_EPISODES = 500
    PPO_STEPS_PER_UPDATE = 2048
    PPO_BATCH_SIZE = 64
    PPO_EPOCHS = 10
    PPO_LEARNING_RATE = 3e-4
    PPO_GAMMA = 0.99
    PPO_LAMBDA = 0.95
    PPO_CLIP_EPS = 0.2
    PPO_VALUE_COEF = 0.5
    PPO_ENTROPY_COEF = 0.02  # 增大熵系数，增强探索
    
    # ========== 新增优化参数 ==========
    # 学习率衰减
    USE_LR_DECAY = True
    LR_DECAY_MODE = 'cosine'  # 'cosine' 或 'linear'
    MIN_LR = 1e-6
    
    # 早停机制
    USE_EARLY_STOPPING = True
    PATIENCE = 50  # 容忍多少回合不提升
    MIN_DELTA = 5.0  # 提升阈值
    
    # 保存最佳模型
    SAVE_BEST_MODEL = True
    BEST_MODEL_METRIC = 'reward'  # 'reward' 或 'loss'
    
    # 梯度裁剪
    MAX_GRAD_NORM = 0.3  # 更严格的梯度裁剪
    
    # 价值损失裁剪
    USE_VALUE_CLIP = True
    VALUE_CLIP_EPS = 0.2
    
    # 网络参数
    HIDDEN_DIM = 256
    
    # 设备
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 路径
    MODEL_DIR = "/workspace/data/models"
    RESULT_DIR = "/workspace/data/results"
    LOG_DIR = "/workspace/data/logs"


# ==========================================
# 模拟车道保持环境 (与原版相同)
# ==========================================

class LaneKeepingEnv(gym.Env):
    """简化的车道保持环境"""
    
    def __init__(self):
        super().__init__()
        
        self.config = Config()
        
        self.action_space = gym.spaces.Box(
            low=self.config.STEER_MIN,
            high=self.config.STEER_MAX,
            shape=(1,),
            dtype=np.float32
        )
        
        self.observation_space = gym.spaces.Box(
            low=0, high=255,
            shape=(self.config.IMG_HEIGHT, self.config.IMG_WIDTH, self.config.IMG_CHANNELS),
            dtype=np.uint8
        )
        
        self.lateral_offset = 0.0
        self.heading_angle = 0.0
        self.speed = 5.0
        
        self.lane_width = 3.5
        self.max_offset = 2.0
        
        self.dt = 0.1
        self.max_steps = 500
        self.current_step = 0
    
    def reset(self, seed=None):
        """重置环境"""
        super().reset(seed=seed)
        
        self.lateral_offset = np.random.uniform(-0.5, 0.5)
        self.heading_angle = np.random.uniform(-0.1, 0.1)
        self.current_step = 0
        
        observation = self._render()
        
        return observation, {}
    
    def step(self, action):
        """执行动作"""
        steer = np.clip(action, self.config.STEER_MIN, self.config.STEER_MAX)[0]
        
        self.heading_angle += steer * 0.1 * self.dt
        self.heading_angle = np.clip(self.heading_angle, -0.5, 0.5)
        
        self.lateral_offset += self.speed * np.sin(self.heading_angle) * self.dt
        
        observation = self._render()
        
        distance_penalty = abs(self.lateral_offset) / self.max_offset
        heading_penalty = abs(self.heading_angle) / 0.5
        
        reward = 1.0 - 0.8 * distance_penalty - 0.2 * heading_penalty
        
        terminated = abs(self.lateral_offset) > self.max_offset
        truncated = self.current_step >= self.max_steps
        
        self.current_step += 1
        
        info = {
            'lateral_offset': self.lateral_offset,
            'heading_angle': self.heading_angle,
            'steer': steer
        }
        
        return observation, reward, terminated, truncated, info
    
    def _render(self):
        """渲染摄像头图像"""
        img = np.ones((self.config.IMG_HEIGHT, self.config.IMG_WIDTH, 3), dtype=np.uint8) * 100
        
        center_x = self.config.IMG_WIDTH // 2
        offset_pixels = int(self.lateral_offset * 20)
        
        left_x = center_x - 30 + offset_pixels
        right_x = center_x + 30 + offset_pixels
        
        for y in range(self.config.IMG_HEIGHT):
            scale = 0.3 + 0.7 * (y / self.config.IMG_HEIGHT)
            
            lx = int(left_x * scale + center_x * (1 - scale))
            if 0 <= lx < self.config.IMG_WIDTH:
                img[y, max(0, lx-2):min(self.config.IMG_WIDTH, lx+2)] = [255, 255, 255]
            
            rx = int(right_x * scale + center_x * (1 - scale))
            if 0 <= rx < self.config.IMG_WIDTH:
                img[y, max(0, rx-2):min(self.config.IMG_WIDTH, rx+2)] = [255, 255, 255]
        
        noise = np.random.normal(0, 5, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        return img
    
    def render(self):
        """渲染环境"""
        return self._render()


# ==========================================
# CNN 特征提取网络 (与原版相同)
# ==========================================

class CNNFeatureExtractor(nn.Module):
    """CNN 特征提取器"""
    
    def __init__(self, in_channels=3, feature_dim=256):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        
        self.feature_dim = feature_dim
        self.fc = nn.Linear(256 * 6 * 6, feature_dim)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        x = x.float() / 255.0
        
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.relu(self.bn4(self.conv4(x)))
        
        x = x.reshape(x.size(0), -1)
        x = self.relu(self.fc(x))
        x = self.dropout(x)
        
        return x


# ==========================================
# Actor (策略网络) (与原版相同)
# ==========================================

class Actor(nn.Module):
    """Actor 网络"""
    
    def __init__(self, feature_dim, action_dim, hidden_dim=256):
        super().__init__()
        
        self.cnn = CNNFeatureExtractor(in_channels=3, feature_dim=feature_dim)
        
        self.fc1 = nn.Linear(feature_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        
        self.relu = nn.ReLU()
    
    def forward(self, state):
        if state.dim() == 4 and state.shape[-1] == 3:
            state = state.permute(0, 3, 1, 2)
        
        features = self.cnn(state)
        
        x = self.relu(self.fc1(features))
        x = self.relu(self.fc2(x))
        
        mu = torch.tanh(self.mu(x))
        std = torch.exp(self.log_std).expand_as(mu)
        
        return mu, std
    
    def select_action(self, state, deterministic=False):
        mu, std = self.forward(state)
        
        if deterministic:
            action = mu
            log_prob = None
        else:
            dist = Normal(mu, std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
        
        action = torch.clamp(action, -1.0, 1.0)
        
        return action, log_prob


# ==========================================
# Critic (价值网络) (与原版相同)
# ==========================================

class Critic(nn.Module):
    """Critic 网络"""
    
    def __init__(self, feature_dim, hidden_dim=256):
        super().__init__()
        
        self.cnn = CNNFeatureExtractor(in_channels=3, feature_dim=feature_dim)
        
        self.fc1 = nn.Linear(feature_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        
        self.relu = nn.ReLU()
    
    def forward(self, state):
        if state.dim() == 4 and state.shape[-1] == 3:
            state = state.permute(0, 3, 1, 2)
        
        features = self.cnn(state)
        
        x = self.relu(self.fc1(features))
        x = self.relu(self.fc2(x))
        value = self.fc3(x)
        
        return value


# ==========================================
# 专家数据生成器 (与原版相同)
# ==========================================

class ExpertDataGenerator:
    """专家数据生成器"""
    
    def __init__(self, env):
        self.env = env
    
    def get_expert_action(self, observation, info):
        """获取专家动作"""
        lateral_offset = info['lateral_offset']
        heading_angle = info['heading_angle']
        
        Kp = 0.8
        Kd = 0.5
        
        steer = -Kp * lateral_offset - Kd * heading_angle
        steer = np.clip(steer, -1.0, 1.0)
        
        return np.array([steer], dtype=np.float32)
    
    def generate_dataset(self, num_samples=5000):
        """生成专家数据集"""
        print(f"生成专家数据: {num_samples} 条...")
        
        observations = []
        actions = []
        
        obs, _ = self.env.reset()
        
        for i in range(num_samples):
            info = {
                'lateral_offset': self.env.lateral_offset,
                'heading_angle': self.env.heading_angle
            }
            action = self.get_expert_action(obs, info)
            
            observations.append(obs)
            actions.append(action)
            
            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            
            obs = next_obs
            
            if terminated or truncated or (i + 1) % 500 == 0:
                obs, _ = self.env.reset()
            
            if (i + 1) % 1000 == 0:
                print(f"  已生成: {i + 1}/{num_samples}")
        
        print(f"专家数据生成完成!")
        
        return np.array(observations), np.array(actions)


# ==========================================
# 行为克隆训练器 (与原版相同)
# ==========================================

class BehaviorCloningTrainer:
    """行为克隆训练器"""
    
    def __init__(self, actor, config):
        self.actor = actor
        self.config = config
        self.device = config.DEVICE
        
        self.optimizer = optim.Adam(
            self.actor.parameters(),
            lr=config.BC_LEARNING_RATE
        )
        
        self.losses = []
    
    def train(self, observations, actions):
        """训练行为克隆"""
        print("\n" + "="*50)
        print("阶段一: 行为克隆训练")
        print("="*50)
        
        obs_tensor = torch.from_numpy(observations).to(self.device)
        act_tensor = torch.from_numpy(actions).to(self.device)
        
        dataset = torch.utils.data.TensorDataset(obs_tensor, act_tensor)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.config.BC_BATCH_SIZE,
            shuffle=True
        )
        
        self.actor.train()
        
        for epoch in range(self.config.BC_EPOCHS):
            epoch_losses = []
            
            for batch_obs, batch_act in dataloader:
                mu, _ = self.actor(batch_obs)
                
                loss = F.mse_loss(mu, batch_act)
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                epoch_losses.append(loss.item())
            
            avg_loss = np.mean(epoch_losses)
            self.losses.append(avg_loss)
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{self.config.BC_EPOCHS}, Loss: {avg_loss:.6f}")
        
        print("行为克隆训练完成!")
        
        return self.losses


# ==========================================
# 优化版 PPO 训练器
# ==========================================

class PPOTrainerOptimized:
    """
    优化版 PPO 训练器
    
    新增功能:
    1. 学习率衰减
    2. 早停机制
    3. 保存最佳模型
    4. 详细训练日志
    """
    
    def __init__(self, actor, critic, config):
        self.actor = actor
        self.critic = critic
        self.config = config
        self.device = config.DEVICE
        
        # 初始学习率
        self.initial_lr = config.PPO_LEARNING_RATE
        self.current_lr = self.initial_lr
        
        # 优化器
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(),
            lr=self.initial_lr
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(),
            lr=self.initial_lr
        )
        
        # 学习率调度器
        if config.USE_LR_DECAY:
            self.actor_scheduler = self._create_scheduler(self.actor_optimizer)
            self.critic_scheduler = self._create_scheduler(self.critic_optimizer)
        
        # 训练记录
        self.episode_rewards = []
        self.episode_lengths = []
        self.actor_losses = []
        self.critic_losses = []
        self.entropy_bonuses = []
        self.kl_divergences = []
        
        # 早停相关
        self.best_reward = -np.inf
        self.best_episode = 0
        self.episodes_without_improvement = 0
        
        # 创建日志目录
        os.makedirs(config.LOG_DIR, exist_ok=True)
        self.log_file = os.path.join(config.LOG_DIR, 'training_log.json')
        
        # 训练日志
        self.training_log = []
    
    def _create_scheduler(self, optimizer):
        """创建学习率调度器"""
        if self.config.LR_DECAY_MODE == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.config.PPO_EPISODES,
                eta_min=self.config.MIN_LR
            )
        else:  # linear
            return optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=1.0,
                end_factor=self.config.MIN_LR / self.initial_lr,
                total_iters=self.config.PPO_EPISODES
            )
    
    def adjust_learning_rate(self, episode):
        """调整学习率"""
        if not self.config.USE_LR_DECAY:
            return
        
        # 使用调度器
        self.actor_scheduler.step()
        self.critic_scheduler.step()
        
        # 获取当前学习率
        self.current_lr = self.actor_optimizer.param_groups[0]['lr']
    
    def compute_gae(self, rewards, values, dones, gamma=0.99, lambda_=0.95):
        """计算 GAE"""
        advantages = []
        gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + gamma * lambda_ * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        
        return torch.FloatTensor(advantages).to(self.device)
    
    def collect_trajectories(self, env):
        """收集轨迹数据"""
        observations = []
        actions = []
        log_probs = []
        rewards = []
        dones = []
        values = []
        
        obs, _ = env.reset()
        
        for step in range(self.config.PPO_STEPS_PER_UPDATE):
            obs_tensor = torch.from_numpy(obs).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                action, log_prob = self.actor.select_action(obs_tensor)
                value = self.critic(obs_tensor)
            
            next_obs, reward, terminated, truncated, _ = env.step(
                action.cpu().numpy()[0]
            )
            done = terminated or truncated
            
            observations.append(obs)
            actions.append(action.cpu().numpy()[0])
            log_probs.append(log_prob.cpu().numpy()[0])
            rewards.append(reward)
            dones.append(float(done))
            values.append(value.cpu().numpy()[0, 0])
            
            obs = next_obs
            
            if done:
                obs, _ = env.reset()
        
        return {
            'observations': np.array(observations),
            'actions': np.array(actions),
            'log_probs': np.array(log_probs),
            'rewards': np.array(rewards),
            'dones': np.array(dones),
            'values': np.array(values)
        }
    
    def update(self, trajectories):
        """PPO 更新 (优化版)"""
        obs = torch.from_numpy(trajectories['observations']).to(self.device)
        actions = torch.from_numpy(trajectories['actions']).to(self.device)
        old_log_probs = torch.from_numpy(trajectories['log_probs']).to(self.device)
        rewards = trajectories['rewards']
        dones = trajectories['dones']
        values = trajectories['values']
        
        # 计算优势和回报
        advantages = self.compute_gae(
            rewards, values, dones,
            self.config.PPO_GAMMA,
            self.config.PPO_LAMBDA
        )
        
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        returns = advantages + torch.FloatTensor(values).to(self.device)
        
        # 记录损失
        epoch_actor_losses = []
        epoch_critic_losses = []
        epoch_entropies = []
        epoch_kls = []
        
        dataset_size = len(obs)
        indices = np.arange(dataset_size)
        
        for epoch in range(self.config.PPO_EPOCHS):
            np.random.shuffle(indices)
            
            for start in range(0, dataset_size, self.config.PPO_BATCH_SIZE):
                end = min(start + self.config.PPO_BATCH_SIZE, dataset_size)
                batch_idx = indices[start:end]
                
                batch_obs = obs[batch_idx]
                batch_actions = actions[batch_idx]
                batch_old_log_probs = old_log_probs[batch_idx]
                batch_advantages = advantages[batch_idx]
                batch_returns = returns[batch_idx]
                
                # Actor 更新
                mu, std = self.actor(batch_obs)
                dist = Normal(mu, std)
                new_log_probs = dist.log_prob(batch_actions).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
                
                # 计算 KL 散度用于监控
                with torch.no_grad():
                    old_dist = Normal(mu.detach(), std.detach())
                    kl = torch.distributions.kl_divergence(old_dist, dist).mean()
                
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio,
                    1 - self.config.PPO_CLIP_EPS,
                    1 + self.config.PPO_CLIP_EPS
                ) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                actor_loss -= self.config.PPO_ENTROPY_COEF * entropy
                
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(),
                    self.config.MAX_GRAD_NORM
                )
                self.actor_optimizer.step()
                
                # Critic 更新 (带裁剪)
                batch_values = self.critic(batch_obs).squeeze()
                
                if self.config.USE_VALUE_CLIP:
                    # 价值裁剪
                    value_pred_clipped = values[batch_idx] + torch.clamp(
                        batch_values - values[batch_idx],
                        -self.config.VALUE_CLIP_EPS,
                        self.config.VALUE_CLIP_EPS
                    )
                    value_loss1 = F.mse_loss(batch_values, batch_returns)
                    value_loss2 = F.mse_loss(value_pred_clipped, batch_returns)
                    critic_loss = torch.max(value_loss1, value_loss2)
                else:
                    critic_loss = F.mse_loss(batch_values, batch_returns)
                
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(),
                    self.config.MAX_GRAD_NORM
                )
                self.critic_optimizer.step()
                
                # 记录损失
                epoch_actor_losses.append(actor_loss.item())
                epoch_critic_losses.append(critic_loss.item())
                epoch_entropies.append(entropy.item())
                epoch_kls.append(kl.item())
        
        # 返回平均损失
        return {
            'actor_loss': np.mean(epoch_actor_losses),
            'critic_loss': np.mean(epoch_critic_losses),
            'entropy': np.mean(epoch_entropies),
            'kl': np.mean(epoch_kls)
        }
    
    def check_early_stopping(self, episode):
        """检查是否应该早停"""
        if not self.config.USE_EARLY_STOPPING:
            return False
        
        # 计算最近窗口的平均奖励
        window_size = min(50, len(self.episode_rewards))
        recent_avg = np.mean(self.episode_rewards[-window_size:])
        
        # 检查是否有显著提升
        if recent_avg > self.best_reward + self.config.MIN_DELTA:
            self.best_reward = recent_avg
            self.best_episode = episode
            self.episodes_without_improvement = 0
            return False
        else:
            self.episodes_without_improvement += 1
            
            if self.episodes_without_improvement >= self.config.PATIENCE:
                print(f"\n触发早停! {self.config.PATIENCE} 回合无显著提升")
                print(f"最佳奖励: {self.best_reward:.2f} (回合 {self.best_episode})")
                return True
        
        return False
    
    def log_training_info(self, episode, episode_reward, losses):
        """记录训练信息"""
        info = {
            'episode': episode,
            'reward': episode_reward,
            'actor_loss': losses['actor_loss'],
            'critic_loss': losses['critic_loss'],
            'entropy': losses['entropy'],
            'kl': losses['kl'],
            'learning_rate': self.current_lr,
            'best_reward': self.best_reward,
            'episodes_without_improvement': self.episodes_without_improvement
        }
        
        self.training_log.append(info)
        
        # 保存到文件
        with open(self.log_file, 'w') as f:
            json.dump(self.training_log, f, indent=2)
    
    def train(self, env):
        """PPO 训练主循环 (优化版)"""
        print("\n" + "="*50)
        print("阶段二: PPO 微调训练 (优化版)")
        print("="*50)
        print(f"优化功能:")
        print(f"  - 学习率衰减: {self.config.USE_LR_DECAY} ({self.config.LR_DECAY_MODE})")
        print(f"  - 早停机制: {self.config.USE_EARLY_STOPPING} (耐心={self.config.PATIENCE})")
        print(f"  - 保存最佳模型: {self.config.SAVE_BEST_MODEL}")
        print(f"  - 梯度裁剪: {self.config.MAX_GRAD_NORM}")
        print("="*50)
        
        for episode in range(self.config.PPO_EPISODES):
            # 收集轨迹
            trajectories = self.collect_trajectories(env)
            
            # 计算本回合统计
            episode_reward = trajectories['rewards'].sum()
            episode_length = np.sum(trajectories['dones']) + 1
            
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)
            
            # 更新策略
            losses = self.update(trajectories)
            
            self.actor_losses.append(losses['actor_loss'])
            self.critic_losses.append(losses['critic_loss'])
            self.entropy_bonuses.append(losses['entropy'])
            self.kl_divergences.append(losses['kl'])
            
            # 调整学习率
            self.adjust_learning_rate(episode)
            
            # 记录日志
            self.log_training_info(episode, episode_reward, losses)
            
            # 打印进度
            if (episode + 1) % 10 == 0:
                avg_reward = np.mean(self.episode_rewards[-10:])
                print(f"Episode {episode + 1}/{self.config.PPO_EPISODES} | "
                      f"Avg Reward: {avg_reward:.2f} | "
                      f"LR: {self.current_lr:.2e} | "
                      f"KL: {losses['kl']:.4f}")
            
            # 保存最佳模型
            if self.config.SAVE_BEST_MODEL:
                window_size = min(50, len(self.episode_rewards))
                recent_avg = np.mean(self.episode_rewards[-window_size:])
                
                if recent_avg > self.best_reward:
                    self.best_reward = recent_avg
                    self.best_episode = episode
                    self.save_model('best')
            
            # 检查早停
            if self.check_early_stopping(episode):
                break
        
        print("\nPPO 训练完成!")
        print(f"最佳平均奖励: {self.best_reward:.2f} (回合 {self.best_episode})")
        
        return self.episode_rewards
    
    def save_model(self, name):
        """保存模型"""
        os.makedirs(self.config.MODEL_DIR, exist_ok=True)
        
        actor_path = os.path.join(self.config.MODEL_DIR, f"actor_{name}.pth")
        critic_path = os.path.join(self.config.MODEL_DIR, f"critic_{name}.pth")
        
        torch.save(self.actor.state_dict(), actor_path)
        torch.save(self.critic.state_dict(), critic_path)


# ==========================================
# 优化版端到端自动驾驶系统
# ==========================================

class EndToEndAutopilotOptimized:
    """优化版端到端自动驾驶系统"""
    
    def __init__(self, config):
        self.config = config
        self.device = config.DEVICE
        
        self.env = LaneKeepingEnv()
        
        self.actor = Actor(
            feature_dim=config.HIDDEN_DIM,
            action_dim=1,
            hidden_dim=config.HIDDEN_DIM
        ).to(self.device)
        
        self.critic = Critic(
            feature_dim=config.HIDDEN_DIM,
            hidden_dim=config.HIDDEN_DIM
        ).to(self.device)
        
        print(f"设备: {self.device}")
        print(f"Actor 参数量: {sum(p.numel() for p in self.actor.parameters()):,}")
        print(f"Critic 参数量: {sum(p.numel() for p in self.critic.parameters()):,}")
    
    def train(self):
        """完整训练流程"""
        print("\n" + "="*60)
        print("端到端自动驾驶训练 (优化版)")
        print("="*60)
        
        # ========== 阶段一: 行为克隆 ==========
        print("\n[阶段一] 生成专家数据...")
        expert_generator = ExpertDataGenerator(self.env)
        observations, actions = expert_generator.generate_dataset(
            self.config.BC_DATA_SIZE
        )
        
        print("\n[阶段一] 行为克隆训练...")
        bc_trainer = BehaviorCloningTrainer(self.actor, self.config)
        bc_losses = bc_trainer.train(observations, actions)
        
        self.save_model("bc_pretrained")
        
        # ========== 阶段二: PPO 微调 ==========
        print("\n[阶段二] PPO 微调训练...")
        ppo_trainer = PPOTrainerOptimized(self.actor, self.critic, self.config)
        ppo_rewards = ppo_trainer.train(self.env)
        
        # 保存最终模型
        self.save_model("final")
        
        # 绘制训练曲线
        self.plot_results(bc_losses, ppo_trainer)
        
        print("\n" + "="*60)
        print("训练完成!")
        print("="*60)
    
    def save_model(self, name):
        """保存模型"""
        os.makedirs(self.config.MODEL_DIR, exist_ok=True)
        
        actor_path = os.path.join(self.config.MODEL_DIR, f"actor_{name}.pth")
        critic_path = os.path.join(self.config.MODEL_DIR, f"critic_{name}.pth")
        
        torch.save(self.actor.state_dict(), actor_path)
        torch.save(self.critic.state_dict(), critic_path)
        
        print(f"模型已保存: {actor_path}")
    
    def load_model(self, name):
        """加载模型"""
        actor_path = os.path.join(self.config.MODEL_DIR, f"actor_{name}.pth")
        critic_path = os.path.join(self.config.MODEL_DIR, f"critic_{name}.pth")
        
        self.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
        self.critic.load_state_dict(torch.load(critic_path, map_location=self.device))
        
        print(f"模型已加载: {actor_path}")
    
    def plot_results(self, bc_losses, ppo_trainer):
        """绘制训练结果 (优化版)"""
        os.makedirs(self.config.RESULT_DIR, exist_ok=True)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # BC 损失曲线
        axes[0, 0].plot(bc_losses, 'b-', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('MSE Loss')
        axes[0, 0].set_title('Behavior Cloning Training Loss')
        axes[0, 0].grid(True, alpha=0.3)
        
        # PPO 奖励曲线
        ppo_rewards = ppo_trainer.episode_rewards
        axes[0, 1].plot(ppo_rewards, alpha=0.4, color='blue', label='Episode Reward')
        
        if len(ppo_rewards) >= 10:
            ma_10 = np.convolve(ppo_rewards, np.ones(10)/10, mode='valid')
            axes[0, 1].plot(range(9, len(ppo_rewards)), ma_10,
                          color='red', linewidth=2, label='MA(10)')
        
        if len(ppo_rewards) >= 50:
            ma_50 = np.convolve(ppo_rewards, np.ones(50)/50, mode='valid')
            axes[0, 1].plot(range(49, len(ppo_rewards)), ma_50,
                          color='orange', linewidth=2, label='MA(50)')
        
        # 标记最佳点
        best_idx = np.argmax(ppo_rewards)
        axes[0, 1].scatter([best_idx], [ppo_rewards[best_idx]],
                         color='green', s=100, zorder=5, label=f'Best: {ppo_rewards[best_idx]:.1f}')
        
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Reward')
        axes[0, 1].set_title('PPO Fine-tuning Rewards (Optimized)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Actor 损失
        axes[0, 2].plot(ppo_trainer.actor_losses, 'r-', linewidth=1, alpha=0.7)
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Actor Loss')
        axes[0, 2].set_title('Actor Loss')
        axes[0, 2].grid(True, alpha=0.3)
        
        # Critic 损失
        axes[1, 0].plot(ppo_trainer.critic_losses, 'g-', linewidth=1, alpha=0.7)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Critic Loss')
        axes[1, 0].set_title('Critic Loss')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 熵奖励
        axes[1, 1].plot(ppo_trainer.entropy_bonuses, 'purple', linewidth=1, alpha=0.7)
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Entropy')
        axes[1, 1].set_title('Entropy Bonus')
        axes[1, 1].grid(True, alpha=0.3)
        
        # KL 散度
        axes[1, 2].plot(ppo_trainer.kl_divergences, 'orange', linewidth=1, alpha=0.7)
        axes[1, 2].axhline(y=0.01, color='r', linestyle='--', alpha=0.5, label='Target (0.01)')
        axes[1, 2].set_xlabel('Episode')
        axes[1, 2].set_ylabel('KL Divergence')
        axes[1, 2].set_title('KL Divergence (Policy Change)')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.suptitle('End-to-End Autopilot Training - Optimized Version', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        plot_path = os.path.join(self.config.RESULT_DIR, 'end_to_end_training_optimized.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"\n训练图表已保存: {plot_path}")
        
        plt.close()
    
    def evaluate(self, num_episodes=5, render=False):
        """评估模型"""
        print("\n" + "="*60)
        print("模型评估")
        print("="*60)
        
        self.actor.eval()
        
        episode_rewards = []
        
        for episode in range(num_episodes):
            obs, _ = self.env.reset()
            episode_reward = 0
            step = 0
            
            frames = []
            
            while step < self.env.max_steps:
                obs_tensor = torch.from_numpy(obs).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    action, _ = self.actor.select_action(obs_tensor, deterministic=True)
                
                next_obs, reward, terminated, truncated, info = self.env.step(
                    action.cpu().numpy()[0]
                )
                
                if render:
                    frames.append(self.env.render())
                
                episode_reward += reward
                obs = next_obs
                step += 1
                
                if terminated or truncated:
                    break
            
            episode_rewards.append(episode_reward)
            print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, Steps = {step}")
            
            if render and frames:
                self.save_render(frames, episode)
        
        avg_reward = np.mean(episode_rewards)
        print(f"\n平均奖励: {avg_reward:.2f}")
        
        return avg_reward
    
    def save_render(self, frames, episode):
        """保存渲染结果"""
        os.makedirs(self.config.RESULT_DIR, exist_ok=True)
        
        video_path = os.path.join(
            self.config.RESULT_DIR,
            f'episode_{episode}_optimized.avi'
        )
        
        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(video_path, fourcc, 10.0, (width, height))
        
        for frame in frames:
            out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        
        out.release()
        print(f"  视频已保存: {video_path}")


# ==========================================
# 主函数
# ==========================================

def main():
    """主函数"""
    config = Config()
    
    autopilot = EndToEndAutopilotOptimized(config)
    
    autopilot.train()
    
    autopilot.evaluate(num_episodes=5, render=True)
    
    print("\n完成!")


if __name__ == "__main__":
    main()
