#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端自动驾驶 Demo - 混合方法 (行为克隆 + PPO)
================================================

这是端到端自动驾驶的经典实现，采用工业界最常用的混合训练策略：
1. 阶段一：行为克隆 (Behavior Cloning) - 用专家数据预训练
2. 阶段二：PPO 微调 - 用强化学习优化策略

架构设计:
---------
输入: 模拟摄像头图像 (车道线视图)
     ↓
CNN 特征提取器 (ResNet-like)
     ↓
策略网络 (Actor) → 方向盘角度 (-1 ~ +1)
价值网络 (Critic) → 状态价值估计

为什么用混合方法?
----------------
1. 纯 BC: 容易过拟合，遇到分布外数据失效
2. 纯 RL: 样本效率低，训练不稳定
3. BC + RL: 结合两者优点，快速收敛且鲁棒

环境设计:
---------
简化的车道保持环境：
- 车辆需要保持在车道中心
- 偏离中心越远，惩罚越大
- 完全偏离车道，回合结束

作者: AI Assistant
日期: 2026-04-28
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


# ==========================================
# 配置参数
# ==========================================

class Config:
    """端到端自动驾驶配置"""
    
    # 图像参数
    IMG_HEIGHT = 96          # 图像高度
    IMG_WIDTH = 96           # 图像宽度
    IMG_CHANNELS = 3         # RGB 通道
    
    # 动作空间 (连续)
    STEER_MIN = -1.0         # 最大左转
    STEER_MAX = 1.0          # 最大右转
    
    # 训练阶段一：行为克隆
    BC_EPOCHS = 50           # BC 训练轮数
    BC_BATCH_SIZE = 64       # BC 批次大小
    BC_LEARNING_RATE = 1e-4  # BC 学习率
    BC_DATA_SIZE = 5000      # 模拟专家数据量
    
    # 训练阶段二：PPO
    PPO_EPISODES = 500       # PPO 训练回合数
    PPO_STEPS_PER_UPDATE = 2048  # 每次更新前收集的步数
    PPO_BATCH_SIZE = 64      # PPO 批次大小
    PPO_EPOCHS = 10          # 每次更新的 epoch 数
    PPO_LEARNING_RATE = 3e-4 # PPO 学习率
    PPO_GAMMA = 0.99         # 折扣因子
    PPO_LAMBDA = 0.95        # GAE 参数
    PPO_CLIP_EPS = 0.2       # PPO Clip 参数
    PPO_VALUE_COEF = 0.5     # 价值损失系数
    PPO_ENTROPY_COEF = 0.01  # 熵奖励系数
    
    # 网络参数
    HIDDEN_DIM = 256         # 全连接层维度
    
    # 设备
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 路径
    MODEL_DIR = "/workspace/data/models"
    RESULT_DIR = "/workspace/data/results"


# ==========================================
# 模拟车道保持环境
# ==========================================

class LaneKeepingEnv(gym.Env):
    """
    简化的车道保持环境
    
    模拟车辆在第一人称视角下的车道保持任务：
    - 状态: 96x96 RGB 图像（模拟摄像头视图）
    - 动作: 连续方向盘角度 [-1, 1]
    - 奖励: 基于偏离车道中心的距离
    
    图像生成:
    ---------
    通过渲染简单的车道线来模拟摄像头图像：
    - 中间灰色区域是路面
    - 两侧白色线是车道线
    - 车辆位置决定图像中车道线的偏移
    """
    
    def __init__(self):
        super().__init__()
        
        self.config = Config()
        
        # 动作空间: 连续方向盘角度
        self.action_space = gym.spaces.Box(
            low=self.config.STEER_MIN,
            high=self.config.STEER_MAX,
            shape=(1,),
            dtype=np.float32
        )
        
        # 观察空间: 图像
        self.observation_space = gym.spaces.Box(
            low=0, high=255,
            shape=(self.config.IMG_HEIGHT, self.config.IMG_WIDTH, self.config.IMG_CHANNELS),
            dtype=np.uint8
        )
        
        # 车辆状态
        self.lateral_offset = 0.0    # 横向偏移 (相对于车道中心, 单位: 米)
        self.heading_angle = 0.0     # 航向角 (相对于车道方向)
        self.speed = 5.0             # 速度 (m/s)
        
        # 车道参数
        self.lane_width = 3.5        # 车道宽度 (米)
        self.max_offset = 2.0        # 最大允许偏移
        
        # 时间步长
        self.dt = 0.1                # 100ms
        
        # 最大回合步数
        self.max_steps = 500
        self.current_step = 0
    
    def reset(self, seed=None):
        """重置环境"""
        super().reset(seed=seed)
        
        # 随机初始化位置
        self.lateral_offset = np.random.uniform(-0.5, 0.5)
        self.heading_angle = np.random.uniform(-0.1, 0.1)
        self.current_step = 0
        
        # 生成观察图像
        observation = self._render()
        
        return observation, {}
    
    def step(self, action):
        """
        执行动作
        
        参数:
        action: 方向盘角度 [-1, 1]
        """
        # 解析动作
        steer = np.clip(action, self.config.STEER_MIN, self.config.STEER_MAX)[0]
        
        # 简化的车辆动力学模型
        # 转向影响航向角变化
        self.heading_angle += steer * 0.1 * self.dt
        self.heading_angle = np.clip(self.heading_angle, -0.5, 0.5)
        
        # 航向角影响横向偏移
        self.lateral_offset += self.speed * np.sin(self.heading_angle) * self.dt
        
        # 生成新的观察
        observation = self._render()
        
        # 计算奖励
        # 偏离中心越远，惩罚越大
        distance_penalty = abs(self.lateral_offset) / self.max_offset
        heading_penalty = abs(self.heading_angle) / 0.5
        
        # 综合奖励
        reward = 1.0 - 0.8 * distance_penalty - 0.2 * heading_penalty
        
        # 检查是否出界
        terminated = abs(self.lateral_offset) > self.max_offset
        truncated = self.current_step >= self.max_steps
        
        self.current_step += 1
        
        # 调试信息
        info = {
            'lateral_offset': self.lateral_offset,
            'heading_angle': self.heading_angle,
            'steer': steer
        }
        
        return observation, reward, terminated, truncated, info
    
    def _render(self):
        """
        渲染摄像头图像
        
        生成一个简化的车道线视图：
        - 灰色背景表示路面
        - 白色线条表示车道线
        - 根据车辆位置偏移车道线
        """
        # 创建空白图像 (灰色路面)
        img = np.ones((self.config.IMG_HEIGHT, self.config.IMG_WIDTH, 3), dtype=np.uint8) * 100
        
        # 计算车道线在图像中的位置
        center_x = self.config.IMG_WIDTH // 2
        offset_pixels = int(self.lateral_offset * 20)  # 缩放因子
        
        # 左车道线
        left_x = center_x - 30 + offset_pixels
        # 右车道线
        right_x = center_x + 30 + offset_pixels
        
        # 绘制车道线 (透视效果)
        for y in range(self.config.IMG_HEIGHT):
            # 透视缩放
            scale = 0.3 + 0.7 * (y / self.config.IMG_HEIGHT)
            
            # 左线
            lx = int(left_x * scale + center_x * (1 - scale))
            if 0 <= lx < self.config.IMG_WIDTH:
                img[y, max(0, lx-2):min(self.config.IMG_WIDTH, lx+2)] = [255, 255, 255]
            
            # 右线
            rx = int(right_x * scale + center_x * (1 - scale))
            if 0 <= rx < self.config.IMG_WIDTH:
                img[y, max(0, rx-2):min(self.config.IMG_WIDTH, rx+2)] = [255, 255, 255]
        
        # 添加一些噪声模拟真实摄像头
        noise = np.random.normal(0, 5, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        return img
    
    def render(self):
        """渲染环境 (用于可视化)"""
        return self._render()


# ==========================================
# CNN 特征提取网络
# ==========================================

class CNNFeatureExtractor(nn.Module):
    """
    CNN 特征提取器
    
    输入: 96x96 RGB 图像
    输出: 特征向量 (256维)
    
    架构: Conv(32) -> Conv(64) -> Conv(128) -> Flatten -> FC(256)
    """
    
    def __init__(self, in_channels=3, feature_dim=256):
        super().__init__()
        
        # 卷积层
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)  # 48x48
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)           # 24x24
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)          # 12x12
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)         # 6x6
        
        # 批归一化
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        
        # 计算展平后的维度: 256 * 6 * 6 = 9216
        self.feature_dim = feature_dim
        self.fc = nn.Linear(256 * 6 * 6, feature_dim)
        
        # 激活函数
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        """
        前向传播
        
        参数:
        x: 输入图像 [B, 3, 96, 96] (值范围 0-255)
        
        返回:
        features: 特征向量 [B, 256]
        """
        # 归一化到 [0, 1]
        x = x.float() / 255.0
        
        # 卷积层
        x = self.relu(self.bn1(self.conv1(x)))  # [B, 32, 48, 48]
        x = self.relu(self.bn2(self.conv2(x)))  # [B, 64, 24, 24]
        x = self.relu(self.bn3(self.conv3(x)))  # [B, 128, 12, 12]
        x = self.relu(self.bn4(self.conv4(x)))  # [B, 256, 6, 6]
        
        # 展平
        x = x.reshape(x.size(0), -1)  # [B, 9216]
        
        # 全连接层
        x = self.relu(self.fc(x))  # [B, 256]
        x = self.dropout(x)
        
        return x


# ==========================================
# Actor (策略网络)
# ==========================================

class Actor(nn.Module):
    """
    Actor 网络 - 输出方向盘角度
    
    使用高斯分布建模连续动作：
    - 输出均值 (mu) 和对数标准差 (log_std)
    - 从中采样动作
    """
    
    def __init__(self, feature_dim, action_dim, hidden_dim=256):
        super().__init__()
        
        # 特征提取
        self.cnn = CNNFeatureExtractor(in_channels=3, feature_dim=feature_dim)
        
        # 策略头
        self.fc1 = nn.Linear(feature_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # 输出层
        self.mu = nn.Linear(hidden_dim, action_dim)      # 均值
        self.log_std = nn.Parameter(torch.zeros(action_dim))  # 对数标准差
        
        self.relu = nn.ReLU()
    
    def forward(self, state):
        """
        前向传播
        
        参数:
        state: 图像状态 [B, 3, H, W] 或 [B, H, W, 3]
        
        返回:
        mu: 动作均值
        std: 动作标准差
        """
        # 调整维度顺序 (如果输入是 HWC 格式)
        if state.dim() == 4 and state.shape[-1] == 3:
            state = state.permute(0, 3, 1, 2)
        
        # 特征提取
        features = self.cnn(state)
        
        # 策略网络
        x = self.relu(self.fc1(features))
        x = self.relu(self.fc2(x))
        
        # 输出均值
        mu = torch.tanh(self.mu(x))  # 限制在 [-1, 1]
        
        # 标准差
        std = torch.exp(self.log_std).expand_as(mu)
        
        return mu, std
    
    def select_action(self, state, deterministic=False):
        """
        选择动作
        
        参数:
        state: 状态
        deterministic: 是否确定性选择 (测试时用)
        
        返回:
        action: 动作
        log_prob: 对数概率
        """
        mu, std = self.forward(state)
        
        if deterministic:
            action = mu
            log_prob = None
        else:
            # 从高斯分布采样
            dist = Normal(mu, std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
        
        # 裁剪到合法范围
        action = torch.clamp(action, -1.0, 1.0)
        
        return action, log_prob


# ==========================================
# Critic (价值网络)
# ==========================================

class Critic(nn.Module):
    """
    Critic 网络 - 估计状态价值
    """
    
    def __init__(self, feature_dim, hidden_dim=256):
        super().__init__()
        
        # 共享 CNN 特征提取器
        self.cnn = CNNFeatureExtractor(in_channels=3, feature_dim=feature_dim)
        
        # 价值头
        self.fc1 = nn.Linear(feature_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        
        self.relu = nn.ReLU()
    
    def forward(self, state):
        """
        前向传播
        
        返回:
        value: 状态价值估计 [B, 1]
        """
        # 调整维度顺序
        if state.dim() == 4 and state.shape[-1] == 3:
            state = state.permute(0, 3, 1, 2)
        
        # 特征提取
        features = self.cnn(state)
        
        # 价值网络
        x = self.relu(self.fc1(features))
        x = self.relu(self.fc2(x))
        value = self.fc3(x)
        
        return value


# ==========================================
# 专家数据生成器 (用于行为克隆)
# ==========================================

class ExpertDataGenerator:
    """
    专家数据生成器
    
    模拟一个完美的驾驶员，根据当前状态计算最优动作
    用于生成行为克隆的训练数据
    """
    
    def __init__(self, env):
        self.env = env
    
    def get_expert_action(self, observation, info):
        """
        根据当前状态计算专家动作
        
        策略: PID 控制器
        - 根据横向偏移和航向角计算转向
        """
        lateral_offset = info['lateral_offset']
        heading_angle = info['heading_angle']
        
        # PID 控制
        # 转向 = -Kp * 偏移 - Kd * 航向角
        Kp = 0.8  # 位置增益
        Kd = 0.5  # 角度增益
        
        steer = -Kp * lateral_offset - Kd * heading_angle
        
        # 裁剪到合法范围
        steer = np.clip(steer, -1.0, 1.0)
        
        return np.array([steer], dtype=np.float32)
    
    def generate_dataset(self, num_samples=5000):
        """
        生成专家数据集
        
        返回:
        observations: 图像观察列表
        actions: 动作列表
        """
        print(f"生成专家数据: {num_samples} 条...")
        
        observations = []
        actions = []
        
        obs, _ = self.env.reset()
        
        for i in range(num_samples):
            # 获取专家动作
            # 注意: 这里需要访问环境的内部状态
            # 实际使用时，专家数据来自人类驾驶记录
            info = {
                'lateral_offset': self.env.lateral_offset,
                'heading_angle': self.env.heading_angle
            }
            action = self.get_expert_action(obs, info)
            
            observations.append(obs)
            actions.append(action)
            
            # 执行动作
            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            
            obs = next_obs
            
            # 定期重置环境
            if terminated or truncated or (i + 1) % 500 == 0:
                obs, _ = self.env.reset()
            
            # 显示进度
            if (i + 1) % 1000 == 0:
                print(f"  已生成: {i + 1}/{num_samples}")
        
        print(f"专家数据生成完成!")
        
        return np.array(observations), np.array(actions)


# ==========================================
# 行为克隆训练器
# ==========================================

class BehaviorCloningTrainer:
    """
    行为克隆训练器
    
    用专家数据监督训练 Actor 网络
    目标: 最小化预测动作与专家动作的 MSE
    """
    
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
        """
        训练行为克隆
        
        参数:
        observations: 图像观察 [N, H, W, C]
        actions: 专家动作 [N, action_dim]
        """
        print("\n" + "="*50)
        print("阶段一: 行为克隆训练")
        print("="*50)
        
        # 转换到张量
        obs_tensor = torch.from_numpy(observations).to(self.device)
        act_tensor = torch.from_numpy(actions).to(self.device)
        
        # 创建数据加载器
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
                # 前向传播
                mu, _ = self.actor(batch_obs)
                
                # 计算 MSE 损失
                loss = F.mse_loss(mu, batch_act)
                
                # 反向传播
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
# PPO 训练器
# ==========================================

class PPOTrainer:
    """
    PPO (Proximal Policy Optimization) 训练器
    
    用于微调行为克隆预训练的模型
    核心思想: 限制策略更新幅度，保证训练稳定性
    """
    
    def __init__(self, actor, critic, config):
        self.actor = actor
        self.critic = critic
        self.config = config
        self.device = config.DEVICE
        
        # 优化器
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(),
            lr=config.PPO_LEARNING_RATE
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(),
            lr=config.PPO_LEARNING_RATE
        )
        
        # 训练记录
        self.episode_rewards = []
    
    def compute_gae(self, rewards, values, dones, gamma=0.99, lambda_=0.95):
        """
        计算 GAE (Generalized Advantage Estimation)
        
        优势函数估计方法，平衡偏差和方差
        """
        advantages = []
        gae = 0
        
        # 从后向前计算
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            
            # TD 误差
            delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
            
            # GAE
            gae = delta + gamma * lambda_ * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        
        return torch.FloatTensor(advantages).to(self.device)
    
    def collect_trajectories(self, env):
        """
        收集轨迹数据
        
        运行多个 episode，收集 (s, a, r, s', done) 数据
        """
        observations = []
        actions = []
        log_probs = []
        rewards = []
        dones = []
        values = []
        
        obs, _ = env.reset()
        
        for step in range(self.config.PPO_STEPS_PER_UPDATE):
            # 转换为张量
            obs_tensor = torch.from_numpy(obs).unsqueeze(0).to(self.device)
            
            # 选择动作
            with torch.no_grad():
                action, log_prob = self.actor.select_action(obs_tensor)
                value = self.critic(obs_tensor)
            
            # 执行动作
            next_obs, reward, terminated, truncated, _ = env.step(
                action.cpu().numpy()[0]
            )
            done = terminated or truncated
            
            # 存储数据
            observations.append(obs)
            actions.append(action.cpu().numpy()[0])
            log_probs.append(log_prob.cpu().numpy()[0])
            rewards.append(reward)
            dones.append(float(done))
            values.append(value.cpu().numpy()[0, 0])
            
            obs = next_obs
            
            # 如果回合结束，重置环境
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
        """
        PPO 更新
        
        使用收集的轨迹数据，多次更新策略和价值网络
        """
        # 转换到张量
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
        
        # 归一化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 计算回报
        returns = advantages + torch.FloatTensor(values).to(self.device)
        
        # 多次 epoch 更新
        dataset_size = len(obs)
        indices = np.arange(dataset_size)
        
        for epoch in range(self.config.PPO_EPOCHS):
            # 随机打乱
            np.random.shuffle(indices)
            
            # 小批量更新
            for start in range(0, dataset_size, self.config.PPO_BATCH_SIZE):
                end = min(start + self.config.PPO_BATCH_SIZE, dataset_size)
                batch_idx = indices[start:end]
                
                batch_obs = obs[batch_idx]
                batch_actions = actions[batch_idx]
                batch_old_log_probs = old_log_probs[batch_idx]
                batch_advantages = advantages[batch_idx]
                batch_returns = returns[batch_idx]
                
                # 计算新的动作分布
                mu, std = self.actor(batch_obs)
                dist = Normal(mu, std)
                new_log_probs = dist.log_prob(batch_actions).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
                
                # 计算比率
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # PPO Clip 损失
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio,
                    1 - self.config.PPO_CLIP_EPS,
                    1 + self.config.PPO_CLIP_EPS
                ) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # 熵奖励 (鼓励探索)
                actor_loss -= self.config.PPO_ENTROPY_COEF * entropy
                
                # 更新 Actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()
                
                # 计算价值损失
                batch_values = self.critic(batch_obs).squeeze()
                critic_loss = F.mse_loss(batch_values, batch_returns)
                
                # 更新 Critic
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()
    
    def train(self, env):
        """
        PPO 训练主循环
        """
        print("\n" + "="*50)
        print("阶段二: PPO 微调训练")
        print("="*50)
        
        for episode in range(self.config.PPO_EPISODES):
            # 收集轨迹
            trajectories = self.collect_trajectories(env)
            
            # 计算本回合平均奖励
            episode_reward = trajectories['rewards'].sum() / (
                trajectories['dones'].sum() + 1
            )
            self.episode_rewards.append(episode_reward)
            
            # 更新策略
            self.update(trajectories)
            
            # 打印进度
            if (episode + 1) % 10 == 0:
                avg_reward = np.mean(self.episode_rewards[-10:])
                print(f"Episode {episode + 1}/{self.config.PPO_EPISODES}, "
                      f"Avg Reward: {avg_reward:.3f}")
        
        print("PPO 训练完成!")
        
        return self.episode_rewards


# ==========================================
# 端到端自动驾驶系统
# ==========================================

class EndToEndAutopilot:
    """
    端到端自动驾驶系统
    
    整合 BC 预训练和 PPO 微调的完整流程
    """
    
    def __init__(self, config):
        self.config = config
        self.device = config.DEVICE
        
        # 创建环境
        self.env = LaneKeepingEnv()
        
        # 创建网络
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
        print("端到端自动驾驶训练")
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
        
        # 保存 BC 模型
        self.save_model("bc_pretrained")
        
        # ========== 阶段二: PPO 微调 ==========
        print("\n[阶段二] PPO 微调训练...")
        ppo_trainer = PPOTrainer(self.actor, self.critic, self.config)
        ppo_rewards = ppo_trainer.train(self.env)
        
        # 保存最终模型
        self.save_model("final")
        
        # 绘制训练曲线
        self.plot_results(bc_losses, ppo_rewards)
        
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
    
    def plot_results(self, bc_losses, ppo_rewards):
        """绘制训练结果"""
        os.makedirs(self.config.RESULT_DIR, exist_ok=True)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # BC 损失曲线
        axes[0].plot(bc_losses)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('MSE Loss')
        axes[0].set_title('Behavior Cloning Training Loss')
        axes[0].grid(True, alpha=0.3)
        
        # PPO 奖励曲线
        axes[1].plot(ppo_rewards, alpha=0.6, label='Episode Reward')
        if len(ppo_rewards) >= 10:
            moving_avg = np.convolve(ppo_rewards, np.ones(10)/10, mode='valid')
            axes[1].plot(range(9, len(ppo_rewards)), moving_avg, 
                        color='red', linewidth=2, label='Moving Average (10)')
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Reward')
        axes[1].set_title('PPO Fine-tuning Rewards')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plot_path = os.path.join(self.config.RESULT_DIR, 'end_to_end_training.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"\n训练图表已保存: {plot_path}")
        
        plt.close()
    
    def evaluate(self, num_episodes=5, render=False):
        """
        评估训练好的模型
        
        参数:
        num_episodes: 评估回合数
        render: 是否保存渲染图像
        """
        print("\n" + "="*60)
        print("模型评估")
        print("="*60)
        
        self.actor.eval()
        
        episode_rewards = []
        
        for episode in range(num_episodes):
            obs, _ = self.env.reset()
            episode_reward = 0
            step = 0
            
            # 用于渲染的图像列表
            frames = []
            
            while step < self.env.max_steps:
                # 转换为张量
                obs_tensor = torch.from_numpy(obs).unsqueeze(0).to(self.device)
                
                # 确定性选择动作
                with torch.no_grad():
                    action, _ = self.actor.select_action(obs_tensor, deterministic=True)
                
                # 执行动作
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
            
            # 保存渲染的视频/图像
            if render and frames:
                self.save_render(frames, episode)
        
        avg_reward = np.mean(episode_rewards)
        print(f"\n平均奖励: {avg_reward:.2f}")
        
        return avg_reward
    
    def save_render(self, frames, episode):
        """保存渲染结果"""
        os.makedirs(self.config.RESULT_DIR, exist_ok=True)
        
        # 保存为视频 (使用 OpenCV)
        video_path = os.path.join(
            self.config.RESULT_DIR,
            f'episode_{episode}.avi'
        )
        
        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(video_path, fourcc, 10.0, (width, height))
        
        for frame in frames:
            # RGB to BGR for OpenCV
            out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        
        out.release()
        print(f"  视频已保存: {video_path}")


# ==========================================
# 主函数
# ==========================================

def main():
    """主函数"""
    config = Config()
    
    # 创建自动驾驶系统
    autopilot = EndToEndAutopilot(config)
    
    # 训练
    autopilot.train()
    
    # 评估
    autopilot.evaluate(num_episodes=5, render=True)
    
    print("\n完成!")


if __name__ == "__main__":
    main()
