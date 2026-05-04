#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DQN (Deep Q-Network) 算法实现
==============================

这是一个经典的 DQN 强化学习算法实现，使用 PyTorch 框架。

算法简介:
---------
DQN 是 DeepMind 提出的深度强化学习算法，首次成功将深度学习与强化学习结合。
它使用神经网络来近似 Q 函数，解决了传统 Q-learning 在高维状态空间中的问题。

核心创新:
---------
1. 经验回放（Experience Replay）：存储和随机采样历史经验，打破数据相关性
2. 目标网络（Target Network）：使用单独的网络计算目标值，提高稳定性

网络结构:
---------
输入层(状态维度) -> 隐藏层(128) -> ReLU -> 隐藏层(128) -> ReLU -> 输出层(动作维度)

输出是每个动作的 Q 值，选择最大 Q 值对应的动作

环境:
-----
使用 OpenAI Gym 的 CartPole-v1 环境作为示例

作者: AI Assistant
日期: 2026-04-28
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import matplotlib.pyplot as plt
import os
from datetime import datetime


# ==========================================
# 超参数配置
# ==========================================

class Config:
    """DQN 训练配置类"""
    # 环境参数
    ENV_NAME = 'CartPole-v1'
    MAX_EPISODES = 1000
    MAX_STEPS = 500
    
    # 网络参数
    HIDDEN_DIM = 128
    LEARNING_RATE = 0.001
    GAMMA = 0.99              # 折扣因子
    
    # 经验回放参数
    MEMORY_SIZE = 10000       # 回放缓冲区大小
    BATCH_SIZE = 64           # 训练批次大小
    
    # 探索参数
    EPSILON_START = 1.0       # 初始探索率
    EPSILON_END = 0.01        # 最终探索率
    EPSILON_DECAY = 0.995     # 探索率衰减系数
    
    # 目标网络更新参数
    TARGET_UPDATE = 10        # 每多少回合更新目标网络
    
    # 其他参数
    PRINT_INTERVAL = 10
    SAVE_INTERVAL = 100
    
    # 设备配置
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 路径配置
    MODEL_DIR = "/workspace/data/models"
    LOG_DIR = "/workspace/data/logs"
    RESULT_DIR = "/workspace/data/results"


# ==========================================
# Q-Network 定义
# ==========================================

class QNetwork(nn.Module):
    """
    Q 网络（价值网络）
    
    输入状态，输出每个动作的 Q 值
    选择 Q 值最大的动作作为最优动作
    
    网络结构:
    状态 -> FC(128) -> ReLU -> FC(128) -> ReLU -> FC(动作数)
    """
    
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(QNetwork, self).__init__()
        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
        self.relu = nn.ReLU()
    
    def forward(self, state):
        """前向传播，返回每个动作的 Q 值"""
        x = self.relu(self.fc1(state))
        x = self.relu(self.fc2(x))
        q_values = self.fc3(x)
        return q_values


# ==========================================
# 经验回放缓冲区
# ==========================================

class ReplayBuffer:
    """
    经验回放缓冲区
    
    存储智能体的经验 (s, a, r, s', done)
    训练时随机采样，打破数据的时间相关性
    """
    
    def __init__(self, capacity):
        """
        参数:
        capacity: 缓冲区最大容量
        """
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """添加经验到缓冲区"""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """随机采样一批经验"""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32)
        )
    
    def __len__(self):
        """返回当前缓冲区大小"""
        return len(self.buffer)


# ==========================================
# DQN Agent 定义
# ==========================================

class DQNAgent:
    """
    DQN 智能体
    
    包含策略网络和目标网络，使用经验回放进行训练
    """
    
    def __init__(self, state_dim, action_dim, config):
        self.config = config
        self.device = config.DEVICE
        self.action_dim = action_dim
        
        # 策略网络（用于选择动作和计算当前 Q 值）
        self.policy_net = QNetwork(state_dim, action_dim, config.HIDDEN_DIM).to(self.device)
        
        # 目标网络（用于计算目标 Q 值，提高稳定性）
        self.target_net = QNetwork(state_dim, action_dim, config.HIDDEN_DIM).to(self.device)
        
        # 初始化目标网络（与策略网络相同）
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # 目标网络不训练
        
        # 优化器
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=config.LEARNING_RATE)
        
        # 经验回放缓冲区
        self.memory = ReplayBuffer(config.MEMORY_SIZE)
        
        # 探索率
        self.epsilon = config.EPSILON_START
        
        # 训练记录
        self.episode_rewards = []
        self.episode_lengths = []
    
    def select_action(self, state, training=True):
        """
        使用 ε-贪心策略选择动作
        
        以 ε 概率随机探索，以 1-ε 概率选择最优动作
        """
        if training and random.random() < self.epsilon:
            # 随机探索
            return random.randrange(self.action_dim)
        else:
            # 选择 Q 值最大的动作
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.policy_net(state_tensor)
                return q_values.argmax().item()
    
    def store_transition(self, state, action, reward, next_state, done):
        """存储经验到回放缓冲区"""
        self.memory.push(state, action, reward, next_state, done)
    
    def update(self):
        """
        更新策略网络
        
        从回放缓冲区采样，计算 TD 误差，更新网络参数
        """
        # 如果缓冲区数据不足，跳过更新
        if len(self.memory) < self.config.BATCH_SIZE:
            return 0
        
        # 采样一批经验
        states, actions, rewards, next_states, dones = self.memory.sample(
            self.config.BATCH_SIZE
        )
        
        # 转换为 PyTorch 张量
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        
        # 计算当前 Q 值: Q(s, a)
        current_q = self.policy_net(states).gather(1, actions)
        
        # 计算目标 Q 值: r + γ * max(Q(s', a')) * (1 - done)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0].unsqueeze(1)
            target_q = rewards + self.config.GAMMA * next_q * (1 - dones)
        
        # 计算损失（MSE）
        loss = nn.MSELoss()(current_q, target_q)
        
        # 反向传播更新
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_network(self):
        """将策略网络的参数复制到目标网络"""
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def decay_epsilon(self):
        """衰减探索率"""
        self.epsilon = max(
            self.config.EPSILON_END,
            self.epsilon * self.config.EPSILON_DECAY
        )
    
    def train(self, env):
        """训练智能体"""
        print(f"开始训练 DQN 算法")
        print(f"设备: {self.device}")
        print(f"环境: {self.config.ENV_NAME}")
        print("=" * 50)
        
        start_time = datetime.now()
        
        for episode in range(self.config.MAX_EPISODES):
            # 重置环境
            state, _ = env.reset()
            episode_reward = 0
            
            for step in range(self.config.MAX_STEPS):
                # 选择动作
                action = self.select_action(state)
                
                # 执行动作
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                # 存储经验
                self.store_transition(state, action, reward, next_state, done)
                
                # 更新网络
                loss = self.update()
                
                episode_reward += reward
                state = next_state
                
                if done:
                    break
            
            # 衰减探索率
            self.decay_epsilon()
            
            # 定期更新目标网络
            if (episode + 1) % self.config.TARGET_UPDATE == 0:
                self.update_target_network()
            
            # 记录数据
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(step + 1)
            
            # 打印进度
            if (episode + 1) % self.config.PRINT_INTERVAL == 0:
                avg_reward = np.mean(self.episode_rewards[-self.config.PRINT_INTERVAL:])
                avg_length = np.mean(self.episode_lengths[-self.config.PRINT_INTERVAL:])
                print(f"回合 {episode + 1}/{self.config.MAX_EPISODES} | "
                      f"平均奖励: {avg_reward:.2f} | "
                      f"平均步数: {avg_length:.1f} | "
                      f"探索率: {self.epsilon:.3f}")
            
            # 保存模型
            if (episode + 1) % self.config.SAVE_INTERVAL == 0:
                self.save_model(episode + 1)
        
        # 训练结束
        end_time = datetime.now()
        print("=" * 50)
        print(f"训练完成！总耗时: {end_time - start_time}")
        print(f"最终平均奖励（最近10回合）: {np.mean(self.episode_rewards[-10:]):.2f}")
        
        self.save_model("final")
        
        return self.episode_rewards
    
    def save_model(self, episode):
        """保存模型"""
        os.makedirs(self.config.MODEL_DIR, exist_ok=True)
        model_path = os.path.join(self.config.MODEL_DIR, f"dqn_episode_{episode}.pth")
        torch.save(self.policy_net.state_dict(), model_path)
        print(f"模型已保存: {model_path}")
    
    def plot_results(self):
        """绘制训练结果"""
        os.makedirs(self.config.RESULT_DIR, exist_ok=True)
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # 奖励曲线
        axes[0].plot(self.episode_rewards, label='Episode Reward', alpha=0.6)
        window = 10
        if len(self.episode_rewards) >= window:
            moving_avg = np.convolve(self.episode_rewards, 
                                     np.ones(window)/window, mode='valid')
            axes[0].plot(range(window-1, len(self.episode_rewards)), 
                        moving_avg, label=f'Moving Average ({window})', 
                        color='red', linewidth=2)
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Reward')
        axes[0].set_title('DQN Training Rewards')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 回合长度
        axes[1].plot(self.episode_lengths, label='Episode Length', alpha=0.6, color='green')
        if len(self.episode_lengths) >= window:
            moving_avg_len = np.convolve(self.episode_lengths, 
                                         np.ones(window)/window, mode='valid')
            axes[1].plot(range(window-1, len(self.episode_lengths)), 
                        moving_avg_len, label=f'Moving Average ({window})', 
                        color='orange', linewidth=2)
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Steps')
        axes[1].set_title('Episode Lengths')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plot_path = os.path.join(self.config.RESULT_DIR, 'dqn_training.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"训练图表已保存: {plot_path}")
        
        plt.close()


# ==========================================
# 主函数
# ==========================================

def main():
    """主函数"""
    config = Config()
    
    # 创建环境
    env = gym.make(config.ENV_NAME)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"环境: {config.ENV_NAME}")
    print(f"状态维度: {state_dim}")
    print(f"动作维度: {action_dim}")
    print()
    
    # 创建智能体
    agent = DQNAgent(state_dim, action_dim, config)
    
    # 训练
    episode_rewards = agent.train(env)
    
    # 绘制结果
    agent.plot_results()
    
    env.close()
    
    print("\n训练完成！")
    print(f"模型保存位置: {config.MODEL_DIR}")
    print(f"结果图表位置: {config.RESULT_DIR}")


if __name__ == "__main__":
    main()
