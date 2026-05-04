#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Actor-Critic 算法实现
====================

这是一个经典的 Actor-Critic 强化学习算法实现，使用 PyTorch 框架。

算法简介:
---------
Actor-Critic 是一种结合了策略梯度方法和价值函数方法的强化学习算法。
它同时训练两个网络：
- Actor（演员）: 决定在给定状态下采取什么动作（策略网络）
- Critic（评论家）: 评估 Actor 采取的动作好坏（价值网络）

核心思想:
---------
Critic 通过学习状态价值函数 V(s) 来评估当前策略的好坏，
Actor 使用 Critic 提供的优势函数（Advantage）来更新策略，
而不是直接使用原始的奖励信号。

优势:
-----
1. 结合了值函数方法的高采样效率和策略梯度方法的连续动作空间支持
2. Critic 提供的基线（Baseline）可以减少策略梯度的方差
3. 可以处理连续和离散动作空间

环境:
-----
使用 OpenAI Gym 的 CartPole-v1 环境作为示例：
- 状态空间: 4维连续值（小车位置、速度、杆角度、角速度）
- 动作空间: 2维离散值（左移或右移）
- 目标: 保持杆子直立，小车不越界

作者: AI Assistant
日期: 2026-04-28
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import matplotlib.pyplot as plt
from collections import deque
import os
from datetime import datetime


# ==========================================
# 超参数配置
# ==========================================

class Config:
    """
    训练超参数配置类
    
    集中管理所有训练相关的超参数，方便调参和复现实验
    """
    # 环境参数
    ENV_NAME = 'CartPole-v1'      # Gym 环境名称
    MAX_EPISODES = 1000           # 最大训练回合数
    MAX_STEPS = 500               # 每回合最大步数
    
    # 网络参数
    HIDDEN_DIM = 128              # 隐藏层维度
    LEARNING_RATE = 0.001         # 学习率
    GAMMA = 0.99                  # 折扣因子（未来奖励的衰减系数）
    
    # 训练参数
    PRINT_INTERVAL = 10           # 打印间隔（每多少回合打印一次）
    SAVE_INTERVAL = 100           # 保存模型间隔
    
    # 设备配置
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 路径配置
    MODEL_DIR = "/workspace/data/models"
    LOG_DIR = "/workspace/data/logs"
    RESULT_DIR = "/workspace/data/results"


# ==========================================
# Actor 网络定义
# ==========================================

class Actor(nn.Module):
    """
    Actor（策略）网络
    
    功能:
    -----
    输入状态，输出动作的概率分布
    使用 softmax 确保输出是有效的概率分布
    
    网络结构:
    ---------
    输入层(状态维度) -> 隐藏层(128) -> ReLU -> 输出层(动作维度) -> Softmax
    
    参数:
    -----
    state_dim: 状态空间维度
    action_dim: 动作空间维度
    hidden_dim: 隐藏层维度（默认128）
    """
    
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(Actor, self).__init__()
        
        # 第一层全连接：状态 -> 隐藏层
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        
        # 第二层全连接：隐藏层 -> 动作概率
        self.fc2 = nn.Linear(hidden_dim, action_dim)
        
        # 激活函数
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, state):
        """
        前向传播
        
        参数:
        -----
        state: 当前状态 (batch_size, state_dim)
        
        返回:
        -----
        action_probs: 动作概率分布 (batch_size, action_dim)
        """
        # 第一层：状态 -> 隐藏层 + ReLU激活
        x = self.relu(self.fc1(state))
        
        # 第二层：隐藏层 -> 动作分数
        action_scores = self.fc2(x)
        
        # Softmax：将分数转换为概率分布
        action_probs = self.softmax(action_scores)
        
        return action_probs
    
    def select_action(self, state):
        """
        根据当前状态选择动作（采样）
        
        参数:
        -----
        state: 当前状态
        
        返回:
        -----
        action: 选择的动作索引
        log_prob: 动作的对数概率（用于梯度计算）
        """
        # 获取动作概率分布
        probs = self.forward(state)
        
        # 创建分类分布
        dist = Categorical(probs)
        
        # 从分布中采样动作
        action = dist.sample()
        
        # 计算动作的对数概率
        log_prob = dist.log_prob(action)
        
        return action.item(), log_prob


# ==========================================
# Critic 网络定义
# ==========================================

class Critic(nn.Module):
    """
    Critic（价值）网络
    
    功能:
    -----
    输入状态，输出状态价值估计 V(s)
    用于评估当前策略的好坏，为 Actor 提供优势函数
    
    网络结构:
    ---------
    输入层(状态维度) -> 隐藏层(128) -> ReLU -> 输出层(1)
    
    输出是标量值，表示当前状态的期望累积奖励
    
    参数:
    -----
    state_dim: 状态空间维度
    hidden_dim: 隐藏层维度（默认128）
    """
    
    def __init__(self, state_dim, hidden_dim=128):
        super(Critic, self).__init__()
        
        # 第一层全连接：状态 -> 隐藏层
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        
        # 第二层全连接：隐藏层 -> 状态价值（标量）
        self.fc2 = nn.Linear(hidden_dim, 1)
        
        # 激活函数
        self.relu = nn.ReLU()
    
    def forward(self, state):
        """
        前向传播
        
        参数:
        -----
        state: 当前状态 (batch_size, state_dim)
        
        返回:
        -----
        value: 状态价值估计 (batch_size, 1)
        """
        # 第一层：状态 -> 隐藏层 + ReLU激活
        x = self.relu(self.fc1(state))
        
        # 第二层：隐藏层 -> 状态价值
        value = self.fc2(x)
        
        return value


# ==========================================
# Actor-Critic Agent 定义
# ==========================================

class ActorCriticAgent:
    """
    Actor-Critic 智能体
    
    整合 Actor 和 Critic 网络，实现完整的训练逻辑
    
    核心功能:
    ---------
    1. 动作选择：使用 Actor 网络采样动作
    2. 价值估计：使用 Critic 网络估计状态价值
    3. 策略更新：结合优势函数更新 Actor 策略
    4. 价值更新：使用 TD 误差更新 Critic 价值函数
    """
    
    def __init__(self, state_dim, action_dim, config):
        """
        初始化智能体
        
        参数:
        -----
        state_dim: 状态空间维度
        action_dim: 动作空间维度
        config: 配置对象
        """
        self.config = config
        self.device = config.DEVICE
        
        # 创建 Actor 网络并移动到指定设备（GPU/CPU）
        self.actor = Actor(state_dim, action_dim, config.HIDDEN_DIM).to(self.device)
        
        # 创建 Critic 网络并移动到指定设备
        self.critic = Critic(state_dim, config.HIDDEN_DIM).to(self.device)
        
        # 创建优化器
        # 使用 Adam 优化器，分别优化 Actor 和 Critic 的参数
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config.LEARNING_RATE)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=config.LEARNING_RATE)
        
        # 折扣因子
        self.gamma = config.GAMMA
        
        # 训练历史记录
        self.episode_rewards = []  # 每回合的总奖励
        self.episode_lengths = []  # 每回合的步数
    
    def select_action(self, state):
        """
        根据当前状态选择动作
        
        参数:
        -----
        state: numpy 数组表示的状态
        
        返回:
        -----
        action: 选择的动作
        log_prob: 动作的对数概率
        value: 当前状态的价值估计
        """
        # 将 numpy 状态转换为 PyTorch 张量
        # unsqueeze(0) 添加 batch 维度
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        # Actor：选择动作
        action, log_prob = self.actor.select_action(state_tensor)
        
        # Critic：估计状态价值
        value = self.critic(state_tensor)
        
        return action, log_prob, value
    
    def compute_returns(self, rewards, dones, next_value):
        """
        计算折扣回报（Returns）
        
        使用蒙特卡洛方法计算从每个时间步开始的累积折扣奖励
        
        公式:
        -----
        G_t = r_t + γ * r_{t+1} + γ^2 * r_{t+2} + ...
        
        参数:
        -----
        rewards: 单回合的奖励列表
        dones: 单回合的结束标志列表
        next_value: 最终状态的估计价值
        
        返回:
        -----
        returns: 折扣回报列表
        """
        returns = []
        R = next_value
        
        # 从后向前计算回报（反向传播）
        for reward, done in zip(reversed(rewards), reversed(dones)):
            # 如果回合结束，R 重置为0
            # 否则 R = reward + γ * R
            R = reward + self.gamma * R * (1 - done)
            returns.insert(0, R)
        
        return returns
    
    def update(self, log_probs, values, rewards, dones, next_state):
        """
        更新 Actor 和 Critic 网络
        
        这是 Actor-Critic 的核心更新逻辑：
        1. 计算折扣回报
        2. 计算优势函数
        3. 计算 Actor 损失（策略梯度）
        4. 计算 Critic 损失（价值函数 MSE）
        5. 反向传播更新网络参数
        
        参数:
        -----
        log_probs: 动作对数概率列表
        values: 状态价值估计列表
        rewards: 奖励列表
        dones: 结束标志列表
        next_state: 下一状态（用于估计最终价值）
        """
        # 估计下一状态的价值（用于计算回报）
        next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        next_value = self.critic(next_state_tensor).detach().cpu().numpy()[0, 0]
        
        # 计算折扣回报
        returns = self.compute_returns(rewards, dones, next_value)
        returns = torch.FloatTensor(returns).unsqueeze(1).to(self.device)
        
        # 将价值估计列表转换为张量
        values = torch.cat(values)
        
        # 将对数概率列表转换为张量
        log_probs = torch.stack(log_probs).unsqueeze(1)
        
        # 计算优势函数：A(s,a) = G_t - V(s)
        # 优势函数表示当前动作比平均水平好多少
        advantages = returns - values.detach()
        
        # Actor 损失：最大化优势函数（即最小化负的优势）
        # 公式: -log(π(a|s)) * A(s,a)
        actor_loss = -(log_probs * advantages).mean()
        
        # Critic 损失：最小化价值估计误差（MSE）
        # 公式: (V(s) - G_t)^2
        critic_loss = nn.MSELoss()(values, returns)
        
        # 更新 Actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # 更新 Critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        return actor_loss.item(), critic_loss.item()
    
    def train(self, env):
        """
        训练智能体
        
        主训练循环，运行多个回合，每个回合收集经验并更新网络
        
        参数:
        -----
        env: Gym 环境对象
        
        返回:
        -----
        episode_rewards: 每回合的奖励列表
        """
        print(f"开始训练 Actor-Critic 算法")
        print(f"设备: {self.device}")
        print(f"环境: {self.config.ENV_NAME}")
        print(f"最大回合数: {self.config.MAX_EPISODES}")
        print("=" * 50)
        
        # 记录训练开始时间
        start_time = datetime.now()
        
        for episode in range(self.config.MAX_EPISODES):
            # 重置环境
            state, _ = env.reset()
            
            # 存储单回合数据
            log_probs = []    # 动作对数概率
            values = []       # 状态价值估计
            rewards = []      # 奖励
            dones = []        # 结束标志
            
            episode_reward = 0  # 回合总奖励
            step = 0            # 回合步数
            
            # 单回合循环
            for step in range(self.config.MAX_STEPS):
                # 选择动作
                action, log_prob, value = self.select_action(state)
                
                # 执行动作
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                # 存储数据
                log_probs.append(log_prob)
                values.append(value)
                rewards.append(reward)
                dones.append(float(done))
                
                episode_reward += reward
                state = next_state
                
                # 如果回合结束，跳出循环
                if done:
                    break
            
            # 更新网络
            actor_loss, critic_loss = self.update(
                log_probs, values, rewards, dones, state
            )
            
            # 记录训练数据
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(step + 1)
            
            # 打印训练进度
            if (episode + 1) % self.config.PRINT_INTERVAL == 0:
                avg_reward = np.mean(self.episode_rewards[-self.config.PRINT_INTERVAL:])
                avg_length = np.mean(self.episode_lengths[-self.config.PRINT_INTERVAL:])
                print(f"回合 {episode + 1}/{self.config.MAX_EPISODES} | "
                      f"平均奖励: {avg_reward:.2f} | "
                      f"平均步数: {avg_length:.1f} | "
                      f"Actor损失: {actor_loss:.4f} | "
                      f"Critic损失: {critic_loss:.4f}")
            
            # 保存模型检查点
            if (episode + 1) % self.config.SAVE_INTERVAL == 0:
                self.save_model(episode + 1)
        
        # 训练结束
        end_time = datetime.now()
        duration = end_time - start_time
        print("=" * 50)
        print(f"训练完成！总耗时: {duration}")
        print(f"最终平均奖励（最近10回合）: {np.mean(self.episode_rewards[-10:]):.2f}")
        
        # 保存最终模型
        self.save_model("final")
        
        return self.episode_rewards
    
    def save_model(self, episode):
        """
        保存模型
        
        参数:
        -----
        episode: 回合数或标识字符串
        """
        os.makedirs(self.config.MODEL_DIR, exist_ok=True)
        
        # 保存 Actor 网络
        actor_path = os.path.join(self.config.MODEL_DIR, f"actor_episode_{episode}.pth")
        torch.save(self.actor.state_dict(), actor_path)
        
        # 保存 Critic 网络
        critic_path = os.path.join(self.config.MODEL_DIR, f"critic_episode_{episode}.pth")
        torch.save(self.critic.state_dict(), critic_path)
        
        print(f"模型已保存: {actor_path}")
    
    def load_model(self, actor_path, critic_path):
        """
        加载模型
        
        参数:
        -----
        actor_path: Actor 模型路径
        critic_path: Critic 模型路径
        """
        self.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
        self.critic.load_state_dict(torch.load(critic_path, map_location=self.device))
        print(f"模型已加载: {actor_path}, {critic_path}")
    
    def plot_results(self):
        """
        绘制训练结果
        
        生成奖励曲线图并保存
        """
        os.makedirs(self.config.RESULT_DIR, exist_ok=True)
        
        # 创建图表
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # 绘制奖励曲线
        axes[0].plot(self.episode_rewards, label='Episode Reward', alpha=0.6)
        # 绘制移动平均
        window = 10
        if len(self.episode_rewards) >= window:
            moving_avg = np.convolve(self.episode_rewards, 
                                     np.ones(window)/window, mode='valid')
            axes[0].plot(range(window-1, len(self.episode_rewards)), 
                        moving_avg, label=f'Moving Average ({window})', 
                        color='red', linewidth=2)
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Reward')
        axes[0].set_title('Actor-Critic Training Rewards')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 绘制回合长度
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
        
        # 保存图表
        plot_path = os.path.join(self.config.RESULT_DIR, 'actor_critic_training.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"训练图表已保存: {plot_path}")
        
        plt.close()


# ==========================================
# 主函数
# ==========================================

def main():
    """
    主函数：创建环境、初始化智能体、开始训练
    """
    # 创建配置
    config = Config()
    
    # 创建环境
    env = gym.make(config.ENV_NAME)
    
    # 获取状态空间和动作空间的维度
    state_dim = env.observation_space.shape[0]  # CartPole: 4
    action_dim = env.action_space.n              # CartPole: 2
    
    print(f"环境: {config.ENV_NAME}")
    print(f"状态维度: {state_dim}")
    print(f"动作维度: {action_dim}")
    print()
    
    # 创建智能体
    agent = ActorCriticAgent(state_dim, action_dim, config)
    
    # 开始训练
    episode_rewards = agent.train(env)
    
    # 绘制训练结果
    agent.plot_results()
    
    # 关闭环境
    env.close()
    
    print("\n训练完成！")
    print(f"模型保存位置: {config.MODEL_DIR}")
    print(f"结果图表位置: {config.RESULT_DIR}")


if __name__ == "__main__":
    main()
