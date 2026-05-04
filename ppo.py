#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PPO (Proximal Policy Optimization) 算法实现
============================================

这是一个完整的 PPO (近端策略优化) 强化学习算法实现，使用 PyTorch 框架。

算法简介:
---------
PPO 是 OpenAI 于 2017 年提出的策略梯度算法，是当前最流行的强化学习算法之一。
它通过限制策略更新的幅度，在保证训练稳定性的同时实现高效学习。

核心创新 - Clip 机制:
--------------------
PPO 的核心是 clipped surrogate objective:
    L^CLIP(θ) = E[min(r_t(θ) * A_t, clip(r_t(θ), 1-ε, 1+ε) * A_t)]

其中:
    - r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)  是策略比率
    - A_t 是优势函数估计
    - ε 是超参数(通常 0.1-0.2)，限制策略更新幅度

这种设计确保新策略不会偏离旧策略太远，避免策略崩溃。

算法优势:
---------
1. 训练稳定性高：Clip 机制防止策略剧烈变化
2. 样本效率高：支持多 epoch 更新，充分利用收集的数据
3. 实现简单：相比 TRPO 更简单，无需计算 Fisher 信息矩阵
4. 通用性强：适用于连续和离散动作空间
5. 超参数鲁棒：对超参数选择不敏感

关键组件:
---------
1. Actor 网络: 输出动作概率分布(离散)或均值/方差(连续)
2. Critic 网络: 估计状态价值函数 V(s)
3. GAE (Generalized Advantage Estimation): 计算优势函数
4. 经验收集: 收集固定长度的轨迹数据
5. 多 epoch 更新: 重复使用收集的数据进行多次更新

环境:
-----
使用 OpenAI Gym 的 CartPole-v1 环境作为示例：
- 状态空间: 4维连续值(小车位置、速度、杆角度、角速度)
- 动作空间: 2维离散值(左移或右移)
- 目标: 保持杆子直立，小车不越界

作者: AI Assistant
日期: 2026-04-28
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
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
    PPO 训练超参数配置类
    
    集中管理所有训练相关的超参数，方便调参和复现实验
    
    关键超参数说明:
    --------------
    - PPO_EPS: Clip 参数 ε，控制策略更新幅度，越小越保守
    - PPO_EPOCHS: 每次收集数据后的更新轮数，越大样本利用率越高
    - GAE_LAMBDA: GAE 参数 λ，控制偏差-方差权衡，0 为 TD，1 为蒙特卡洛
    """
    
    # 环境参数
    ENV_NAME = 'CartPole-v1'      # Gym 环境名称
    MAX_EPISODES = 1000           # 最大训练回合数
    MAX_STEPS = 500               # 每回合最大步数
    
    # 网络参数
    HIDDEN_DIM = 128              # 隐藏层维度
    LEARNING_RATE = 3e-4          # 学习率(通常 3e-4 是较好的默认值)
    
    # PPO 特有参数
    GAMMA = 0.99                  # 折扣因子(未来奖励的衰减系数)
    GAE_LAMBDA = 0.95             # GAE 参数 λ (0-1之间，越大越接近蒙特卡洛)
    PPO_EPS = 0.2                 # Clip 参数 ε (通常 0.1-0.2)
    PPO_EPOCHS = 10               # 每次数据收集后的更新 epoch 数
    BATCH_SIZE = 64               # 小批量大小
    
    # 训练参数
    STEPS_PER_UPDATE = 2048       # 每次更新前收集的步数
    VALUE_COEF = 0.5              # 价值损失系数
    ENTROPY_COEF = 0.01           # 熵奖励系数(鼓励探索)
    MAX_GRAD_NORM = 0.5           # 梯度裁剪阈值
    
    # 日志参数
    PRINT_INTERVAL = 10           # 打印间隔(每多少回合打印一次)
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
    Actor (策略) 网络
    
    功能:
    -----
    输入状态，输出动作的概率分布
    对于离散动作空间，使用 softmax 输出每个动作的概率
    
    网络结构:
    ---------
    输入层(状态维度) -> 隐藏层(128) -> ReLU -> 隐藏层(128) -> ReLU -> 输出层(动作维度) -> Softmax
    
    参数:
    -----
    state_dim: 状态空间维度
    action_dim: 动作空间维度
    hidden_dim: 隐藏层维度(默认128)
    """
    
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(Actor, self).__init__()
        
        # 第一层全连接：状态 -> 隐藏层
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        
        # 第二层全连接：隐藏层 -> 隐藏层
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # 第三层全连接：隐藏层 -> 动作概率
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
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
        
        # 第二层：隐藏层 -> 隐藏层 + ReLU激活
        x = self.relu(self.fc2(x))
        
        # 第三层：隐藏层 -> 动作分数
        action_logits = self.fc3(x)
        
        # Softmax：将分数转换为概率分布
        action_probs = self.softmax(action_logits)
        
        return action_probs
    
    def select_action(self, state, deterministic=False):
        """
        根据当前状态选择动作
        
        参数:
        -----
        state: 当前状态
        deterministic: 是否确定性选择(测试时用True，训练时用False)
        
        返回:
        -----
        action: 选择的动作索引
        log_prob: 动作的对数概率(用于梯度计算)
        """
        # 获取动作概率分布
        probs = self.forward(state)
        
        # 创建分类分布
        dist = Categorical(probs)
        
        if deterministic:
            # 确定性选择：选择概率最大的动作
            action = probs.argmax(dim=-1)
            log_prob = None
        else:
            # 随机采样：从分布中采样动作
            action = dist.sample()
            # 计算动作的对数概率
            log_prob = dist.log_prob(action)
        
        return action, log_prob


# ==========================================
# Critic 网络定义
# ==========================================

class Critic(nn.Module):
    """
    Critic (价值) 网络
    
    功能:
    -----
    输入状态，输出状态价值估计 V(s)
    用于计算优势函数，评估动作的好坏
    
    网络结构:
    ---------
    输入层(状态维度) -> 隐藏层(128) -> ReLU -> 隐藏层(128) -> ReLU -> 输出层(1)
    
    输出是标量值，表示当前状态的期望累积奖励
    
    参数:
    -----
    state_dim: 状态空间维度
    hidden_dim: 隐藏层维度(默认128)
    """
    
    def __init__(self, state_dim, hidden_dim=128):
        super(Critic, self).__init__()
        
        # 第一层全连接：状态 -> 隐藏层
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        
        # 第二层全连接：隐藏层 -> 隐藏层
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # 第三层全连接：隐藏层 -> 状态价值(标量)
        self.fc3 = nn.Linear(hidden_dim, 1)
        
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
        
        # 第二层：隐藏层 -> 隐藏层 + ReLU激活
        x = self.relu(self.fc2(x))
        
        # 第三层：隐藏层 -> 状态价值
        value = self.fc3(x)
        
        return value


# ==========================================
# PPO Agent 定义
# ==========================================

class PPOAgent:
    """
    PPO (Proximal Policy Optimization) 智能体
    
    整合 Actor 和 Critic 网络，实现完整的 PPO 训练逻辑
    
    核心功能:
    ---------
    1. 经验收集：运行多个步数，收集 (s, a, r, s', done) 数据
    2. GAE 计算：使用广义优势估计计算优势函数
    3. 多 epoch 更新：重复使用收集的数据进行多次策略更新
    4. Clip 机制：限制策略更新幅度，保证稳定性
    
    训练流程:
    ---------
    for episode in range(max_episodes):
        1. 收集轨迹数据 (运行 N 步)
        2. 计算 GAE 优势和回报
        3. 进行 K 次 epoch 更新
        4. 重复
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
        
        # 创建 Actor 网络并移动到指定设备(GPU/CPU)
        self.actor = Actor(state_dim, action_dim, config.HIDDEN_DIM).to(self.device)
        
        # 创建 Critic 网络并移动到指定设备
        self.critic = Critic(state_dim, config.HIDDEN_DIM).to(self.device)
        
        # 创建优化器(Adam 是 PPO 的首选优化器)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config.LEARNING_RATE)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=config.LEARNING_RATE)
        
        # 训练记录
        self.episode_rewards = []  # 每回合的总奖励
        self.episode_lengths = []  # 每回合的步数
        self.actor_losses = []     # Actor 损失记录
        self.critic_losses = []    # Critic 损失记录
        self.entropy_losses = []   # 熵损失记录
    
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
        
        return action.item(), log_prob, value
    
    def compute_gae(self, rewards, values, dones, gamma=0.99, lambda_=0.95):
        """
        计算 GAE (Generalized Advantage Estimation)
        
        GAE 是一种优势函数估计方法，平衡了偏差和方差：
        - λ = 0: 退化为 TD 误差，偏差大，方差小
        - λ = 1: 退化为蒙特卡洛，偏差小，方差大
        - λ = 0.95: 常用值，在两者之间取得平衡
        
        公式:
        -----
        δ_t = r_t + γ * V(s_{t+1}) - V(s_t)  (TD 误差)
        A_t = δ_t + (γλ) * δ_{t+1} + (γλ)^2 * δ_{t+2} + ...
        
        参数:
        -----
        rewards: 奖励列表
        values: 价值估计列表
        dones: 结束标志列表
        gamma: 折扣因子
        lambda_: GAE 参数
        
        返回:
        -----
        advantages: 优势函数估计
        """
        advantages = []
        gae = 0
        
        # 从后向前计算 GAE
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                # 最后一步，没有下一个状态
                next_value = 0
            else:
                next_value = values[t + 1]
            
            # TD 误差: δ = r + γ * V(s') - V(s)
            delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
            
            # GAE: A = δ + (γλ) * A_next
            gae = delta + gamma * lambda_ * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        
        return torch.FloatTensor(advantages).to(self.device)
    
    def collect_trajectories(self, env):
        """
        收集轨迹数据
        
        运行多个步数，收集 (s, a, r, log_prob, value, done) 数据
        这是 PPO 的 on-policy 数据收集过程
        
        参数:
        -----
        env: Gym 环境对象
        
        返回:
        -----
        trajectories: 包含收集数据的字典
        """
        observations = []
        actions = []
        log_probs = []
        rewards = []
        dones = []
        values = []
        
        obs, _ = env.reset()
        
        for step in range(self.config.STEPS_PER_UPDATE):
            # 选择动作
            action, log_prob, value = self.select_action(obs)
            
            # 执行动作
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 存储数据
            observations.append(obs)
            actions.append(action)
            log_probs.append(log_prob.item())
            rewards.append(reward)
            dones.append(float(done))
            values.append(value.item())
            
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
        PPO 核心更新逻辑
        
        使用收集的轨迹数据，进行多 epoch 的策略和价值网络更新
        
        PPO Clip 目标函数:
        ------------------
        L^CLIP(θ) = E[min(r_t(θ) * A_t, clip(r_t(θ), 1-ε, 1+ε) * A_t)]
        
        其中 r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)
        
        这种设计确保:
        1. 当 A_t > 0 (好动作) 时，增加动作概率，但不超过 (1+ε) 倍
        2. 当 A_t < 0 (坏动作) 时，减少动作概率，但不低于 (1-ε) 倍
        
        参数:
        -----
        trajectories: 收集的轨迹数据字典
        
        返回:
        -----
        actor_loss: Actor 损失
        critic_loss: Critic 损失
        entropy: 策略熵
        """
        # 转换数据到张量
        obs = torch.FloatTensor(trajectories['observations']).to(self.device)
        actions = torch.LongTensor(trajectories['actions']).to(self.device)
        old_log_probs = torch.FloatTensor(trajectories['log_probs']).to(self.device)
        rewards = trajectories['rewards']
        dones = trajectories['dones']
        values = trajectories['values']
        
        # 计算 GAE 优势
        advantages = self.compute_gae(
            rewards, values, dones,
            self.config.GAMMA,
            self.config.GAE_LAMBDA
        )
        
        # 归一化优势(有助于训练稳定性)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 计算回报(用于更新价值函数)
        returns = advantages + torch.FloatTensor(values).to(self.device)
        
        # 多 epoch 更新
        dataset_size = len(obs)
        indices = np.arange(dataset_size)
        
        epoch_actor_losses = []
        epoch_critic_losses = []
        epoch_entropies = []
        
        for epoch in range(self.config.PPO_EPOCHS):
            # 随机打乱数据
            np.random.shuffle(indices)
            
            # 小批量更新
            for start in range(0, dataset_size, self.config.BATCH_SIZE):
                end = min(start + self.config.BATCH_SIZE, dataset_size)
                batch_idx = indices[start:end]
                
                batch_obs = obs[batch_idx]
                batch_actions = actions[batch_idx]
                batch_old_log_probs = old_log_probs[batch_idx]
                batch_advantages = advantages[batch_idx]
                batch_returns = returns[batch_idx]
                
                # ========== Actor 更新 ==========
                # 获取当前策略的动作概率
                action_probs = self.actor(batch_obs)
                dist = Categorical(action_probs)
                
                # 计算新的对数概率
                new_log_probs = dist.log_prob(batch_actions)
                
                # 计算策略比率: r = π_new / π_old
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # 计算 Clip 目标
                surr1 = ratio * batch_advantages  # 未裁剪的目标
                surr2 = torch.clamp(
                    ratio,
                    1 - self.config.PPO_EPS,
                    1 + self.config.PPO_EPS
                ) * batch_advantages  # 裁剪后的目标
                
                # PPO 损失: 取最小值，防止策略更新过大
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # 计算策略熵(鼓励探索)
                entropy = dist.entropy().mean()
                
                # 总 Actor 损失 = 策略损失 - 熵奖励
                total_actor_loss = actor_loss - self.config.ENTROPY_COEF * entropy
                
                # 更新 Actor
                self.actor_optimizer.zero_grad()
                total_actor_loss.backward()
                # 梯度裁剪(防止梯度爆炸)
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.MAX_GRAD_NORM)
                self.actor_optimizer.step()
                
                # ========== Critic 更新 ==========
                # 计算当前价值估计
                batch_values = self.critic(batch_obs).squeeze()
                
                # 价值损失: MSE(预测价值, 实际回报)
                critic_loss = F.mse_loss(batch_values, batch_returns)
                
                # 更新 Critic
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.MAX_GRAD_NORM)
                self.critic_optimizer.step()
                
                # 记录损失
                epoch_actor_losses.append(actor_loss.item())
                epoch_critic_losses.append(critic_loss.item())
                epoch_entropies.append(entropy.item())
        
        # 返回平均损失
        return (
            np.mean(epoch_actor_losses),
            np.mean(epoch_critic_losses),
            np.mean(epoch_entropies)
        )
    
    def train(self, env):
        """
        训练智能体
        
        主训练循环，交替进行数据收集和策略更新
        
        参数:
        -----
        env: Gym 环境对象
        
        返回:
        -----
        episode_rewards: 每回合的奖励列表
        """
        print(f"开始训练 PPO 算法")
        print(f"设备: {self.device}")
        print(f"环境: {self.config.ENV_NAME}")
        print(f"最大回合数: {self.config.MAX_EPISODES}")
        print(f"每次更新步数: {self.config.STEPS_PER_UPDATE}")
        print(f"PPO Epochs: {self.config.PPO_EPOCHS}")
        print(f"Clip Epsilon: {self.config.PPO_EPS}")
        print(f"GAE Lambda: {self.config.GAE_LAMBDA}")
        print("=" * 50)
        
        # 记录训练开始时间
        start_time = datetime.now()
        
        episode_count = 0
        total_steps = 0
        
        while episode_count < self.config.MAX_EPISODES:
            # 收集轨迹数据
            trajectories = self.collect_trajectories(env)
            
            # 计算本次数据收集期间的回合奖励
            # 按 done 标志分割，计算每个完整回合的奖励
            episode_rewards_batch = []
            current_episode_reward = 0
            
            for i, (reward, done) in enumerate(zip(trajectories['rewards'], trajectories['dones'])):
                current_episode_reward += reward
                if done == 1.0:
                    episode_rewards_batch.append(current_episode_reward)
                    current_episode_reward = 0
            
            # 如果有未完成的回合，也记录下来
            if current_episode_reward > 0:
                episode_rewards_batch.append(current_episode_reward)
            
            # 记录回合奖励
            for reward in episode_rewards_batch:
                if episode_count < self.config.MAX_EPISODES:
                    self.episode_rewards.append(reward)
                    episode_count += 1
            
            # 更新策略
            actor_loss, critic_loss, entropy = self.update(trajectories)
            self.actor_losses.append(actor_loss)
            self.critic_losses.append(critic_loss)
            self.entropy_losses.append(entropy)
            
            total_steps += self.config.STEPS_PER_UPDATE
            
            # 打印训练进度
            if episode_count % self.config.PRINT_INTERVAL == 0 and episode_rewards_batch:
                avg_reward = np.mean(self.episode_rewards[-self.config.PRINT_INTERVAL:])
                print(f"回合 {episode_count}/{self.config.MAX_EPISODES} | "
                      f"总步数: {total_steps} | "
                      f"平均奖励: {avg_reward:.2f} | "
                      f"Actor损失: {actor_loss:.4f} | "
                      f"Critic损失: {critic_loss:.4f} | "
                      f"熵: {entropy:.4f}")
            
            # 保存模型检查点
            if episode_count % self.config.SAVE_INTERVAL == 0 and episode_count > 0:
                self.save_model(episode_count)
        
        # 训练结束
        end_time = datetime.now()
        duration = end_time - start_time
        print("=" * 50)
        print(f"训练完成！总耗时: {duration}")
        print(f"最终平均奖励(最近10回合): {np.mean(self.episode_rewards[-10:]):.2f}")
        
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
        actor_path = os.path.join(self.config.MODEL_DIR, f"actor_ppo_episode_{episode}.pth")
        torch.save(self.actor.state_dict(), actor_path)
        
        # 保存 Critic 网络
        critic_path = os.path.join(self.config.MODEL_DIR, f"critic_ppo_episode_{episode}.pth")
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
    
    def evaluate(self, env, num_episodes=10):
        """
        评估训练好的模型
        
        参数:
        -----
        env: Gym 环境对象
        num_episodes: 评估回合数
        
        返回:
        -----
        avg_reward: 平均奖励
        """
        print(f"\n评估模型 ({num_episodes} 回合)...")
        self.actor.eval()
        
        eval_rewards = []
        
        for episode in range(num_episodes):
            obs, _ = env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                # 确定性选择动作
                state_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    action, _ = self.actor.select_action(state_tensor, deterministic=True)
                
                obs, reward, terminated, truncated, _ = env.step(action.item())
                done = terminated or truncated
                episode_reward += reward
            
            eval_rewards.append(episode_reward)
            print(f"  回合 {episode + 1}: 奖励 = {episode_reward:.2f}")
        
        avg_reward = np.mean(eval_rewards)
        std_reward = np.std(eval_rewards)
        print(f"平均奖励: {avg_reward:.2f} ± {std_reward:.2f}")
        
        self.actor.train()
        return avg_reward
    
    def plot_results(self):
        """
        绘制训练结果
        
        生成奖励曲线和损失曲线图并保存
        """
        os.makedirs(self.config.RESULT_DIR, exist_ok=True)
        
        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 绘制奖励曲线
        axes[0, 0].plot(self.episode_rewards, label='Episode Reward', alpha=0.6, color='blue')
        # 绘制移动平均
        window = 10
        if len(self.episode_rewards) >= window:
            moving_avg = np.convolve(
                self.episode_rewards,
                np.ones(window) / window,
                mode='valid'
            )
            axes[0, 0].plot(
                range(window - 1, len(self.episode_rewards)),
                moving_avg,
                label=f'Moving Average ({window})',
                color='red',
                linewidth=2
            )
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].set_title('PPO Training Rewards')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 绘制 Actor 损失
        axes[0, 1].plot(self.actor_losses, label='Actor Loss', color='orange')
        axes[0, 1].set_xlabel('Update')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Actor Loss (PPO Objective)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 绘制 Critic 损失
        axes[1, 0].plot(self.critic_losses, label='Critic Loss', color='green')
        axes[1, 0].set_xlabel('Update')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].set_title('Critic Loss (Value MSE)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 绘制策略熵
        axes[1, 1].plot(self.entropy_losses, label='Entropy', color='purple')
        axes[1, 1].set_xlabel('Update')
        axes[1, 1].set_ylabel('Entropy')
        axes[1, 1].set_title('Policy Entropy (Exploration)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存图表
        plot_path = os.path.join(self.config.RESULT_DIR, 'ppo_training.png')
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
    agent = PPOAgent(state_dim, action_dim, config)
    
    # 开始训练
    episode_rewards = agent.train(env)
    
    # 绘制训练结果
    agent.plot_results()
    
    # 评估模型
    agent.evaluate(env, num_episodes=10)
    
    # 关闭环境
    env.close()
    
    print("\n训练完成！")
    print(f"模型保存位置: {config.MODEL_DIR}")
    print(f"结果图表位置: {config.RESULT_DIR}")


if __name__ == "__main__":
    main()
