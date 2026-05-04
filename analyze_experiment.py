#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端自动驾驶实验结果分析
============================

本脚本用于分析已经完成的端到端自动驾驶实验结果，
包括 BC 阶段和 PPO 阶段的详细分析。

使用方法:
---------
python analyze_experiment.py

输出:
-----
- 详细的训练曲线图
- 误差分析报告
- 性能指标统计
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import pickle
from datetime import datetime

# 设置绘图参数
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 10


def load_training_data(data_dir="/workspace/data"):
    """
    加载训练数据
    
    尝试从保存的文件中加载 BC 和 PPO 的训练数据
    """
    bc_losses = None
    ppo_rewards = None
    
    # 尝试加载保存的数据
    bc_data_path = os.path.join(data_dir, "bc_losses.pkl")
    ppo_data_path = os.path.join(data_dir, "ppo_rewards.pkl")
    
    if os.path.exists(bc_data_path):
        with open(bc_data_path, 'rb') as f:
            bc_losses = pickle.load(f)
        print(f"已加载 BC 损失数据: {len(bc_losses)} 个epoch")
    
    if os.path.exists(ppo_data_path):
        with open(ppo_data_path, 'rb') as f:
            ppo_rewards = pickle.load(f)
        print(f"已加载 PPO 奖励数据: {len(ppo_rewards)} 个episode")
    
    return bc_losses, ppo_rewards


def analyze_bc_stage(bc_losses):
    """分析 BC 阶段"""
    print("\n" + "="*70)
    print("阶段一: 行为克隆 (Behavior Cloning) 详细分析")
    print("="*70)
    
    epochs = np.arange(1, len(bc_losses) + 1)
    losses = np.array(bc_losses)
    
    # 基本统计
    print(f"\n【基本统计】")
    print(f"  训练轮数: {len(losses)}")
    print(f"  初始损失: {losses[0]:.8f}")
    print(f"  最终损失: {losses[-1]:.8f}")
    print(f"  最小损失: {np.min(losses):.8f}")
    print(f"  最大损失: {np.max(losses):.8f}")
    print(f"  平均损失: {np.mean(losses):.8f}")
    print(f"  损失中位数: {np.median(losses):.8f}")
    
    # 损失下降分析
    loss_reduction = losses[0] - losses[-1]
    loss_reduction_pct = (loss_reduction / losses[0]) * 100
    print(f"\n【损失下降分析】")
    print(f"  绝对下降: {loss_reduction:.8f}")
    print(f"  相对下降: {loss_reduction_pct:.2f}%")
    
    # 收敛速度分析
    threshold_50 = losses[0] * 0.5
    threshold_10 = losses[0] * 0.1
    threshold_5 = losses[0] * 0.05
    
    epoch_50 = next((i for i, l in enumerate(losses) if l <= threshold_50), len(losses))
    epoch_10 = next((i for i, l in enumerate(losses) if l <= threshold_10), len(losses))
    epoch_5 = next((i for i, l in enumerate(losses) if l <= threshold_5), len(losses))
    
    print(f"\n【收敛速度】")
    print(f"  下降到 50% 所需 epoch: {epoch_50 + 1} (损失 <= {threshold_50:.8f})")
    print(f"  下降到 10% 所需 epoch: {epoch_10 + 1} (损失 <= {threshold_10:.8f})")
    print(f"  下降到 5% 所需 epoch: {epoch_5 + 1} (损失 <= {threshold_5:.8f})")
    
    # 误差分析
    rmse = np.sqrt(np.mean(losses))
    mae = np.mean(np.sqrt(losses))
    std_loss = np.std(losses)
    
    print(f"\n【误差指标】")
    print(f"  RMSE (均方根误差): {rmse:.6f}")
    print(f"  MAE (平均绝对误差): {mae:.6f}")
    print(f"  损失标准差: {std_loss:.8f}")
    print(f"  变异系数 (CV): {std_loss / np.mean(losses):.4f}")
    
    # 分位数分析
    print(f"\n【损失分位数】")
    for p in [10, 25, 50, 75, 90, 95, 99]:
        print(f"  {p:2d}th percentile: {np.percentile(losses, p):.8f}")
    
    return {
        'epochs': epochs,
        'losses': losses,
        'rmse': rmse,
        'mae': mae,
        'final_loss': losses[-1]
    }


def analyze_ppo_stage(ppo_rewards):
    """分析 PPO 阶段"""
    print("\n" + "="*70)
    print("阶段二: PPO 微调详细分析")
    print("="*70)
    
    episodes = np.arange(1, len(ppo_rewards) + 1)
    rewards = np.array(ppo_rewards)
    
    # 基本统计
    print(f"\n【基本统计】")
    print(f"  训练回合数: {len(rewards)}")
    print(f"  初始奖励: {rewards[0]:.2f}")
    print(f"  最终奖励: {rewards[-1]:.2f}")
    print(f"  最小奖励: {np.min(rewards):.2f}")
    print(f"  最大奖励: {np.max(rewards):.2f}")
    print(f"  平均奖励: {np.mean(rewards):.2f}")
    print(f"  奖励中位数: {np.median(rewards):.2f}")
    
    # 奖励提升分析
    reward_improvement = rewards[-1] - rewards[0]
    reward_improvement_pct = (reward_improvement / abs(rewards[0])) * 100 if rewards[0] != 0 else 0
    print(f"\n【奖励提升分析】")
    print(f"  绝对提升: {reward_improvement:.2f}")
    print(f"  相对提升: {reward_improvement_pct:.2f}%")
    
    # 移动平均分析
    window_sizes = [5, 10, 20, 50]
    print(f"\n【移动平均分析】")
    for window in window_sizes:
        if len(rewards) >= window:
            ma = np.convolve(rewards, np.ones(window)/window, mode='valid')
            print(f"  MA({window:2d}): 均值={np.mean(ma):.2f}, 标准差={np.std(ma):.2f}")
    
    # 分段分析
    n_segments = 5
    segment_size = len(rewards) // n_segments
    print(f"\n【分段性能分析】")
    for i in range(n_segments):
        start = i * segment_size
        end = (i + 1) * segment_size if i < n_segments - 1 else len(rewards)
        segment = rewards[start:end]
        print(f"  回合 {start+1:4d}-{end:4d}: 均值={np.mean(segment):.2f}, "
              f"标准差={np.std(segment):.2f}, 最小={np.min(segment):.2f}, 最大={np.max(segment):.2f}")
    
    # 稳定性分析
    reward_std = np.std(rewards)
    reward_var = np.var(rewards)
    cv = reward_std / np.mean(rewards) if np.mean(rewards) != 0 else 0
    
    print(f"\n【稳定性分析】")
    print(f"  奖励标准差: {reward_std:.2f}")
    print(f"  奖励方差: {reward_var:.2f}")
    print(f"  变异系数 (CV): {cv:.4f}")
    
    if cv < 0.1:
        stability = "非常稳定 (CV < 0.1)"
    elif cv < 0.2:
        stability = "稳定 (CV < 0.2)"
    elif cv < 0.3:
        stability = "一般 (CV < 0.3)"
    else:
        stability = "不稳定 (CV >= 0.3)"
    print(f"  稳定性评估: {stability}")
    
    # 最优性能
    best_idx = np.argmax(rewards)
    best_reward = rewards[best_idx]
    print(f"\n【最优性能】")
    print(f"  最高奖励: {best_reward:.2f}")
    print(f"  最优回合: {best_idx + 1}")
    
    # 收敛分析
    final_10 = rewards[-10:]
    final_50 = rewards[-50:] if len(rewards) >= 50 else rewards
    
    print(f"\n【收敛分析】")
    print(f"  最后10回合均值: {np.mean(final_10):.2f}, 标准差: {np.std(final_10):.2f}")
    print(f"  最后50回合均值: {np.mean(final_50):.2f}, 标准差: {np.std(final_50):.2f}")
    
    if np.std(final_10) < 10:
        convergence = "已收敛"
    elif np.std(final_10) < 30:
        convergence = "基本收敛"
    else:
        convergence = "未收敛"
    print(f"  收敛状态: {convergence}")
    
    # 分位数分析
    print(f"\n【奖励分位数】")
    for p in [10, 25, 50, 75, 90, 95, 99]:
        print(f"  {p:2d}th percentile: {np.percentile(rewards, p):.2f}")
    
    return {
        'episodes': episodes,
        'rewards': rewards,
        'avg_reward': np.mean(rewards),
        'final_reward': rewards[-1],
        'best_reward': best_reward,
        'best_episode': best_idx + 1,
        'cv': cv
    }


def plot_analysis(bc_data, ppo_data, output_dir="/workspace/data/analysis"):
    """绘制分析图表"""
    print("\n" + "="*70)
    print("生成可视化图表")
    print("="*70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建大图
    fig = plt.figure(figsize=(18, 14))
    
    # ========== BC 阶段图表 ==========
    # 1. BC 损失曲线 (对数坐标)
    ax1 = plt.subplot(3, 3, 1)
    ax1.semilogy(bc_data['epochs'], bc_data['losses'], 'b-', linewidth=1.5, alpha=0.8)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('MSE Loss (log scale)')
    ax1.set_title('BC Training Loss (Log Scale)')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=bc_data['final_loss'], color='r', linestyle='--', alpha=0.7,
                label=f"Final: {bc_data['final_loss']:.6f}")
    ax1.legend()
    
    # 2. BC 损失曲线 (线性坐标)
    ax2 = plt.subplot(3, 3, 2)
    ax2.plot(bc_data['epochs'], bc_data['losses'], 'b-', linewidth=1.5, alpha=0.8)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MSE Loss')
    ax2.set_title('BC Training Loss (Linear Scale)')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=bc_data['final_loss'], color='r', linestyle='--', alpha=0.7)
    
    # 3. BC 损失分布
    ax3 = plt.subplot(3, 3, 3)
    ax3.hist(bc_data['losses'], bins=30, color='skyblue', alpha=0.7, edgecolor='black')
    ax3.axvline(np.mean(bc_data['losses']), color='r', linestyle='--', 
                label=f"Mean: {np.mean(bc_data['losses']):.6f}")
    ax3.axvline(np.median(bc_data['losses']), color='g', linestyle='--',
                label=f"Median: {np.median(bc_data['losses']):.6f}")
    ax3.set_xlabel('MSE Loss')
    ax3.set_ylabel('Frequency')
    ax3.set_title('BC Loss Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # ========== PPO 阶段图表 ==========
    # 4. PPO 奖励曲线
    ax4 = plt.subplot(3, 3, 4)
    ax4.plot(ppo_data['episodes'], ppo_data['rewards'], 'b-', 
             linewidth=0.8, alpha=0.4, label='Episode Reward')
    
    # 移动平均
    for window, color in [(10, 'red'), (50, 'orange')]:
        if len(ppo_data['rewards']) >= window:
            ma = np.convolve(ppo_data['rewards'], np.ones(window)/window, mode='valid')
            ax4.plot(range(window, len(ppo_data['rewards']) + 1), 
                     ma, color=color, linewidth=2, 
                     label=f'MA({window})')
    
    ax4.axhline(y=ppo_data['avg_reward'], color='g', linestyle='--', 
                label=f"Average: {ppo_data['avg_reward']:.2f}")
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Reward')
    ax4.set_title('PPO Training Rewards')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. PPO 奖励分布
    ax5 = plt.subplot(3, 3, 5)
    ax5.hist(ppo_data['rewards'], bins=40, color='lightgreen', alpha=0.7, edgecolor='black')
    ax5.axvline(np.mean(ppo_data['rewards']), color='r', linestyle='--', 
                label=f"Mean: {np.mean(ppo_data['rewards']):.2f}")
    ax5.axvline(np.median(ppo_data['rewards']), color='g', linestyle='--',
                label=f"Median: {np.median(ppo_data['rewards']):.2f}")
    ax5.axvline(np.mean(ppo_data['rewards']) + np.std(ppo_data['rewards']), 
                color='orange', linestyle=':', label=f"+1σ")
    ax5.axvline(np.mean(ppo_data['rewards']) - np.std(ppo_data['rewards']), 
                color='orange', linestyle=':', label=f"-1σ")
    ax5.set_xlabel('Reward')
    ax5.set_ylabel('Frequency')
    ax5.set_title('PPO Reward Distribution')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. PPO 箱线图 (分段)
    ax6 = plt.subplot(3, 3, 6)
    n_segments = 5
    segment_size = len(ppo_data['rewards']) // n_segments
    segments = []
    labels = []
    for i in range(n_segments):
        start = i * segment_size
        end = (i + 1) * segment_size if i < n_segments - 1 else len(ppo_data['rewards'])
        segments.append(ppo_data['rewards'][start:end])
        labels.append(f'{start+1}-{end}')
    
    bp = ax6.boxplot(segments, labels=labels, patch_artist=True)
    colors = ['lightblue', 'lightgreen', 'lightyellow', 'lightcoral', 'lightpink']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    ax6.set_xlabel('Episode Range')
    ax6.set_ylabel('Reward')
    ax6.set_title('Reward Distribution by Stage')
    ax6.grid(True, alpha=0.3)
    
    # ========== 综合分析 ==========
    # 7. 学习曲线趋势
    ax7 = plt.subplot(3, 3, 7)
    
    # 计算累积平均
    cumsum = np.cumsum(ppo_data['rewards'])
    cumavg = cumsum / np.arange(1, len(cumsum) + 1)
    
    ax7.plot(ppo_data['episodes'], ppo_data['rewards'], 'b-', 
             alpha=0.3, linewidth=0.8, label='Raw')
    ax7.plot(ppo_data['episodes'], cumavg, 'r-', 
             linewidth=2, label='Cumulative Average')
    ax7.set_xlabel('Episode')
    ax7.set_ylabel('Reward')
    ax7.set_title('Learning Curve (Cumulative Average)')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    # 8. 奖励变化率
    ax8 = plt.subplot(3, 3, 8)
    reward_diff = np.diff(ppo_data['rewards'])
    ax8.plot(ppo_data['episodes'][1:], reward_diff, 'b-', alpha=0.5, linewidth=0.8)
    ax8.axhline(y=0, color='r', linestyle='-', alpha=0.7)
    ax8.axhline(y=np.mean(reward_diff), color='g', linestyle='--', 
                label=f"Mean: {np.mean(reward_diff):.2f}")
    ax8.set_xlabel('Episode')
    ax8.set_ylabel('Reward Change')
    ax8.set_title('Episode-to-Episode Reward Change')
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # 9. 性能指标汇总
    ax9 = plt.subplot(3, 3, 9)
    ax9.axis('off')
    
    summary_text = f"""
╔══════════════════════════════════════════════════════════╗
║              端到端自动驾驶实验结果汇总                   ║
╠══════════════════════════════════════════════════════════╣
║  行为克隆 (BC) 阶段                                      ║
║  ├─ 训练轮数: {len(bc_data['losses']):4d}                                  ║
║  ├─ 初始损失: {bc_data['losses'][0]:.6f}                          ║
║  ├─ 最终损失: {bc_data['final_loss']:.6f}                          ║
║  ├─ RMSE: {bc_data['rmse']:.6f}                              ║
║  └─ MAE: {bc_data['mae']:.6f}                               ║
║                                                          ║
║  PPO 微调阶段                                            ║
║  ├─ 训练回合: {len(ppo_data['rewards']):4d}                                ║
║  ├─ 初始奖励: {ppo_data['rewards'][0]:8.2f}                            ║
║  ├─ 最终奖励: {ppo_data['final_reward']:8.2f}                            ║
║  ├─ 平均奖励: {ppo_data['avg_reward']:8.2f}                            ║
║  ├─ 最佳奖励: {ppo_data['best_reward']:8.2f} (回合 {ppo_data['best_episode']:4d})          ║
║  ├─ 奖励标准差: {np.std(ppo_data['rewards']):7.2f}                           ║
║  └─ 变异系数: {ppo_data['cv']:.4f}                              ║
║                                                          ║
║  综合评估                                                ║
║  ├─ 训练稳定性: {"优秀" if ppo_data['cv'] < 0.1 else "良好" if ppo_data['cv'] < 0.2 else "一般":8s}                        ║
║  ├─ 学习效果: {"显著提升" if ppo_data['final_reward'] > ppo_data['rewards'][0] * 1.5 else "有所提升":8s}                        ║
║  └─ 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M'):16s}              ║
╚══════════════════════════════════════════════════════════╝
    """
    
    ax9.text(0.5, 0.5, summary_text, transform=ax9.transAxes,
            fontsize=9, verticalalignment='center', horizontalalignment='center',
            fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.suptitle('End-to-End Autopilot Experiment Analysis', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # 保存图表
    output_path = os.path.join(output_dir, 'experiment_analysis.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"分析图表已保存: {output_path}")
    
    plt.close()


def generate_text_report(bc_data, ppo_data, output_dir="/workspace/data/analysis"):
    """生成文本报告"""
    print("\n" + "="*70)
    print("生成文本报告")
    print("="*70)
    
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, 'experiment_report.txt')
    
    with open(report_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("端到端自动驾驶实验详细报告\n")
        f.write("="*70 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # BC 阶段
        f.write("-"*70 + "\n")
        f.write("阶段一: 行为克隆 (Behavior Cloning)\n")
        f.write("-"*70 + "\n")
        f.write(f"训练轮数: {len(bc_data['losses'])}\n")
        f.write(f"初始损失: {bc_data['losses'][0]:.8f}\n")
        f.write(f"最终损失: {bc_data['final_loss']:.8f}\n")
        f.write(f"损失下降: {((bc_data['losses'][0] - bc_data['final_loss']) / bc_data['losses'][0] * 100):.2f}%\n")
        f.write(f"RMSE: {bc_data['rmse']:.6f}\n")
        f.write(f"MAE: {bc_data['mae']:.6f}\n\n")
        
        # PPO 阶段
        f.write("-"*70 + "\n")
        f.write("阶段二: PPO 微调\n")
        f.write("-"*70 + "\n")
        f.write(f"训练回合: {len(ppo_data['rewards'])}\n")
        f.write(f"初始奖励: {ppo_data['rewards'][0]:.2f}\n")
        f.write(f"最终奖励: {ppo_data['final_reward']:.2f}\n")
        f.write(f"平均奖励: {ppo_data['avg_reward']:.2f}\n")
        f.write(f"最佳奖励: {ppo_data['best_reward']:.2f} (回合 {ppo_data['best_episode']})\n")
        f.write(f"奖励标准差: {np.std(ppo_data['rewards']):.2f}\n")
        f.write(f"变异系数: {ppo_data['cv']:.4f}\n\n")
        
        # 综合评估
        f.write("-"*70 + "\n")
        f.write("综合评估\n")
        f.write("-"*70 + "\n")
        
        if ppo_data['cv'] < 0.1:
            stability = "非常稳定"
        elif ppo_data['cv'] < 0.2:
            stability = "稳定"
        elif ppo_data['cv'] < 0.3:
            stability = "一般"
        else:
            stability = "不稳定"
        f.write(f"训练稳定性: {stability}\n")
        
        improvement = ppo_data['final_reward'] - ppo_data['rewards'][0]
        if improvement > ppo_data['rewards'][0] * 0.5:
            learning = "显著提升"
        elif improvement > 0:
            learning = "有所提升"
        else:
            learning = "需要优化"
        f.write(f"学习效果: {learning}\n")
        
        final_10_std = np.std(ppo_data['rewards'][-10:])
        if final_10_std < 10:
            convergence = "已收敛"
        elif final_10_std < 30:
            convergence = "基本收敛"
        else:
            convergence = "未收敛"
        f.write(f"收敛状态: {convergence}\n\n")
        
        f.write("="*70 + "\n")
        f.write("报告生成完成\n")
        f.write("="*70 + "\n")
    
    print(f"文本报告已保存: {report_path}")


def main():
    """主函数"""
    print("="*70)
    print("端到端自动驾驶实验结果分析")
    print("="*70)
    
    # 加载数据
    bc_losses, ppo_rewards = load_training_data()
    
    if bc_losses is None or ppo_rewards is None:
        print("\n错误: 无法加载训练数据")
        print("请确保已经运行过 end_to_end_autopilot.py 完成训练")
        print("并且训练数据已保存到 /workspace/data/ 目录")
        return
    
    # 分析 BC 阶段
    bc_data = analyze_bc_stage(bc_losses)
    
    # 分析 PPO 阶段
    ppo_data = analyze_ppo_stage(ppo_rewards)
    
    # 绘制图表
    plot_analysis(bc_data, ppo_data)
    
    # 生成文本报告
    generate_text_report(bc_data, ppo_data)
    
    print("\n" + "="*70)
    print("分析完成!")
    print("="*70)
    print("输出文件:")
    print("  - /workspace/data/analysis/experiment_analysis.png")
    print("  - /workspace/data/analysis/experiment_report.txt")


if __name__ == "__main__":
    main()
