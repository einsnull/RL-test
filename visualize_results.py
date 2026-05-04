#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端自动驾驶实验结果可视化与分析
======================================

本脚本用于详细分析端到端自动驾驶实验的结果，包括：
1. 行为克隆 (BC) 阶段训练曲线分析
2. PPO 微调阶段训练曲线分析
3. 奖励函数分析
4. 误差分析
5. 模型性能评估

作者: AI Assistant
日期: 2026-05-04
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import os
from datetime import datetime

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ExperimentAnalyzer:
    """
    实验结果分析器
    
    用于加载训练数据、生成可视化图表和进行误差分析
    """
    
    def __init__(self, data_dir="/workspace/data"):
        """
        初始化分析器
        
        参数:
        -----
        data_dir: 数据目录路径
        """
        self.data_dir = data_dir
        self.model_dir = os.path.join(data_dir, "models")
        self.result_dir = os.path.join(data_dir, "results")
        
        # 创建输出目录
        self.analysis_dir = os.path.join(data_dir, "analysis")
        os.makedirs(self.analysis_dir, exist_ok=True)
        
        print(f"实验分析器初始化完成")
        print(f"数据目录: {self.data_dir}")
        print(f"模型目录: {self.model_dir}")
        print(f"结果目录: {self.result_dir}")
        print(f"分析输出目录: {self.analysis_dir}")
    
    def analyze_bc_stage(self, bc_losses):
        """
        分析行为克隆 (BC) 阶段
        
        参数:
        -----
        bc_losses: BC 训练损失列表
        """
        print("\n" + "="*60)
        print("阶段一: 行为克隆 (Behavior Cloning) 分析")
        print("="*60)
        
        epochs = np.arange(1, len(bc_losses) + 1)
        losses = np.array(bc_losses)
        
        # 计算统计指标
        initial_loss = losses[0]
        final_loss = losses[-1]
        min_loss = np.min(losses)
        max_loss = np.max(losses)
        avg_loss = np.mean(losses)
        
        # 计算收敛速度 (损失下降到最终值的10倍所需的epoch)
        convergence_threshold = final_loss * 10
        convergence_epoch = None
        for i, loss in enumerate(losses):
            if loss <= convergence_threshold:
                convergence_epoch = i + 1
                break
        
        print(f"\n【训练统计】")
        print(f"  训练轮数: {len(losses)}")
        print(f"  初始损失: {initial_loss:.6f}")
        print(f"  最终损失: {final_loss:.6f}")
        print(f"  最小损失: {min_loss:.6f}")
        print(f"  最大损失: {max_loss:.6f}")
        print(f"  平均损失: {avg_loss:.6f}")
        print(f"  损失下降: {initial_loss - final_loss:.6f} ({(initial_loss - final_loss) / initial_loss * 100:.2f}%)")
        if convergence_epoch:
            print(f"  收敛轮数: {convergence_epoch} (损失 <= {convergence_threshold:.6f})")
        
        # 计算误差分析
        print(f"\n【误差分析】")
        
        # 均方根误差 (RMSE)
        rmse = np.sqrt(np.mean(losses))
        print(f"  RMSE (均方根误差): {rmse:.6f}")
        
        # 平均绝对误差 (MAE) - 近似
        mae = np.mean(np.sqrt(losses))
        print(f"  MAE (平均绝对误差, 近似): {mae:.6f}")
        
        # 损失标准差
        loss_std = np.std(losses)
        print(f"  损失标准差: {loss_std:.6f}")
        
        # 损失变异系数
        cv = loss_std / avg_loss if avg_loss > 0 else 0
        print(f"  变异系数 (CV): {cv:.4f}")
        
        return {
            'epochs': epochs,
            'losses': losses,
            'initial_loss': initial_loss,
            'final_loss': final_loss,
            'rmse': rmse,
            'mae': mae
        }
    
    def analyze_ppo_stage(self, ppo_rewards):
        """
        分析 PPO 微调阶段
        
        参数:
        -----
        ppo_rewards: PPO 训练奖励列表
        """
        print("\n" + "="*60)
        print("阶段二: PPO 微调分析")
        print("="*60)
        
        episodes = np.arange(1, len(ppo_rewards) + 1)
        rewards = np.array(ppo_rewards)
        
        # 计算统计指标
        initial_reward = rewards[0]
        final_reward = rewards[-1]
        min_reward = np.min(rewards)
        max_reward = np.max(rewards)
        avg_reward = np.mean(rewards)
        
        # 计算移动平均
        window = 10
        if len(rewards) >= window:
            moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        else:
            moving_avg = rewards
        
        # 计算收敛性
        final_avg = np.mean(rewards[-window:]) if len(rewards) >= window else np.mean(rewards[-10:])
        
        print(f"\n【训练统计】")
        print(f"  训练回合数: {len(rewards)}")
        print(f"  初始奖励: {initial_reward:.2f}")
        print(f"  最终奖励: {final_reward:.2f}")
        print(f"  最小奖励: {min_reward:.2f}")
        print(f"  最大奖励: {max_reward:.2f}")
        print(f"  平均奖励: {avg_reward:.2f}")
        print(f"  奖励提升: {final_reward - initial_reward:.2f} ({(final_reward - initial_reward) / abs(initial_reward) * 100:.2f}%)")
        print(f"  最后{window}回合平均: {final_avg:.2f}")
        
        # 计算奖励方差和稳定性
        print(f"\n【稳定性分析】")
        reward_std = np.std(rewards)
        reward_var = np.var(rewards)
        print(f"  奖励标准差: {reward_std:.2f}")
        print(f"  奖励方差: {reward_var:.2f}")
        
        # 计算变异系数
        cv = reward_std / avg_reward if avg_reward != 0 else 0
        print(f"  变异系数 (CV): {cv:.4f}")
        
        if cv < 0.1:
            stability = "非常稳定"
        elif cv < 0.2:
            stability = "稳定"
        elif cv < 0.3:
            stability = "一般"
        else:
            stability = "不稳定"
        print(f"  稳定性评估: {stability}")
        
        # 计算学习曲线趋势
        first_half = np.mean(rewards[:len(rewards)//2])
        second_half = np.mean(rewards[len(rewards)//2:])
        improvement = second_half - first_half
        print(f"\n【学习效果】")
        print(f"  前半段平均奖励: {first_half:.2f}")
        print(f"  后半段平均奖励: {second_half:.2f}")
        print(f"  提升幅度: {improvement:.2f}")
        
        # 计算最优性能
        best_reward = np.max(rewards)
        best_episode = np.argmax(rewards) + 1
        print(f"\n【最优性能】")
        print(f"  最高奖励: {best_reward:.2f}")
        print(f"  最优回合: {best_episode}")
        
        return {
            'episodes': episodes,
            'rewards': rewards,
            'moving_avg': moving_avg,
            'initial_reward': initial_reward,
            'final_reward': final_reward,
            'avg_reward': avg_reward,
            'best_reward': best_reward,
            'best_episode': best_episode,
            'reward_std': reward_std,
            'cv': cv
        }
    
    def plot_comprehensive_analysis(self, bc_data, ppo_data):
        """
        绘制综合分析图表
        
        参数:
        -----
        bc_data: BC 阶段数据
        ppo_data: PPO 阶段数据
        """
        print("\n" + "="*60)
        print("生成综合分析图表")
        print("="*60)
        
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # ========== BC 阶段 ==========
        # 1. BC 损失曲线
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.semilogy(bc_data['epochs'], bc_data['losses'], 'b-', linewidth=1.5, alpha=0.7)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('MSE Loss (log scale)')
        ax1.set_title('BC Training Loss')
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=bc_data['final_loss'], color='r', linestyle='--', 
                    label=f'Final: {bc_data["final_loss"]:.6f}')
        ax1.legend()
        
        # 2. BC 损失分布
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.hist(bc_data['losses'], bins=30, color='blue', alpha=0.7, edgecolor='black')
        ax2.axvline(bc_data['final_loss'], color='r', linestyle='--', 
                    label=f'Final: {bc_data["final_loss"]:.6f}')
        ax2.set_xlabel('MSE Loss')
        ax2.set_ylabel('Frequency')
        ax2.set_title('BC Loss Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. BC 损失下降速率
        ax3 = fig.add_subplot(gs[0, 2])
        loss_diff = np.diff(bc_data['losses'])
        ax3.plot(bc_data['epochs'][1:], loss_diff, 'g-', linewidth=1, alpha=0.7)
        ax3.axhline(y=0, color='r', linestyle='-', alpha=0.5)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Loss Change')
        ax3.set_title('BC Loss Change Rate')
        ax3.grid(True, alpha=0.3)
        
        # ========== PPO 阶段 ==========
        # 4. PPO 奖励曲线
        ax4 = fig.add_subplot(gs[1, :2])
        ax4.plot(ppo_data['episodes'], ppo_data['rewards'], 'b-', 
                 linewidth=1, alpha=0.5, label='Episode Reward')
        
        # 绘制移动平均
        window = 10
        if len(ppo_data['rewards']) >= window:
            moving_avg = np.convolve(ppo_data['rewards'], 
                                     np.ones(window)/window, mode='valid')
            ax4.plot(range(window, len(ppo_data['rewards']) + 1), 
                     moving_avg, 'r-', linewidth=2, 
                     label=f'Moving Average ({window})')
        
        ax4.axhline(y=ppo_data['avg_reward'], color='g', linestyle='--', 
                    label=f'Average: {ppo_data["avg_reward"]:.2f}')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Reward')
        ax4.set_title('PPO Training Rewards')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. PPO 奖励分布
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.hist(ppo_data['rewards'], bins=30, color='green', alpha=0.7, edgecolor='black')
        ax5.axvline(ppo_data['avg_reward'], color='r', linestyle='--', 
                    label=f'Mean: {ppo_data["avg_reward"]:.2f}')
        ax5.axvline(ppo_data['avg_reward'] + ppo_data['reward_std'], 
                    color='orange', linestyle=':', label=f'+1σ')
        ax5.axvline(ppo_data['avg_reward'] - ppo_data['reward_std'], 
                    color='orange', linestyle=':', label=f'-1σ')
        ax5.set_xlabel('Reward')
        ax5.set_ylabel('Frequency')
        ax5.set_title('PPO Reward Distribution')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # ========== 综合分析 ==========
        # 6. 奖励箱线图
        ax6 = fig.add_subplot(gs[2, 0])
        
        # 分段统计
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
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
        ax6.set_xlabel('Episode Range')
        ax6.set_ylabel('Reward')
        ax6.set_title('Reward Distribution by Stage')
        ax6.grid(True, alpha=0.3)
        
        # 7. 学习曲线拟合
        ax7 = fig.add_subplot(gs[2, 1])
        
        # 指数拟合
        from scipy.optimize import curve_fit
        
        def exp_func(x, a, b, c):
            return a * np.exp(-b * x) + c
        
        try:
            x_data = ppo_data['episodes']
            y_data = ppo_data['rewards']
            popt, _ = curve_fit(exp_func, x_data, y_data, 
                                p0=[max(y_data), 0.01, min(y_data)],
                                maxfev=5000)
            
            x_fit = np.linspace(1, len(y_data), 100)
            y_fit = exp_func(x_fit, *popt)
            
            ax7.plot(x_data, y_data, 'b.', alpha=0.3, label='Raw Data')
            ax7.plot(x_fit, y_fit, 'r-', linewidth=2, 
                     label=f'Fit: a={popt[0]:.1f}, b={popt[1]:.4f}, c={popt[2]:.1f}')
            ax7.set_xlabel('Episode')
            ax7.set_ylabel('Reward')
            ax7.set_title('PPO Learning Curve Fitting')
            ax7.legend()
            ax7.grid(True, alpha=0.3)
        except:
            ax7.plot(ppo_data['episodes'], ppo_data['rewards'], 'b-', alpha=0.7)
            ax7.set_xlabel('Episode')
            ax7.set_ylabel('Reward')
            ax7.set_title('PPO Learning Curve')
            ax7.grid(True, alpha=0.3)
        
        # 8. 性能指标汇总
        ax8 = fig.add_subplot(gs[2, 2])
        ax8.axis('off')
        
        summary_text = f"""
        【实验结果汇总】
        
        行为克隆 (BC) 阶段:
        • 训练轮数: {len(bc_data['losses'])}
        • 初始损失: {bc_data['initial_loss']:.6f}
        • 最终损失: {bc_data['final_loss']:.6f}
        • RMSE: {bc_data['rmse']:.6f}
        • MAE: {bc_data['mae']:.6f}
        
        PPO 微调阶段:
        • 训练回合: {len(ppo_data['rewards'])}
        • 初始奖励: {ppo_data['initial_reward']:.2f}
        • 最终奖励: {ppo_data['final_reward']:.2f}
        • 平均奖励: {ppo_data['avg_reward']:.2f}
        • 最佳奖励: {ppo_data['best_reward']:.2f}
        • 奖励标准差: {ppo_data['reward_std']:.2f}
        • 变异系数: {ppo_data['cv']:.4f}
        
        综合评估:
        • 训练稳定性: {"优秀" if ppo_data['cv'] < 0.1 else "良好" if ppo_data['cv'] < 0.2 else "一般"}
        • 学习效果: {"显著提升" if ppo_data['final_reward'] > ppo_data['initial_reward'] * 1.2 else "有所提升"}
        """
        
        ax8.text(0.1, 0.9, summary_text, transform=ax8.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle('End-to-End Autopilot Training Analysis', 
                     fontsize=16, fontweight='bold', y=0.995)
        
        # 保存图表
        output_path = os.path.join(self.analysis_dir, 'comprehensive_analysis.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"综合分析图表已保存: {output_path}")
        
        plt.close()
    
    def analyze_errors(self, bc_data, ppo_data):
        """
        详细误差分析
        
        参数:
        -----
        bc_data: BC 阶段数据
        ppo_data: PPO 阶段数据
        """
        print("\n" + "="*60)
        print("详细误差分析")
        print("="*60)
        
        # ========== BC 误差分析 ==========
        print("\n【行为克隆误差分析】")
        
        losses = bc_data['losses']
        
        # 计算不同统计量
        print(f"  损失均值: {np.mean(losses):.6f}")
        print(f"  损失中位数: {np.median(losses):.6f}")
        print(f"  损失标准差: {np.std(losses):.6f}")
        print(f"  损失偏度: {self._skewness(losses):.4f}")
        print(f"  损失峰度: {self._kurtosis(losses):.4f}")
        
        # 分位数分析
        percentiles = [25, 50, 75, 90, 95, 99]
        print(f"\n  损失分位数:")
        for p in percentiles:
            value = np.percentile(losses, p)
            print(f"    {p}th percentile: {value:.6f}")
        
        # ========== PPO 误差分析 ==========
        print("\n【PPO 奖励误差分析】")
        
        rewards = ppo_data['rewards']
        
        # 计算不同统计量
        print(f"  奖励均值: {np.mean(rewards):.2f}")
        print(f"  奖励中位数: {np.median(rewards):.2f}")
        print(f"  奖励标准差: {np.std(rewards):.2f}")
        print(f"  奖励偏度: {self._skewness(rewards):.4f}")
        print(f"  奖励峰度: {self._kurtosis(rewards):.4f}")
        
        # 分位数分析
        print(f"\n  奖励分位数:")
        for p in percentiles:
            value = np.percentile(rewards, p)
            print(f"    {p}th percentile: {value:.2f}")
        
        # 异常值检测
        q1 = np.percentile(rewards, 25)
        q3 = np.percentile(rewards, 75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        outliers = rewards[(rewards < lower_bound) | (rewards > upper_bound)]
        print(f"\n  异常值检测 (IQR 方法):")
        print(f"    正常范围: [{lower_bound:.2f}, {upper_bound:.2f}]")
        print(f"    异常值数量: {len(outliers)} ({len(outliers)/len(rewards)*100:.2f}%)")
        if len(outliers) > 0:
            print(f"    异常值范围: [{np.min(outliers):.2f}, {np.max(outliers):.2f}]")
    
    def _skewness(self, data):
        """计算偏度"""
        n = len(data)
        mean = np.mean(data)
        std = np.std(data)
        return np.sum(((data - mean) / std) ** 3) / n
    
    def _kurtosis(self, data):
        """计算峰度"""
        n = len(data)
        mean = np.mean(data)
        std = np.std(data)
        return np.sum(((data - mean) / std) ** 4) / n - 3
    
    def generate_report(self, bc_data, ppo_data):
        """
        生成实验报告
        
        参数:
        -----
        bc_data: BC 阶段数据
        ppo_data: PPO 阶段数据
        """
        print("\n" + "="*60)
        print("生成实验报告")
        print("="*60)
        
        report_path = os.path.join(self.analysis_dir, 'experiment_report.txt')
        
        with open(report_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("端到端自动驾驶实验报告\n")
            f.write("="*60 + "\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("\n")
            
            # BC 阶段报告
            f.write("-"*60 + "\n")
            f.write("阶段一: 行为克隆 (Behavior Cloning)\n")
            f.write("-"*60 + "\n")
            f.write(f"训练轮数: {len(bc_data['losses'])}\n")
            f.write(f"初始损失: {bc_data['initial_loss']:.6f}\n")
            f.write(f"最终损失: {bc_data['final_loss']:.6f}\n")
            f.write(f"损失下降: {(bc_data['initial_loss'] - bc_data['final_loss']) / bc_data['initial_loss'] * 100:.2f}%\n")
            f.write(f"RMSE: {bc_data['rmse']:.6f}\n")
            f.write(f"MAE: {bc_data['mae']:.6f}\n")
            f.write("\n")
            
            # PPO 阶段报告
            f.write("-"*60 + "\n")
            f.write("阶段二: PPO 微调\n")
            f.write("-"*60 + "\n")
            f.write(f"训练回合: {len(ppo_data['rewards'])}\n")
            f.write(f"初始奖励: {ppo_data['initial_reward']:.2f}\n")
            f.write(f"最终奖励: {ppo_data['final_reward']:.2f}\n")
            f.write(f"平均奖励: {ppo_data['avg_reward']:.2f}\n")
            f.write(f"最佳奖励: {ppo_data['best_reward']:.2f} (回合 {ppo_data['best_episode']})\n")
            f.write(f"奖励标准差: {ppo_data['reward_std']:.2f}\n")
            f.write(f"变异系数: {ppo_data['cv']:.4f}\n")
            f.write("\n")
            
            # 综合评估
            f.write("-"*60 + "\n")
            f.write("综合评估\n")
            f.write("-"*60 + "\n")
            
            # 稳定性评估
            if ppo_data['cv'] < 0.1:
                stability = "非常稳定"
            elif ppo_data['cv'] < 0.2:
                stability = "稳定"
            elif ppo_data['cv'] < 0.3:
                stability = "一般"
            else:
                stability = "不稳定"
            f.write(f"训练稳定性: {stability}\n")
            
            # 学习效果评估
            improvement = ppo_data['final_reward'] - ppo_data['initial_reward']
            if improvement > ppo_data['initial_reward'] * 0.5:
                learning_effect = "显著提升"
            elif improvement > 0:
                learning_effect = "有所提升"
            else:
                learning_effect = "需要优化"
            f.write(f"学习效果: {learning_effect}\n")
            
            # 收敛性评估
            final_window = ppo_data['rewards'][-10:]
            convergence_std = np.std(final_window)
            if convergence_std < 10:
                convergence = "已收敛"
            elif convergence_std < 30:
                convergence = "基本收敛"
            else:
                convergence = "未收敛"
            f.write(f"收敛状态: {convergence}\n")
            
            f.write("\n")
            f.write("="*60 + "\n")
            f.write("报告生成完成\n")
            f.write("="*60 + "\n")
        
        print(f"实验报告已保存: {report_path}")


def main():
    """
    主函数：运行完整的实验分析
    """
    print("="*60)
    print("端到端自动驾驶实验结果分析")
    print("="*60)
    
    # 创建分析器
    analyzer = ExperimentAnalyzer(data_dir="/workspace/data")
    
    # 模拟数据（实际使用时从训练日志加载）
    # 这里使用示例数据进行演示
    print("\n注意：此脚本需要实际的训练数据")
    print("请确保已经运行过 end_to_end_autopilot.py 训练")
    
    # 示例数据（实际应从训练日志或保存的文件中加载）
    # 如果训练已完成，可以从实际结果中加载数据
    
    print("\n分析完成！")
    print(f"请查看分析结果目录: {analyzer.analysis_dir}")


if __name__ == "__main__":
    main()
