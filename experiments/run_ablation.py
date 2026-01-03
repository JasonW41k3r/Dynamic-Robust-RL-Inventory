import sys
import os
import numpy as np
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.env import InventoryEnv
from src.solver import value_iteration, get_robust_policy, evaluate_policy


def run_ablation_study():
    """
    运行 Section 4.3 的消融实验：
    探究鲁棒性系数 alpha (C) 对 Nominal 和 Surge 环境性能的影响。
    """
    print("\n=== Running Experiment 3: Ablation Study on Robustness Alpha ===")

    # 1. 初始化环境
    # 训练环境 (用于获取 visit_counts)
    train_env = InventoryEnv(Config, demand_lambda=Config.LAMBDA_TRAIN)
    train_env.simulate_data_collection(seed=Config.SEED)

    # 测试环境 A: Nominal (训练分布内, lambda=5)
    env_nominal = InventoryEnv(Config, demand_lambda=5.0)
    # 测试环境 B: Severe Surge (极端分布外, lambda=9)
    env_stress = InventoryEnv(Config, demand_lambda=9.0)

    # 2. 定义 alpha (C) 的扫描范围
    # 0.0 代表标准 RL，2.0 代表极度保守
    alpha_values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0]

    res_nominal = []
    res_stress = []

    print(f"{'Alpha':<10} | {'Nominal(5.0)':<15} | {'Stress(9.0)':<15}")
    print("-" * 45)

    start_time = time.time()

    for alpha in alpha_values:
        # A. 训练
        # 如果 alpha=0，为了数值稳定通常视为 standard 模式，或者传入 dynamic_C=0
        mode = 'standard' if alpha == 0.0 else 'dynamic'

        # value_iteration
        V, _, _ = value_iteration(train_env, mode='dynamic', dynamic_C=alpha)

        # B. 提取策略 (必须传入 visit_counts 以计算半径)
        policy = get_robust_policy(train_env, V, mode='dynamic',
                                   dynamic_C=alpha,
                                   visit_counts=train_env.visit_counts)

        # C. 评估
        score_nom = evaluate_policy(env_nominal, policy)
        score_str = evaluate_policy(env_stress, policy)

        res_nominal.append(score_nom)
        res_stress.append(score_str)

        print(f"{alpha:<10.1f} | {score_nom:<15.2f} | {score_str:<15.2f}")

    # 3. 保存数据
    os.makedirs(Config.SAVE_DIR, exist_ok=True)
    save_path = os.path.join(Config.SAVE_DIR, "exp3_ablation_data.npz")

    np.savez(save_path,
             alpha_values=alpha_values,
             res_nominal=res_nominal,
             res_stress=res_stress)

    print(f"\n[Done] Ablation data saved to: {save_path}")
    print(f"Total time: {time.time() - start_time:.2f}s")


if __name__ == "__main__":
    run_ablation_study()