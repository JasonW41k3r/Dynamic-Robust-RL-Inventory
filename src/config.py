import numpy as np
import os


class Config:
    # --- 基础环境参数 ---
    S_MAX = 50  # 最大库存
    UNIT_COST = 4.0  # 进货成本
    HOLDING_COST_STD = 1.0  # 基础持有成本
    PENALTY_COST = 10.0  # 缺货惩罚
    PRICE = 10.0  # 售价
    LAMBDA_TRAIN = 5.0  # 训练时的名义需求

    # --- 算法超参数 ---
    GAMMA = 0.95  # 折扣因子
    BEST_C = 0.8  # 选用的最佳 Robustness Scaling (alpha)
    STATIC_RADIUS = 1.5  # Static Robust Baseline 半径

    # --- 实验设置 ---
    LAMBDA_TEST_RANGE = np.linspace(3.0, 9.0, 19)

    # --- 敏感性分析设置 ---
    HOLDING_COST_SENS = 2.0
    LAMBDA_SENS_TEST = 7.0
    C_RANGE = np.arange(0.0, 5.2, 0.2)

    # --- 系统设置 ---
    SAVE_DIR = "experiment_data"
    FIG_DIR = "figures"
    SEED = 42

    @classmethod
    def makedirs(cls):
        os.makedirs(cls.SAVE_DIR, exist_ok=True)
        os.makedirs(cls.FIG_DIR, exist_ok=True)