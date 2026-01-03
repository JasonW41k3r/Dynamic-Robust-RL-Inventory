import sys
import os
import numpy as np
import time


sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.env import InventoryEnv
from src.solver import value_iteration, get_robust_policy, evaluate_policy


def run_experiment_1():
    print("\n=== Running Experiment 1: Convergence Check ===")
    env = InventoryEnv(Config, demand_lambda=Config.LAMBDA_TRAIN)
    env.simulate_data_collection(seed=Config.SEED)

    t0 = time.time()
    V_std, err_std, _ = value_iteration(env, mode='standard')
    V_static, err_static, _ = value_iteration(env, mode='static', static_radius=Config.STATIC_RADIUS)
    V_dynamic, err_dynamic, r_dynamic = value_iteration(env, mode='dynamic', dynamic_C=Config.BEST_C)
    print(f"Training finished in {time.time() - t0:.2f}s")

    save_path = os.path.join(Config.SAVE_DIR, "exp1_convergence_data.npz")
    np.savez(save_path,
             err_std=err_std, err_static=err_static, err_dynamic=err_dynamic,
             V_std=V_std, V_static=V_static, V_dynamic=V_dynamic,
             visit_counts=env.visit_counts)
    print(f"Convergence data saved to {save_path}")


    print(f"  > Mean Value (Standard): {np.mean(V_std):.2f}")
    print(f"  > Mean Value (Dynamic):  {np.mean(V_dynamic):.2f}")

    return V_std, V_static, V_dynamic


def run_experiment_2(V_models):
    print("\n=== Running Experiment 2: Main Results (Robustness Test) ===")
    V_std, V_static, V_dynamic = V_models

    # 提取策略
    nominal_env = InventoryEnv(Config, demand_lambda=Config.LAMBDA_TRAIN)
    nominal_env.simulate_data_collection(seed=Config.SEED)  # Need counts for policy extraction

    pi_std = get_robust_policy(nominal_env, V_std, mode='standard')
    pi_static = get_robust_policy(nominal_env, V_static, mode='static', static_radius=Config.STATIC_RADIUS)
    pi_dynamic = get_robust_policy(nominal_env, V_dynamic, mode='dynamic', dynamic_C=Config.BEST_C,
                                   visit_counts=nominal_env.visit_counts)

    # 测试
    perf_std, perf_static, perf_dynamic = [], [], []
    test_env = InventoryEnv(Config, demand_lambda=5.0)


    for lam in Config.LAMBDA_TEST_RANGE:
        test_env.lam = lam
        test_env._build_model()
        perf_std.append(evaluate_policy(test_env, pi_std))
        perf_static.append(evaluate_policy(test_env, pi_static))
        perf_dynamic.append(evaluate_policy(test_env, pi_dynamic))

    save_path = os.path.join(Config.SAVE_DIR, "exp2_robustness_data.npz")
    np.savez(save_path, lambdas=Config.LAMBDA_TEST_RANGE,
             perf_std=perf_std, perf_static=perf_static, perf_dynamic=perf_dynamic)
    print(f"Full data saved to {save_path}")


    print("\n" + "=" * 60)
    print("REPRODUCTION REPORT: Main Results (Table 1)")
    print("=" * 60)
    print(f"{'Metric':<20} | {'Low(3.0)':<10} | {'Nom(5.0)':<10} | {'Mod(7.0)':<10} | {'Surge(9.0)':<10}")
    print("-" * 68)


    key_lambdas = [3.0, 5.0, 7.0, 9.0]
    indices = []
    for target in key_lambdas:

        idx = (np.abs(Config.LAMBDA_TEST_RANGE - target)).argmin()
        indices.append(idx)

    row_std = [perf_std[i] for i in indices]
    row_static = [perf_static[i] for i in indices]
    row_dynamic = [perf_dynamic[i] for i in indices]

    print(
        f"{'Standard RL':<20} | {row_std[0]:<10.1f} | {row_std[1]:<10.1f} | {row_std[2]:<10.1f} | {row_std[3]:<10.1f}")
    print(
        f"{'Static Robust':<20} | {row_static[0]:<10.1f} | {row_static[1]:<10.1f} | {row_static[2]:<10.1f} | {row_static[3]:<10.1f}")
    print(
        f"{'Dynamic (Ours)':<20} | {row_dynamic[0]:<10.1f} | {row_dynamic[1]:<10.1f} | {row_dynamic[2]:<10.1f} | {row_dynamic[3]:<10.1f}")


    std_surge = row_std[3]
    dyn_surge = row_dynamic[3]
    improvement = (dyn_surge - std_surge) / abs(std_surge) * 100

    print("-" * 68)
    print(f"Key Result Check (Lambda=9.0):")
    print(f"  > Standard: {std_surge:.1f}")
    print(f"  > Dynamic:  {dyn_surge:.1f}")
    print(f"  > Improvement: {improvement:+.1f}% (Expected: ~+32.2%)")
    print("=" * 60 + "\n")


def run_experiment_ablation():
    print("\n=== Running Experiment 3: Ablation Study ===")
    train_env = InventoryEnv(Config, demand_lambda=Config.LAMBDA_TRAIN)
    train_env.simulate_data_collection(seed=Config.SEED)

    env_nominal = InventoryEnv(Config, demand_lambda=5.0)
    env_stress = InventoryEnv(Config, demand_lambda=9.0)


    C_values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0]
    res_nominal, res_stress = [], []

    print("\n" + "=" * 50)
    print("REPRODUCTION REPORT: Ablation (Table 2)")
    print("=" * 50)
    print(f"{'Alpha (C)':<10} | {'Nominal(5.0)':<15} | {'Stress(9.0)':<15}")
    print("-" * 45)

    for c_val in C_values:
        mode = 'standard' if c_val == 0.0 else 'dynamic'
        V, _, _ = value_iteration(train_env, mode='dynamic', dynamic_C=c_val)
        policy = get_robust_policy(train_env, V, mode='dynamic', dynamic_C=c_val, visit_counts=train_env.visit_counts)

        score_nom = evaluate_policy(env_nominal, policy)
        score_str = evaluate_policy(env_stress, policy)

        res_nominal.append(score_nom)
        res_stress.append(score_str)
        marker = " <== Selected" if c_val == Config.BEST_C else ""
        print(f"{c_val:<10.1f} | {score_nom:<15.2f} | {score_str:<15.2f}{marker}")

    save_path = os.path.join(Config.SAVE_DIR, "exp3_ablation_data.npz")
    np.savez(save_path, C_values=C_values, res_nominal=res_nominal, res_stress=res_stress)
    print(f"\nAblation data saved to {save_path}")


if __name__ == "__main__":
    Config.makedirs()

    start_total = time.time()

    # Run pipeline
    V_models = run_experiment_1()
    run_experiment_2(V_models)
    run_experiment_ablation()

    print(f"\nAll experiments completed in {time.time() - start_total:.2f}s.")