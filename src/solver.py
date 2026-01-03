import numpy as np
from src.config import Config


def solve_inner_minimization(V, p_nominal, radius):
    """
    Efficient O(S log S) solver for the inner minimization problem.
    """
    if radius <= 1e-6: return np.dot(p_nominal, V)
    sorted_indices = np.argsort(V)
    p_robust = p_nominal.copy()
    budget = radius / 2.0

    # Greedy mass shifting from high-value states
    for i in range(len(V) - 1, -1, -1):
        idx = sorted_indices[i]
        move_amount = min(budget, p_robust[idx])
        p_robust[idx] -= move_amount
        budget -= move_amount
        if budget <= 1e-9: break

    # Dump mass to the worst state
    total_removed = (radius / 2.0) - budget
    p_robust[sorted_indices[0]] += total_removed
    return np.dot(p_robust, V)


def value_iteration(env, mode='standard', static_radius=0.1, dynamic_C=0.5, max_iter=200):
    V = np.zeros(env.n_states)
    errors = []

    if mode == 'dynamic':
        radii = dynamic_C / np.sqrt(env.visit_counts)
        radii = np.clip(radii, 0, 2.0)
    elif mode == 'static':
        radii = np.full(env.n_states, static_radius)
    else:
        radii = np.zeros(env.n_states)

    for k in range(max_iter):
        V_prev = V.copy()
        delta = 0
        for s in range(env.n_states):
            Q_values = []
            for a in range(env.n_actions):
                if s + a > env.S_max:
                    Q_values.append(-np.inf)
                    continue

                if mode == 'standard':
                    expected_v = np.dot(env.P[s, a], V_prev)
                else:
                    expected_v = solve_inner_minimization(V_prev, env.P[s, a], radii[s])

                Q_values.append(env.R[s, a] + Config.GAMMA * expected_v)
            V[s] = np.max(Q_values)
            delta = max(delta, np.abs(V[s] - V_prev[s]))
        errors.append(delta)
        if delta < 1e-4: break
    return V, errors, radii


def get_robust_policy(env, V, mode='standard', static_radius=0.1, dynamic_C=0.5, visit_counts=None):
    policy = np.zeros(env.n_states, dtype=int)

    if mode == 'dynamic':
        if visit_counts is None: raise ValueError("Dynamic mode requires visit_counts")
        radii = dynamic_C / np.sqrt(visit_counts)
        radii = np.clip(radii, 0, 2.0)
    elif mode == 'static':
        radii = np.full(env.n_states, static_radius)
    else:
        radii = np.zeros(env.n_states)

    for s in range(env.n_states):
        q_values = []
        for a in range(env.n_actions):
            if s + a > env.S_max:
                q_values.append(-np.inf)
                continue

            if mode == 'standard':
                expected_v = np.dot(env.P[s, a], V)
            else:
                expected_v = solve_inner_minimization(V, env.P[s, a], radii[s])

            q_values.append(env.R[s, a] + Config.GAMMA * expected_v)
        policy[s] = np.argmax(q_values)
    return policy


def evaluate_policy(env, policy):
    V = np.zeros(env.n_states)
    for _ in range(500):
        for s in range(env.n_states):
            a = policy[s]
            V[s] = env.R[s, a] + Config.GAMMA * np.dot(env.P[s, a], V)
    return np.mean(V) * (1 - Config.GAMMA)