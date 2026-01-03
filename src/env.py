import numpy as np
from scipy.stats import poisson

class InventoryEnv:
    def __init__(self, config, demand_lambda, holding_cost_override=None):
        self.S_max = config.S_MAX
        self.n_states = config.S_MAX + 1
        self.n_actions = config.S_MAX + 1
        self.unit_cost = config.UNIT_COST
        self.h = holding_cost_override if holding_cost_override is not None else config.HOLDING_COST_STD
        self.p = config.PENALTY_COST
        self.price = config.PRICE
        self.lam = demand_lambda

        self.P = np.zeros((self.n_states, self.n_actions, self.n_states))
        self.R = np.zeros((self.n_states, self.n_actions))
        self._build_model()
        self.visit_counts = np.ones(self.n_states)

    def _build_model(self):
        self.P.fill(0)
        self.R.fill(0)
        max_demand = int(poisson.ppf(0.999, self.lam))
        demand_probs = [poisson.pmf(d, self.lam) for d in range(max_demand + 1)]

        for s in range(self.n_states):
            for a in range(self.n_actions):
                if s + a > self.S_max: continue
                expected_reward = -self.unit_cost * a
                total_prob = 0
                for d, d_prob in enumerate(demand_probs):
                    sold = min(s + a, d)
                    next_s = max(0, s + a - d)
                    self.P[s, a, next_s] += d_prob
                    total_prob += d_prob
                    r = (self.price * sold) - (self.h * next_s) - (self.p * max(0, d - (s + a)))
                    expected_reward += r * d_prob
                if total_prob > 0: self.P[s, a, :] /= total_prob
                self.R[s, a] = expected_reward

    def simulate_data_collection(self, seed=42, steps=10000):
        np.random.seed(seed)
        s = 10
        self.visit_counts = np.ones(self.n_states)
        for _ in range(steps):
            self.visit_counts[s] += 1
            a = 30 - s if s < 10 else 0
            demand = poisson.rvs(self.lam)
            s = max(0, min(self.S_max, s + a - demand))