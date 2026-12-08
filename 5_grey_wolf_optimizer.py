import numpy as np

# Solar Microgrid Battery Sizing & Dispatch Optimization using Grey Wolf Optimizer (GWO)
# Objective: Minimize grid import cost and battery degradation across 24 hours.

NUM_WOLVES = 30
ITERATIONS = 150
DIM = 24  # 24 hourly battery charge/discharge power setpoints (kW)

np.random.seed(42)
load_profile = np.array([15, 14, 13, 13, 14, 18, 25, 32, 35, 30, 28, 27, 26, 28, 30, 34, 42, 48, 50, 45, 38, 30, 22, 18])
solar_profile = np.array([0, 0, 0, 0, 0, 2, 8, 18, 28, 36, 42, 45, 44, 40, 32, 22, 10, 2, 0, 0, 0, 0, 0, 0])
grid_tariff = np.array([0.10]*7 + [0.18]*10 + [0.30]*5 + [0.12]*2)  # $/kWh

def objective(battery_power):
    # battery_power > 0 means discharging; < 0 means charging
    soc = 50.0  # Initial State of Charge (kWh)
    total_cost = 0.0
    penalty = 0.0

    for h in range(DIM):
        soc -= battery_power[h]
        if soc < 10.0:
            penalty += (10.0 - soc) * 50.0
        elif soc > 100.0:
            penalty += (soc - 100.0) * 50.0

        net_grid = max(0.0, load_profile[h] - solar_profile[h] - battery_power[h])
        total_cost += net_grid * grid_tariff[h] + 0.02 * abs(battery_power[h])

    return total_cost + penalty

def run_gwo():
    lb, ub = -15.0, 15.0
    wolves = np.random.uniform(lb, ub, (NUM_WOLVES, DIM))

    alpha_pos = np.zeros(DIM)
    alpha_score = float('inf')
    beta_pos = np.zeros(DIM)
    beta_score = float('inf')
    delta_pos = np.zeros(DIM)
    delta_score = float('inf')

    for it in range(ITERATIONS):
        for i in range(NUM_WOLVES):
            wolves[i] = np.clip(wolves[i], lb, ub)
            fit = objective(wolves[i])
            if fit < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fit, wolves[i].copy()
            elif fit < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fit, wolves[i].copy()
            elif fit < delta_score:
                delta_score, delta_pos = fit, wolves[i].copy()

        a = 2.0 - it * (2.0 / ITERATIONS)
        for i in range(NUM_WOLVES):
            for d in range(DIM):
                r1, r2 = np.random.rand(), np.random.rand()
                A1, C1 = 2 * a * r1 - a, 2 * r2
                X1 = alpha_pos[d] - A1 * abs(C1 * alpha_pos[d] - wolves[i, d])

                r1, r2 = np.random.rand(), np.random.rand()
                A2, C2 = 2 * a * r1 - a, 2 * r2
                X2 = beta_pos[d] - A2 * abs(C2 * beta_pos[d] - wolves[i, d])

                r1, r2 = np.random.rand(), np.random.rand()
                A3, C3 = 2 * a * r1 - a, 2 * r2
                X3 = delta_pos[d] - A3 * abs(C3 * delta_pos[d] - wolves[i, d])

                wolves[i, d] = (X1 + X2 + X3) / 3.0

        if (it + 1) % 30 == 0:
            print(f"Iteration {it + 1}: Best Daily Cost = ${alpha_score:.2f}")

    print("\nOptimal 24h Battery Dispatch (kW):", np.round(alpha_pos, 2))
    print(f"Minimum Daily Microgrid Operating Cost: ${alpha_score:.2f}")

if __name__ == "__main__":
    run_gwo()
