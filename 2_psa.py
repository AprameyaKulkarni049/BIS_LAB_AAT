import numpy as np

# Power Supply Management (Economic Load Dispatch) using Particle Swarm Optimization (PSO)
# Objective: Minimize total fuel generation cost across 3 power generators while meeting load demand.

# Generator parameters: Cost_i(P_i) = a_i * P_i^2 + b_i * P_i + c_i
a = np.array([0.008, 0.009, 0.007])
b = np.array([7.0, 6.3, 6.8])
c = np.array([200.0, 180.0, 140.0])

P_min = np.array([10.0, 10.0, 10.0])
P_max = np.array([85.0, 80.0, 70.0])
TOTAL_DEMAND = 150.0  # MW

NUM_PARTICLES = 40
ITERATIONS = 150
W = 0.7      # Inertia weight
C1 = 1.5     # Cognitive parameter
C2 = 1.5     # Social parameter

def fitness(power_alloc):
    # Fuel cost + penalty for violating demand balance
    cost = np.sum(a * (power_alloc ** 2) + b * power_alloc + c)
    mismatch = abs(np.sum(power_alloc) - TOTAL_DEMAND)
    penalty = 1000.0 * (mismatch ** 2)
    return cost + penalty

def run_pso():
    np.random.seed(42)
    positions = np.random.uniform(P_min, P_max, (NUM_PARTICLES, 3))
    velocities = np.zeros((NUM_PARTICLES, 3))

    pbest_pos = positions.copy()
    pbest_val = np.array([fitness(p) for p in positions])

    gbest_idx = np.argmin(pbest_val)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]

    for it in range(ITERATIONS):
        for i in range(NUM_PARTICLES):
            r1, r2 = np.random.rand(3), np.random.rand(3)
            velocities[i] = (
                W * velocities[i]
                + C1 * r1 * (pbest_pos[i] - positions[i])
                + C2 * r2 * (gbest_pos - positions[i])
            )
            positions[i] = np.clip(positions[i] + velocities[i], P_min, P_max)

            val = fitness(positions[i])
            if val < pbest_val[i]:
                pbest_val[i] = val
                pbest_pos[i] = positions[i].copy()
                if val < gbest_val:
                    gbest_val = val
                    gbest_pos = positions[i].copy()

        if (it + 1) % 30 == 0:
            print(f"Iteration {it + 1}: Best Objective = {gbest_val:.2f}")

    actual_cost = np.sum(a * (gbest_pos ** 2) + b * gbest_pos + c)
    print("\nOptimal Power Allocation (MW):", np.round(gbest_pos, 2))
    print(f"Total Power Generated: {np.sum(gbest_pos):.2f} MW (Target: {TOTAL_DEMAND} MW)")
    print(f"Minimum Generation Cost: ${actual_cost:.2f}/hr")

if __name__ == "__main__":
    run_pso()
