import math
import numpy as np

# Warehouse Location Optimization using Cuckoo Search (CS)
# Objective: Find optimal (x, y) coordinates for a central warehouse to minimize weighted transport distance to retail stores.

NUM_NESTS = 25
ITERATIONS = 150
PA = 0.25  # Discovery probability

np.random.seed(42)
stores = np.random.uniform(0, 100, (12, 2))
demands = np.random.uniform(10, 50, 12)

def objective(pos):
    # Weighted Euclidean distance from warehouse to all retail stores
    distances = np.linalg.norm(stores - pos, axis=1)
    return np.sum(distances * demands)

def levy_flight(beta=1.5):
    sigma = (
        math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2)))
    ) ** (1 / beta)
    u = np.random.normal(0, sigma, 2)
    v = np.random.normal(0, 1, 2)
    return u / (np.abs(v) ** (1 / beta))

def run_cuckoo_search():
    nests = np.random.uniform(0, 100, (NUM_NESTS, 2))
    fitness = np.array([objective(n) for n in nests])
    best_idx = np.argmin(fitness)
    best_nest = nests[best_idx].copy()
    best_fit = fitness[best_idx]

    for it in range(ITERATIONS):
        # Generate new solutions via Levy flights
        for i in range(NUM_NESTS):
            step = 0.05 * levy_flight() * (nests[i] - best_nest)
            new_nest = np.clip(nests[i] + step, 0, 100)
            new_fit = objective(new_nest)
            j = np.random.randint(0, NUM_NESTS)
            if new_fit < fitness[j]:
                nests[j] = new_nest
                fitness[j] = new_fit

        # Abandon a fraction (PA) of worse nests
        abandon = np.random.rand(NUM_NESTS, 2) < PA
        step_size = np.random.rand() * (nests[np.random.permutation(NUM_NESTS)] - nests[np.random.permutation(NUM_NESTS)])
        nests = np.clip(nests + abandon * step_size, 0, 100)
        fitness = np.array([objective(n) for n in nests])

        curr_best_idx = np.argmin(fitness)
        if fitness[curr_best_idx] < best_fit:
            best_fit = fitness[curr_best_idx]
            best_nest = nests[curr_best_idx].copy()

        if (it + 1) % 30 == 0:
            print(f"Iteration {it + 1}: Best Weighted Cost = {best_fit:.2f}")

    print(f"\nOptimal Warehouse Coordinates: ({best_nest[0]:.2f}, {best_nest[1]:.2f})")
    print(f"Minimum Transport Cost Index: {best_fit:.2f}")

if __name__ == "__main__":
    run_cuckoo_search()
