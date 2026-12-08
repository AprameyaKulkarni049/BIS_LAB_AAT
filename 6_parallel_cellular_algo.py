import numpy as np

# Job Shop / Cloud Task Scheduling using Parallel Cellular Algorithm (PCA)
# Objective: Assign 20 compute tasks across 5 virtual machines on a 2D cellular grid to minimize makespan.

GRID_ROWS, GRID_COLS = 6, 6
NUM_TASKS = 20
NUM_VMS = 5
GENERATIONS = 100

np.random.seed(42)
task_durations = np.random.uniform(5, 30, NUM_TASKS)

def makespan(assignment):
    vm_loads = np.zeros(NUM_VMS)
    for task_idx, vm_idx in enumerate(assignment):
        vm_loads[vm_idx] += task_durations[task_idx]
    return np.max(vm_loads)

def get_neighbors(r, c):
    # Von Neumann neighborhood (wrap-around torus grid)
    return [
        ((r - 1) % GRID_ROWS, c),
        ((r + 1) % GRID_ROWS, c),
        (r, (c - 1) % GRID_COLS),
        (r, (c + 1) % GRID_COLS),
    ]

def run_pca():
    # Initialize 2D grid of candidate task-to-VM schedules
    grid = np.random.randint(0, NUM_VMS, (GRID_ROWS, GRID_COLS, NUM_TASKS))
    fitness_grid = np.array([[makespan(grid[r, c]) for c in range(GRID_COLS)] for r in range(GRID_ROWS)])

    for gen in range(GENERATIONS):
        new_grid = grid.copy()
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                neighbors = get_neighbors(r, c)
                best_nr, best_nc = min(neighbors, key=lambda pos: fitness_grid[pos[0], pos[1]])

                # Uniform crossover with best local neighbor
                mask = np.random.rand(NUM_TASKS) < 0.5
                candidate = np.where(mask, grid[r, c], grid[best_nr, best_nc])

                # Small mutation
                if np.random.rand() < 0.2:
                    t_idx = np.random.randint(0, NUM_TASKS)
                    candidate[t_idx] = np.random.randint(0, NUM_VMS)

                if makespan(candidate) < fitness_grid[r, c]:
                    new_grid[r, c] = candidate

        grid = new_grid
        fitness_grid = np.array([[makespan(grid[r, c]) for c in range(GRID_COLS)] for r in range(GRID_ROWS)])

        if (gen + 1) % 25 == 0:
            print(f"Generation {gen + 1}: Best Grid Makespan = {np.min(fitness_grid):.2f}s")

    best_idx = np.unravel_index(np.argmin(fitness_grid), fitness_grid.shape)
    best_schedule = grid[best_idx]
    print("\nBest Task-to-VM Assignment:", best_schedule)
    print(f"Minimum Cloud Makespan: {np.min(fitness_grid):.2f} seconds")

if __name__ == "__main__":
    run_pca()
