import numpy as np

# Bus Route Management using Ant Colony Optimization (ACO)
# Objective: Construct shortest closed bus route visiting all city stops.

NUM_STOPS = 10
NUM_ANTS = 20
ITERATIONS = 100
ALPHA = 1.0      # Pheromone importance
BETA = 2.5       # Heuristic (1/distance) importance
EVAPORATION = 0.5
Q = 100.0

np.random.seed(42)
coords = np.random.rand(NUM_STOPS, 2) * 100
dist_matrix = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
np.fill_diagonal(dist_matrix, np.inf)

pheromones = np.ones((NUM_STOPS, NUM_STOPS))

def route_length(route):
    return sum(dist_matrix[route[i], route[(i + 1) % NUM_STOPS]] for i in range(NUM_STOPS))

def run_aco():
    global pheromones
    best_route = None
    best_dist = float('inf')

    for it in range(ITERATIONS):
        all_routes = []
        for _ in range(NUM_ANTS):
            visited = [0]  # Start at main depot
            while len(visited) < NUM_STOPS:
                curr = visited[-1]
                unvisited = [s for s in range(NUM_STOPS) if s not in visited]
                tau = np.array([pheromones[curr, s] ** ALPHA for s in unvisited])
                eta = np.array([(1.0 / dist_matrix[curr, s]) ** BETA for s in unvisited])
                probs = (tau * eta) / np.sum(tau * eta)
                next_stop = np.random.choice(unvisited, p=probs)
                visited.append(next_stop)

            length = route_length(visited)
            all_routes.append((visited, length))
            if length < best_dist:
                best_dist = length
                best_route = visited[:]

        # Pheromone evaporation and deposit
        pheromones *= (1.0 - EVAPORATION)
        for route, length in all_routes:
            deposit = Q / length
            for i in range(NUM_STOPS):
                u, v = route[i], route[(i + 1) % NUM_STOPS]
                pheromones[u, v] += deposit
                pheromones[v, u] += deposit

        if (it + 1) % 25 == 0:
            print(f"Iteration {it + 1}: Best Route Distance = {best_dist:.2f}")

    print("\nOptimal Bus Route (ACO):", best_route + [0])
    print(f"Minimum Total Distance: {best_dist:.2f} km")

if __name__ == "__main__":
    run_aco()
