import random
import numpy as np

# Bus Route Management using Genetic Algorithm (GA)
# Objective: Find the optimal sequence of bus stops to minimize total route distance/time.

NUM_STOPS = 10
POP_SIZE = 50
GENERATIONS = 200
MUTATION_RATE = 0.15

# Generate random 2D coordinates for bus stops (Depot is stop 0)
np.random.seed(42)
stops_coords = np.random.rand(NUM_STOPS, 2) * 100

def calculate_distance(route):
    dist = 0.0
    for i in range(len(route)):
        from_stop = stops_coords[route[i]]
        to_stop = stops_coords[route[(i + 1) % len(route)]]
        dist += np.linalg.norm(from_stop - to_stop)
    return dist

def create_individual():
    route = list(range(1, NUM_STOPS))
    random.shuffle(route)
    return [0] + route  # Always start at Depot (0)

def order_crossover(parent1, parent2):
    size = len(parent1)
    start, end = sorted(random.sample(range(1, size), 2))
    child = [None] * size
    child[0] = 0
    child[start:end] = parent1[start:end]
    
    p2_items = [item for item in parent2[1:] if item not in child]
    idx = 0
    for i in range(1, size):
        if child[i] is None:
            child[i] = p2_items[idx]
            idx += 1
    return child

def mutate(route):
    if random.random() < MUTATION_RATE:
        i, j = random.sample(range(1, len(route)), 2)
        route[i], route[j] = route[j], route[i]
    return route

def run_ga():
    population = [create_individual() for _ in range(POP_SIZE)]
    best_route = None
    best_dist = float('inf')

    for gen in range(GENERATIONS):
        population.sort(key=calculate_distance)
        current_best_dist = calculate_distance(population[0])
        if current_best_dist < best_dist:
            best_dist = current_best_dist
            best_route = population[0][:]

        # Elitism: keep top 20%
        next_gen = population[:POP_SIZE // 5]
        while len(next_gen) < POP_SIZE:
            p1, p2 = random.sample(population[:POP_SIZE // 2], 2)
            child = order_crossover(p1, p2)
            child = mutate(child)
            next_gen.append(child)
        population = next_gen

        if (gen + 1) % 50 == 0:
            print(f"Generation {gen + 1}: Best Distance = {best_dist:.2f}")

    print("\nOptimal Bus Route (Stop IDs):", best_route + [0])
    print(f"Minimum Total Route Distance: {best_dist:.2f} km")

if __name__ == "__main__":
    run_ga()
