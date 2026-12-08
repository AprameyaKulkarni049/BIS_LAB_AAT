import numpy as np

# Supply Chain Demand Forecasting (Symbolic Regression) using Gene Expression Optimization (GEO)
# Objective: Evolve a mathematical expression tree (linear gene encoding) to fit historical product demand.

np.random.seed(42)
# Synthetic features: x0 = marketing spend ($k), x1 = seasonal index
X = np.random.uniform(1, 10, (50, 2))
# True underlying demand formula: y = 3.5 * x0 + 2.0 * (x1 ** 2) + 5.0
y_true = 3.5 * X[:, 0] + 2.0 * (X[:, 1] ** 2) + 5.0

POP_SIZE = 60
GENERATIONS = 120
GENE_LENGTH = 9  # Head length 4, Tail length 5

FUNCTIONS = ['+', '-', '*']
TERMINALS = ['x0', 'x1', 'c1', 'c2']  # c1=2.0, c2=3.5

def random_gene():
    head = [np.random.choice(FUNCTIONS + TERMINALS) for _ in range(4)]
    tail = [np.random.choice(TERMINALS) for _ in range(5)]
    return head + tail

def evaluate_gene(gene, X_data):
    # Expression tree decoding (Karva notation)
    def eval_node(idx):
        symbol = gene[idx]
        if symbol == 'x0':
            return X_data[:, 0]
        elif symbol == 'x1':
            return X_data[:, 1]
        elif symbol == 'c1':
            return np.full(len(X_data), 2.0)
        elif symbol == 'c2':
            return np.full(len(X_data), 3.5)

        left_idx = 2 * idx + 1
        right_idx = 2 * idx + 2
        left_val = eval_node(left_idx) if left_idx < len(gene) else 1.0
        right_val = eval_node(right_idx) if right_idx < len(gene) else 1.0

        if symbol == '+':
            return left_val + right_val
        elif symbol == '-':
            return left_val - right_val
        elif symbol == '*':
            return left_val * right_val

    return eval_node(0)

def mse_fitness(gene):
    preds = evaluate_gene(gene, X)
    return np.mean((y_true - preds) ** 2)

def run_geo():
    population = [random_gene() for _ in range(POP_SIZE)]

    for gen in range(GENERATIONS):
        population.sort(key=mse_fitness)
        best_mse = mse_fitness(population[0])

        next_gen = population[:10]
        while len(next_gen) < POP_SIZE:
            p1, p2 = [population[i] for i in np.random.choice(30, 2, replace=False)]
            cut = np.random.randint(1, GENE_LENGTH)
            child = p1[:cut] + p2[cut:]

            # Point mutation preserving head/tail grammar
            if np.random.rand() < 0.3:
                pos = np.random.randint(0, GENE_LENGTH)
                if pos < 4:
                    child[pos] = np.random.choice(FUNCTIONS + TERMINALS)
                else:
                    child[pos] = np.random.choice(TERMINALS)
            next_gen.append(child)
        population = next_gen

        if (gen + 1) % 30 == 0:
            print(f"Generation {gen + 1}: Best MSE = {best_mse:.4f}")

    best_gene = population[0]
    print("\nBest Evolved Expression Gene (Karva Notation):", best_gene)
    print(f"Final Mean Squared Error (MSE): {mse_fitness(best_gene):.4f}")

if __name__ == "__main__":
    run_geo()
