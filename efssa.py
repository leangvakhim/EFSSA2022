import numpy as np
from tqdm import tqdm
import copy

class efssa:
    # Algorithms 1
    def __init__(self, fitness_func, dim, n_individuals=50, max_iter=100, lb=0, ub=100):
        self.fitness_func = fitness_func
        self.dim = dim
        self.n_individuals = n_individuals
        self.max_iter = max_iter
        self.lb = lb
        self.ub = ub

        # SSA Parameters
        self.st = 0.8 # safety threshold (use in eq 8)
        self.pd = 0.2 # producer
        self.sd = 0.1 # spies (warning/firefly group)

        # Firefly Parameters (use in eq 14-17)
        self.alpha = 0.2
        self.beta0 = 1.0
        self.gamma = 1.0

        # Population Initialization
        self.population = np.random.uniform(lb, ub, (self.n_individuals, self.dim))
        self.fitness = np.array([self.fitness_func(x) for x in self.population])
        self.global_best_pos = np.zeros(self.dim)
        self.global_best_fit = -float('inf')

    # eq 12-13
    def elite_reverse_strategy(self):
        # eq 13
        k = np.random.rand(self.n_individuals, self.dim)
        reverse_population = k * (self.lb + self.ub) - self.population
        reverse_population = np.clip(reverse_population, self.lb, self.ub)
        reverse_fitness = np.array([self.fitness_func(x) for x in reverse_population])

        # eq 12
        combined_pop = np.vstack((self.population, reverse_population))
        combined_fit = np.concatenate((self.fitness, reverse_fitness))
        sorted_indices = np.argsort(combined_fit)[::-1]
        self.population = combined_pop[sorted_indices[:self.n_individuals]]
        self.fitness = combined_fit[sorted_indices][:self.n_individuals]

        if self.fitness[0] > self.global_best_fit:
            self.global_best_fit = self.fitness[0]
            self.global_best_pos = copy.deepcopy(self.population[0])

    def firefly_move(self, current, target):
        current_pos = self.population[current]
        target_pos = self.population[target]
        # eq 15
        distance = np.linalg.norm(current_pos - target_pos)
        # eq 14
        attraction_beta = self.beta0 * np.exp(-self.gamma * (distance**2))
        # eq 17
        random_walk = self.alpha * (np.random.rand(self.dim) - 0.5)
        new_pos = current_pos + attraction_beta * (target_pos - current_pos) + random_walk
        return np.clip(new_pos, self.lb, self.ub)

    def optimize(self):

        fitness_history = []
        for t in tqdm(range(self.max_iter), desc="EFSSA Optimization: "):
            self.elite_reverse_strategy()
            sorted_indices = np.argsort(self.fitness)[::-1]
            self.population = self.population[sorted_indices]
            self.fitness = self.fitness[sorted_indices]

            if self.fitness[0] > self.global_best_fit:
                self.global_best_fit = self.fitness[0]
                self.global_best_pos = copy.deepcopy(self.population[0])

            n_producers = int(self.n_individuals * self.pd)

            r2 = np.random.rand()
            for i in range(n_producers):
                if r2 < self.st:
                    # eq 8 & 9 (safe mode)
                    self.population[i] = self.population[i] * np.exp(-t / (np.random.rand() * self.max_iter))
                else:
                    # eq 8 n (danger mode -  make an escape jump)
                    self.population[i] = self.population[i] + np.random.normal(0, 1, self.dim)

            self.population = np.clip(self.population, self.lb, self.ub)

            for i in range(n_producers, self.n_individuals):
                if i > self.n_individuals / 2:
                    # eq 10 (hungry)
                    term = (self.population[-1] - self.population[i]) / ((i+1)**2)
                    self.population[i] = np.random.normal(0, 1, self.dim) * np.exp(term)
                else:
                    # eq 10 (follow best)
                    direction = np.sign(self.population[i] - self.global_best_pos)
                    self.population[i] = self.global_best_pos + np.abs(self.population[i] - self.global_best_pos) * direction * np.random.rand()

            self.population = np.clip(self.population, self.lb, self.ub)
            self.fitness = np.array([self.fitness_func(x) for x in self.population])

            n_scouts = int(self.n_individuals * self.sd)
            scout_indices = np.random.choice(self.n_individuals, n_scouts, replace=False)

            for i in scout_indices:
                if self.fitness[i] < self.global_best_fit:
                    # eq 17
                    best_i = 0
                    self.population[i] = self.firefly_move(i, best_i)
                else:
                    k = np.random.uniform(-1, 1)
                    diff = np.abs(self.population[i] - self.population[-1])
                    denom = (self.fitness[i] - self.fitness[-1] + 1e-8)
                    self.population[i] = self.population[i] + k * (diff / denom)

            self.population = np.clip(self.population, self.lb, self.ub)
            self.fitness = np.array([self.fitness_func(x) for x in self.population])

            fitness_history.append(self.global_best_fit)
            # print(f"Iteration {t+1}/{self.max_iter}: Best Fitness = {self.global_best_fit:.4e}")

        return self.global_best_pos, self.global_best_fit, fitness_history

