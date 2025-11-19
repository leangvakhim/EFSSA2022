import numpy as np
import matplotlib.pyplot as plt
from efssa import efssa
from benchmark import benchmark_library

# Options:
# f1: "sphere"       f2: "schwefel-1"   f3: "schwefel-2"
# f4: "tablet"       f5: "rosenbrock"   f6: "step"
# f7: "quadric"      f8: "schwefel"     f9: "rastrigin"
# f10: "ackley"      f11: "griewank"    f12: "penalized"
# f13: "foxholes"    f14: "kowalik"     F15: "hartman"

if __name__ == "__main__":
    func_name = 'sphere'
    func, lb, ub, dim, target = benchmark_library.get_function(func_name)
    max_iter = 500
    pop_size = 50
    all_best_fitness = []
    print(f"Running benchmark is: {func_name}")
    for i in range(30):
        efssa_optimizer = efssa(func, dim, pop_size, max_iter, lb, ub)
        best_pos, best_fit, history = efssa_optimizer.optimize()
        value = -best_fit
        real_values = abs(value - target)
        all_best_fitness.append(real_values)

    mean_error = np.mean(all_best_fitness)
    std_error = np.std(all_best_fitness)
    best_error = np.min(all_best_fitness)
    worst_error = np.max(all_best_fitness)
    print(f"Mean (Average):     {mean_error:.4e}")
    print(f"Std (Deviation):    {std_error:.4e}")
    print(f"Best Run:           {best_error:.4e}")
    print(f"Worst Run:          {worst_error:.4e}")
    # print(f"Mean Fitness Found: {np.mean(real_error_value):.6e}")
    # print(f"Standard Deviation of Fitness Found: {np.std(real_error_value):.6e}")

    # plot_history = [-h for h in history]

    # plt.figure(figsize=(10, 6))
    # plt.plot(plot_history, linewidth=2, color='blue', label=f'EFSSA - {func_name}')
    # plt.title(f"Convergence Curve: {func_name} Function")
    # plt.xlabel("Iteration")
    # plt.ylabel("Objective Value (Error)")
    # plt.grid(True, linestyle='--', alpha=0.6)
    # plt.legend()
    # plt.show()