from wsn_coverage import wsn_coverage
from efssa import efssa
from plot_efssa import plot_efssa

if __name__ == "__main__":
    area = 90
    n_sensor = 80
    sensing_radius = 7
    max_iter = 500
    pop_size = 50
    lb = 0
    ub = area

    wsn = wsn_coverage(area, n_sensor, sensing_radius)
    dim = n_sensor * 2
    efssa_optimizer = efssa(wsn.fitness_function, dim, pop_size, max_iter, lb, ub)
    best_pos, best_fit, history = efssa_optimizer.optimize()

    print(f"\nFinal Best Coverage: {best_fit*100:.2f}%")

    plot = plot_efssa(area, n_sensor, sensing_radius)
    plot.plot_sensor(best_pos, best_fit)
    plot.graph_sensor(history)