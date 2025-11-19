import matplotlib.pyplot as plt
from efssa import efssa

class plot_efssa:
    def __init__(self, area_size=50, n_sensor=25, sensing_radius=7):
        self.area_size = area_size
        self.n_sensor = n_sensor
        self.sensing_radius = sensing_radius

    def plot_sensor(self, best_position, coverage_rate):
        sensor_pos = best_position.reshape((self.n_sensor, 2))

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_xlim(0, self.area_size)
        ax.set_ylim(0, self.area_size)
        ax.set_title(f"EFSSA Optimization with Coverage Rate = {coverage_rate*100:.2f}%")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.add_patch(plt.Rectangle((0, 0), self.area_size, self.area_size, fill=False, color='black', linewidth=2))

        for sensor in sensor_pos:
            circle = plt.Circle(sensor, self.sensing_radius, color='teal', alpha=0.3)
            ax.add_patch(circle)
            ax.plot(sensor[0], sensor[1], 'r.', markersize=5)

        plt.grid(True, linestyle='--', alpha=0.5)
        plt.show()

    def graph_sensor(self, history):

        plt.figure()
        plt.plot(history)
        plt.title("EFSSA Covergence Curve")
        plt.xlabel("Iteration")
        plt.ylabel("Coverage Rate")
        plt.grid()
        plt.show()