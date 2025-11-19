import numpy as np

class wsn_coverage:
    def __init__(self, area_size=50, n_sensor=25, sensing_radius=7):
        self.area_size = area_size
        self.n_sensor = n_sensor
        self.sensing_radius = sensing_radius

        self.resolution = 1.0
        x = np.arange(0, area_size, self.resolution)
        y = np.arange(0, area_size, self.resolution)
        self.grid_x, self.grid_y = np.meshgrid(x, y)
        self.grid_points = np.column_stack((self.grid_x.ravel(), self.grid_y.ravel()))
        self.total_points = len(self.grid_points)

    def fitness_function(self, x):
        sensor_pos = x.reshape((self.n_sensor, 2))
        is_covered = np.zeros(self.total_points, dtype=bool)
        for sensor in sensor_pos:
            dis_sq = (self.grid_points[:, 0] - sensor[0])**2 + (self.grid_points[:, 1] - sensor[1])**2
            r_sq = self.sensing_radius**2
            is_covered |= (dis_sq <= r_sq)

        coverage_rate = np.sum(is_covered) / self.total_points

        return coverage_rate