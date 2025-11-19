import numpy as np

class benchmark_library:
    def get_function(func_name):
        if func_name == "sphere" or func_name == "f1":
            return benchmark_library.f1_sphere, -100, 100, 30, 0.0
        elif func_name == "schwefel-1" or func_name == "f2":
            return benchmark_library.f2_schwefel_1, -10, 10, 30, 0.0
        elif func_name == "schwefel-2" or func_name == "f3":
            return benchmark_library.f3_schwefel_2, -100, 100, 30, 0.0
        elif func_name == "tablet" or func_name == "f4":
            return benchmark_library.f4_tablet, -100, 100, 30, 0.0
        elif func_name == "rosenbrock" or func_name == "f5":
            return benchmark_library.f5_rosenbrock, -30, 30, 30, 0.0
        elif func_name == "step" or func_name == "f6":
            return benchmark_library.f6_step, -100, 100, 30, 0.0
        elif func_name == "quadric" or func_name == "f7":
            return benchmark_library.f7_quadric, -1.28, 1.28, 30, 0.0

        # --- Multimodal High-Dimensional ---
        elif func_name == "schwefel" or func_name == "f8":
            # Note: Global min is approx -418.9829 * d.
            # We return negated value, so target is +12569.5
            return benchmark_library.f8_schwefel, -500, 500, 30, -12569.48
        elif func_name == "rastrigin" or func_name == "f9":
            return benchmark_library.f9_rastrigin, -5.12, 5.12, 30, 0.0
        elif func_name == "ackley" or func_name == "f10":
            return benchmark_library.f10_ackley, -32, 32, 30, 0.0
        elif func_name == "griewank" or func_name == "f11":
            return benchmark_library.f11_griewank, -600, 600, 30, 0.0

        # --- Fixed Low-Dimensional ---
        elif func_name == "penalized" or func_name == "f12":
            # Formula in image matches Six-Hump Camel Back
            # Global min is -1.0316
            return benchmark_library.f12_penalized, -5, 5, 2, -1.031628
        elif func_name == "foxholes" or func_name == "f13":
            # Shekel's Foxholes
            # Global min is approx 0.998 (depending on constants)
            return benchmark_library.f13_foxholes, -65, 65, 2, 0.998
        elif func_name == "kowalik" or func_name == "f14":
            # Kowalik
            # Global min is approx 0.0003
            return benchmark_library.f14_kowalik, -5, 5, 4, 0.000307
        elif func_name == "hartman" or func_name == "f15":

            return benchmark_library.f15_hartman, 0, 1, 3, -3.86278

        else:
            raise ValueError(f"Function '{func_name}' not found. Options: Sphere, Schwefel-1, Rosenbrock, Ackley, etc.")


    # @staticmethod
    def f1_sphere(x):
        # F1: Sum(x^2)
        return -np.sum(x**2)

    # @staticmethod
    def f2_schwefel_1(x):
        # F2: Sum|x| + Prod|x|
        return -(np.sum(np.abs(x)) + np.prod(np.abs(x)))

    # @staticmethod
    def f3_schwefel_2(x):
        # F3: Sum( (Sum_{j=1}^i x_j)^2 )
        # Note: Image notation is tricky, implementing standard Schwefel 1.2
        d = len(x)
        inner_sum = 0
        total = 0
        for i in range(d):
            inner_sum += x[i]
            total += inner_sum**2
        return -total

    # @staticmethod
    def f4_tablet(x):
        # F4: Max(|x_i|) (Often called Schwefel 2.21)
        return -np.max(np.abs(x))

    # @staticmethod
    def f5_rosenbrock(x):
        # F5: Sum [ 100(x_{i+1} - x_i^2)^2 + (x_i - 1)^2 ]
        # Domain is usually [-30, 30]
        sum_val = 0
        for i in range(len(x) - 1):
            sum_val += 100 * (x[i+1] - x[i]**2)**2 + (x[i] - 1)**2
        return -sum_val

    # @staticmethod
    def f6_step(x):
        # F6: Sum( (floor(x + 0.5))^2 )
        return -np.sum(np.floor(x + 0.5)**2)

    # @staticmethod
    def f7_quadric(x):
        # F7: Sum( i * x_i^4 ) + random[0,1)
        # i should be 1-based index
        d = len(x)
        indices = np.arange(1, d + 1)
        noise = np.random.rand()
        return -(np.sum(indices * x**4) + noise)

    # @staticmethod
    def f8_schwefel(x):
        # F8: Sum( -x * sin(sqrt(|x|)) )
        return -np.sum(-x * np.sin(np.sqrt(np.abs(x))))

    # @staticmethod
    def f9_rastrigin(x):
        # F9: Sum( x^2 - 10cos(2pi x) + 10 )
        d = len(x)
        return -(np.sum(x**2 - 10 * np.cos(2 * np.pi * x)) + 10 * d)

    # @staticmethod
    def f10_ackley(x):
        # F10
        d = len(x)
        sum_sq = np.sum(x**2)
        sum_cos = np.sum(np.cos(2 * np.pi * x))
        term1 = -20 * np.exp(-0.2 * np.sqrt(sum_sq / d))
        term2 = -np.exp(sum_cos / d)
        return -(term1 + term2 + 20 + np.e)

    # @staticmethod
    def f11_griewank(x):
        # F11
        d = len(x)
        indices = np.arange(1, d + 1)
        sum_sq = np.sum(x**2) / 4000
        prod_cos = np.prod(np.cos(x / np.sqrt(indices)))
        return -(sum_sq - prod_cos + 1)

    # @staticmethod
    def f12_penalized(x):
        # F12: Image formula matches Six-Hump Camel Back
        # 4x1^2 - 2.1x1^4 + 1/3x1^6 + x1x2 - 4x2^2 + 4x2^4
        x1 = x[0]
        x2 = x[1]
        term1 = 4 * x1**2 - 2.1 * x1**4 + (1/3) * x1**6
        term2 = x1 * x2
        term3 = -4 * x2**2 + 4 * x2**4
        return -(term1 + term2 + term3)

    # @staticmethod
    def f13_foxholes(x):
        # F13: Shekel's Foxholes
        # Constants a_ij (2x25)
        aS = np.array([
            [-32, -16, 0, 16, 32, -32, -16, 0, 16, 32, -32, -16, 0, 16, 32, -32, -16, 0, 16, 32, -32, -16, 0, 16, 32],
            [-32, -32, -32, -32, -32, -16, -16, -16, -16, -16, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 32, 32, 32, 32, 32]
        ])

        total = 0
        for j in range(25):
            diff1 = (x[0] - aS[0, j])**6
            diff2 = (x[1] - aS[1, j])**6
            total += 1 / (j + 1 + diff1 + diff2)

        return -(1 / (1/500 + total))

    # @staticmethod
    def f14_kowalik(x):
        # F14: Kowalik
        # Standard constants for Kowalik
        aK = np.array([0.1957, 0.1947, 0.1735, 0.1600, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323, 0.0235, 0.0246])
        bK_inv = np.array([0.25, 0.5, 1, 2, 4, 6, 8, 10, 12, 14, 16]) # 1/b values usually

        total = 0
        for i in range(11):
            # Formula: [a_i - (x1(b_i^2 + bi*x2)) / (b_i^2 + bi*x3 + x4)]^2
            b_i = 1 / bK_inv[i] # inverse of standard vector

            numerator = x[0] * (b_i**2 + b_i * x[1])
            denominator = b_i**2 + b_i * x[2] + x[3]

            # Prevent division by zero
            if abs(denominator) < 1e-8: denominator = 1e-8

            term = aK[i] - (numerator / denominator)
            total += term**2

        return -total

    # @staticmethod
    def f15_hartman(x):
        # F15: Hartman 3D
        aH = np.array([
            [3.0, 10, 30],
            [0.1, 10, 35],
            [3.0, 10, 30],
            [0.1, 10, 35]
        ])
        cH = np.array([1.0, 1.2, 3.0, 3.2])
        pH = np.array([
            [0.3689, 0.1170, 0.2673],
            [0.4699, 0.4387, 0.7470],
            [0.1091, 0.8732, 0.5547],
            [0.0381, 0.5743, 0.8828]
        ])

        total = 0
        for i in range(4):
            exponent = 0
            for j in range(3):
                exponent += aH[i, j] * (x[j] - pH[i, j])**2
            total += cH[i] * np.exp(-exponent)

            return -(-total)

        return np.sum([cH[i] * np.exp(-np.sum(aH[i] * (x - pH[i])**2)) for i in range(4)])