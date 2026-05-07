import numpy as np


def generate_dataset(n_samples=10000, seed=42):
    np.random.seed(seed)

    L = np.random.uniform(0.5, 3.0, n_samples)
    b = np.random.uniform(0.01, 0.10, n_samples)
    h = np.random.uniform(0.01, 0.10, n_samples)
    E = np.random.uniform(70e9, 210e9, n_samples)
    F = np.random.uniform(100, 10000, n_samples)
    rho = np.random.uniform(2700, 7850, n_samples)

    I = (b * h**3) / 12
    A = b * h
    m = rho * A * L  # total beam mass
    delta = (F * L**3) / (3 * E * I)
    sigma = (F * L * (h / 2)) / I
    f1 = (1 / (2 * np.pi)) * np.sqrt((3 * E * I) / (m * L**3))

    return {
        'L': L,
        'b': b,
        'h': h,
        'E': E,
        'F': F,
        'rho': rho,
        'delta': delta,
        'sigma': sigma,
        'f1': f1,
    }
