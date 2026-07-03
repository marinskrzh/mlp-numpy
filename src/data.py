import numpy as np

def generate_xor_data(n_samples=500, noise=0.05, random_state=42):
    """Generate XOR data with noise."""
    np.random.seed(random_state)
    half = n_samples//4

    # 4 clusters with noise
    x1 = np.vstack(
        [
            np.random.randn(half,2) * noise,
            np.random.randn(half,2) * noise + np.array([0, 1]),
            np.random.randn(half,2) * noise + np.array([1, 0]),
            np.random.randn(half,2) * noise + np.array([1, 1]),
        ]
    )

    y1 = np.array([0]*half + [1]*half + [1]*half + [0]*half).reshape(-1, 1)

    return x1, y1