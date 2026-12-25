import numpy as np


def pca(data, k):
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)

    std = np.where(std == 0, 1, std)
    data_standardized = (data - mean) / std

    covariance = np.atleast_2d(np.cov(data_standardized, rowvar=False))

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    indices = np.argsort(eigenvalues)[::-1]
    components = eigenvectors[:, indices[:k]]

    for i in range(k):
        for value in components[:, i]:
            if abs(value) > 1e-10:
                if value < 0:
                    components[:, i] = -components[:, i]
                break

    return np.round(components, 4)
