import numpy as np


def svd_2x2(A):
    A = np.asarray(A, dtype=float)

    eigenvalues, eigenvectors = np.linalg.eigh(A.T @ A)

    indices = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, indices]

    v1 = eigenvectors[:, 0]
    v2 = eigenvectors[:, 1]

    Av1 = A @ v1
    s1 = np.linalg.norm(Av1)

    if s1 == 0:
        return np.eye(2), np.zeros(2), eigenvectors.T

    u1 = Av1 / s1
    u2 = np.array([-u1[1], u1[0]])

    projection = u2 @ (A @ v2)

    if projection < 0:
        u2 = -u2
        projection = -projection

    U = np.column_stack((u1, u2))
    s = np.array([s1, projection])
    V = eigenvectors.T

    return U, s, V