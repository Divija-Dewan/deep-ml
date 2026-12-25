import numpy as np


def bn_backward(X, gamma, dY, eps=1e-5):
    m = X.shape[0]

    mean = np.mean(X, axis=0)
    var = np.var(X, axis=0)

    X_normalized = (X - mean) / np.sqrt(var + eps)

    dgamma = np.sum(dY * X_normalized, axis=0)
    dbeta = np.sum(dY, axis=0)

    dX = (gamma / (m * np.sqrt(var + eps))) * (
        m * dY
        - np.sum(dY, axis=0)
        - X_normalized * np.sum(dY * X_normalized, axis=0)
    )

    return dX, dgamma, dbeta