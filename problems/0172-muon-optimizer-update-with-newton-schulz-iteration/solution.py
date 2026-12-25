import numpy as np


def newtonschulz5(G, steps=5, eps=1e-7):
    transposed = G.shape[0] > G.shape[1]

    if transposed:
        G = G.T

    X = G / (np.linalg.norm(G, ord="fro") + eps)

    a = 3.4445
    b = -4.7750
    c = 2.0315

    for i in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X

    if transposed:
        X = X.T

    return X


def muon_update(theta, grad, B_prev, mu, lr):
    B_new = mu * B_prev + grad

    O = newtonschulz5(B_new)

    theta_new = theta - lr * O

    return theta_new, B_new, O