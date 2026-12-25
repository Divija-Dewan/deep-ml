import numpy as np


def prelu_forward(x, alpha=0.25):
    output = np.where(x > 0, x, alpha * x)

    return output


def prelu_backward(x, alpha, grad_output):
    grad_x = grad_output * np.where(x > 0, 1, alpha)

    grad_alpha = np.sum(grad_output * np.where(x <= 0, x, 0))

    return grad_x, grad_alpha