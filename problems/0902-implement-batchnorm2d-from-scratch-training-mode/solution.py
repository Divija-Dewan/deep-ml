import torch


def batchnorm2d(x, gamma, beta, eps=1e-5):
    mean = x.mean(dim=(0, 2, 3), keepdim=True)
    var = x.var(dim=(0, 2, 3), unbiased=False, keepdim=True)

    x_normalized = (x - mean) / torch.sqrt(var + eps)

    gamma = gamma.reshape(1, -1, 1, 1)
    beta = beta.reshape(1, -1, 1, 1)

    output = gamma * x_normalized + beta

    return output