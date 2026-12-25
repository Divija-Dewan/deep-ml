import torch


def layer_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)

    x_normalized = (x - mean) / torch.sqrt(var + eps)

    output = gamma * x_normalized + beta

    return output