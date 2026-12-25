import math


def rmsprop_update(params, grads, cache, lr=0.01, beta=0.9, epsilon=1e-8):
    updated_params = []
    updated_cache = []

    for i in range(len(params)):
        new_cache = beta * cache[i] + (1 - beta) * grads[i] ** 2

        new_param = params[i] - lr * grads[i] / (
            math.sqrt(new_cache) + epsilon
        )

        updated_params.append(new_param)
        updated_cache.append(new_cache)

    return updated_params, updated_cache