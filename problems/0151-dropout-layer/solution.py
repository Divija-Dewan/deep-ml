import numpy as np


class DropoutLayer:
    def __init__(self, p):
        if not 0 <= p < 1:
            raise ValueError("p must be between 0 and 1")

        self.p = p
        self.mask = None

    def forward(self, x, training=True):
        if not training:
            return x

        self.mask = np.random.binomial(1, 1 - self.p, x.shape)

        return x * self.mask / (1 - self.p)

    def backward(self, grad):
        if self.mask is None:
            raise ValueError("No mask has been generated")

        return grad * self.mask / (1 - self.p)