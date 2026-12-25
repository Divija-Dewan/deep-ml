# --- cell 1 ---
import torch


class MyTransform:
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean()
        std = x.std()

        x = (x - mean) / std

        return x