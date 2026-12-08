"""Inference and test-time augmentation."""

import torch
from torch import Tensor, nn


@torch.no_grad()
def predict_proba(model: nn.Module, x: Tensor, use_tta: bool = True) -> Tensor:
    """Predict class probabilities for a batch.

    Parameters
    ----------
    model:
        Segmentation model returning logits of shape [B, C, H, W].
    x:
        Input tensor of shape [B, C, H, W].
    use_tta:
        If True, average probabilities over identity, horizontal flip, vertical
        flip, and 90-degree rotation.
    """

    model.eval()
    if not use_tta:
        return torch.softmax(model(x), dim=1)

    probs = []
    probs.append(torch.softmax(model(x), dim=1))

    x_h = torch.flip(x, dims=[-1])
    probs.append(torch.flip(torch.softmax(model(x_h), dim=1), dims=[-1]))

    x_v = torch.flip(x, dims=[-2])
    probs.append(torch.flip(torch.softmax(model(x_v), dim=1), dims=[-2]))

    x_r = torch.rot90(x, k=1, dims=(-2, -1))
    probs.append(torch.rot90(torch.softmax(model(x_r), dim=1), k=-1, dims=(-2, -1)))

    return torch.stack(probs, dim=0).mean(dim=0)
