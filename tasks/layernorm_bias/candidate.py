import torch.nn.functional as F


def run(x, bias):
    return F.layer_norm(x, (x.shape[-1],)) + bias
