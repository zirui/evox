"""Correct PyTorch seed; evolve this file into a fused ROCm kernel."""

BACKEND_METADATA = {
    "backend": "pytorch",
    "op_name": "rmsnorm_bwd",
    "source_kind": "python",
}


def run(x, weight, grad_out, rsigma):
    hidden = weight.numel()
    rows = x.numel() // hidden
    x_flat = x.float().view(rows, hidden)
    grad_flat = grad_out.float().view(rows, hidden)
    inv_rms = rsigma.float().view(rows, 1)
    weighted_grad = grad_flat * weight.float()
    dot = (weighted_grad * x_flat).sum(dim=1, keepdim=True)
    dx = weighted_grad * inv_rms - x_flat * inv_rms.pow(3) * dot / hidden
    dweight = (grad_flat * x_flat * inv_rms).sum(dim=0)
    return dx.to(x.dtype).view_as(x), dweight.to(weight.dtype)
