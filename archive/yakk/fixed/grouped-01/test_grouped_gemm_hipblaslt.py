###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import torch

from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager
from primus_turbo.pytorch.ops import grouped_gemm


def test_empty_expert_preserves_weight_index():
    group_lens = torch.tensor([2, 0, 1, 2], dtype=torch.int64, device="cuda")
    a = torch.zeros((5, 128), dtype=torch.bfloat16, device="cuda")
    a[:, 0] = 1

    # Each dot product reads one weight, so every expected output is exact in BF16.
    q = 1 / 256
    weights = a.new_zeros((4, 64, 128))
    weights[:, 0, 0] = 1
    weights[:, 1, 0] = a.new_tensor([1, 2, 3, 4]) * q
    probe = weights.clone()
    probe[2, 2, 0] = q

    previous = GlobalBackendManager._grouped_gemm_backend
    try:
        GlobalBackendManager.set_grouped_gemm_backend(BackendType.HIPBLASLT)
        base = grouped_gemm(a, weights, group_lens, trans_b=True)
        changed = grouped_gemm(a, probe, group_lens, trans_b=True)
    finally:
        GlobalBackendManager._grouped_gemm_backend = previous

    # Packed rows belong to experts 0, 0, 2, 3, 3. Only the singleton reads the probe.
    expected = a.new_zeros((5, 64))
    expected[:, 0] = 1
    expected[:, 1] = a.new_tensor([1, 1, 3, 4, 4]) * q
    expected_delta = torch.zeros_like(expected)
    expected_delta[2, 2] = q
    torch.testing.assert_close(changed - base, expected_delta, rtol=0, atol=0)
    torch.testing.assert_close(base, expected, rtol=0, atol=0)
