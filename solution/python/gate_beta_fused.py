"""Triton-fused gate/beta precompute.

Replaces the five torch stream-launched ops in main.py::run
(a.float()+dt_bias.float(), torch.exp(A_log.float()), F.softplus(x),
broadcast multiply, torch.sigmoid(b.float())) with a single fused
Triton kernel that loads a, b, dt_bias, A_log and emits g, beta in
one kernel launch.

Produces bit-equivalent output up to standard softplus numerical-
stability rounding (same stable formulation as torch).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_beta_kernel(
    a_ptr, b_ptr, dt_bias_ptr, A_log_ptr,
    g_out_ptr, beta_out_ptr,
    T, H,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)

    mask_t = offs_t < T
    mask_h = offs_h < H
    mask = mask_t[:, None] & mask_h[None, :]

    # a, b are [T, H] bf16, row-major. Linear index = t*H + h.
    idx = offs_t[:, None] * H + offs_h[None, :]
    a_vals = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    b_vals = tl.load(b_ptr + idx, mask=mask, other=0.0).to(tl.float32)

    # dt_bias, A_log are [H] fp32.
    dt_bias_vals = tl.load(dt_bias_ptr + offs_h, mask=mask_h, other=0.0)
    A_log_vals = tl.load(A_log_ptr + offs_h, mask=mask_h, other=0.0)

    # g = -exp(A_log) * softplus(a + dt_bias)
    # Stable softplus: max(x, 0) + log1p(exp(-|x|))
    x = a_vals + dt_bias_vals[None, :]
    abs_x = tl.abs(x)
    sp = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-abs_x))
    g = -tl.exp(A_log_vals)[None, :] * sp

    # beta = sigmoid(b)
    beta = tl.sigmoid(b_vals)

    tl.store(g_out_ptr + idx, g, mask=mask)
    tl.store(beta_out_ptr + idx, beta, mask=mask)


def fused_gate_beta(A_log: torch.Tensor, a: torch.Tensor,
                    dt_bias: torch.Tensor, b: torch.Tensor):
    T, H = a.shape
    g = torch.empty(T, H, dtype=torch.float32, device=a.device)
    beta = torch.empty(T, H, dtype=torch.float32, device=a.device)

    BLOCK_T = 128
    BLOCK_H = 8  # Hv=8 contest-fixed; one block covers all heads.
    grid = (triton.cdiv(T, BLOCK_T), triton.cdiv(H, BLOCK_H))

    _gate_beta_kernel[grid](
        a, b, dt_bias, A_log,
        g, beta,
        T, H,
        BLOCK_T=BLOCK_T,
        BLOCK_H=BLOCK_H,
    )
    return g, beta
