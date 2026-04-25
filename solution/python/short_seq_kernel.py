"""Triton-based short-sequence specialized GDN kernel.

Targets workloads with `num_seqs == 1` and `total_seq_len <= 128`, where the
CuTe baseline's 43 μs fixed overhead (TMA descriptors, mbarrier init, TMEM
alloc, inverse-build scaffolding) dominates the actual compute.

Algorithm: runs the GDN recurrence token-serially with state [K, V] held in
registers across the loop. No MMA, no TMEM, no inverse build. One CTA per
(sequence, v-head), 128 threads per CTA.

Measured motivation (NCU 2026-04-24): CuTe kernel is 43 μs on a 30-token
workload vs total 49 μs (88% fixed overhead). SM active 4.87%, tensor core
0.01%. A lean serial kernel trades tensor cores for direct-compute to avoid
the overhead floor.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _short_seq_gdn_kernel(
    q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr,
    state_in_ptr, has_state: tl.constexpr,
    out_ptr, state_out_ptr,
    cu_seqlens_ptr,
    out_t_stride, out_h_stride,
    SCALE: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    HQ: tl.constexpr,
    HV: tl.constexpr,
    V_PER_Q: tl.constexpr,
):
    pid_seq = tl.program_id(0)
    pid_head = tl.program_id(1)  # v_head id

    seq_start = tl.load(cu_seqlens_ptr + pid_seq).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + pid_seq + 1).to(tl.int32)
    seq_len = seq_end - seq_start

    # GVA: each v-head maps to q-head = v_head // V_PER_Q.
    q_head = pid_head // V_PER_Q

    offs_k = tl.arange(0, K)
    offs_v = tl.arange(0, V)

    # Initial state [K, V]. Input is k-last layout [N, HV, V, K], transpose in.
    if has_state:
        state_base = state_in_ptr + pid_seq * HV * V * K + pid_head * V * K
        state_vk = tl.load(state_base + offs_v[:, None] * K + offs_k[None, :])  # [V, K]
        state = tl.trans(state_vk)  # [K, V]
    else:
        state = tl.zeros((K, V), dtype=tl.float32)

    # Token-serial recurrence.
    for t in range(0, seq_len):
        t_idx = seq_start + t

        # Loads (bf16 → fp32).
        q = tl.load(q_ptr + t_idx * HQ * K + q_head * K + offs_k).to(tl.float32)   # [K]
        k = tl.load(k_ptr + t_idx * HQ * K + q_head * K + offs_k).to(tl.float32)   # [K]
        v = tl.load(v_ptr + t_idx * HV * V + pid_head * V + offs_v).to(tl.float32)  # [V]
        g = tl.load(g_ptr + t_idx * HV + pid_head)    # fp32 scalar (log-space)
        beta = tl.load(beta_ptr + t_idx * HV + pid_head)  # fp32 scalar

        # Apply gate (g is stored in log-space, so exp(g) is the multiplier).
        state_gated = state * tl.exp(g)

        # old_v = k · state_gated : [K] · [K, V] → [V].
        old_v = tl.sum(k[:, None] * state_gated, axis=0)

        # new_v = β·v + (1-β)·old_v : [V].
        delta = beta * (v - old_v)
        # state_new = state_gated + kᵀ · (new_v - old_v) : outer product update.
        state = state_gated + k[:, None] * delta[None, :]

        # out = scale · q · state_new : [K] · [K, V] → [V].
        o = SCALE * tl.sum(q[:, None] * state, axis=0)

        tl.store(
            out_ptr + t_idx * out_t_stride + pid_head * out_h_stride + offs_v,
            o.to(tl.bfloat16),
        )

    # Write final state back in k-last layout [V, K].
    state_out_base = state_out_ptr + pid_seq * HV * V * K + pid_head * V * K
    state_out_vk = tl.trans(state)  # [V, K]
    tl.store(state_out_base + offs_v[:, None] * K + offs_k[None, :], state_out_vk)


def short_seq_gated_delta_rule(
    q: torch.Tensor,   # [T, HQ, K]  bf16
    k: torch.Tensor,   # [T, HQ, K]  bf16
    v: torch.Tensor,   # [T, HV, V]  bf16
    state: torch.Tensor | None,  # [N, HV, V, K] fp32 (k-last) or None
    g: torch.Tensor,     # [T, HV] fp32 (log-space)
    beta: torch.Tensor,  # [T, HV] fp32
    cu_seqlens: torch.Tensor,  # [N+1] i64
    scale: float | None,
):
    """Short-seq GDN prefill: serial per-token recurrence with state in registers.

    Returns (output [T, HV, V] bf16, new_state [N, HV, V, K] fp32 k-last).
    """
    T, HQ, K = q.shape
    HV, V = v.shape[1], v.shape[2]
    V_PER_Q = HV // HQ
    num_seqs = cu_seqlens.shape[0] - 1

    if scale is None or scale == 0.0:
        scale = 1.0 / (K ** 0.5)

    output = torch.empty(T, HV, V, dtype=torch.bfloat16, device=q.device)
    new_state = torch.empty(num_seqs, HV, V, K, dtype=torch.float32, device=q.device)

    has_state = state is not None
    # Triton requires a valid pointer even when has_state is a compile-time False.
    state_arg = state if has_state else output  # placeholder; unused when has_state=False

    grid = (num_seqs, HV)
    _short_seq_gdn_kernel[grid](
        q, k, v, g, beta,
        state_arg, has_state,
        output, new_state,
        cu_seqlens,
        HV * V, V,
        scale,
        K=K, V=V,
        HQ=HQ, HV=HV,
        V_PER_Q=V_PER_Q,
    )

    return output, new_state
