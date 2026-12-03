"""Unified high-speed exact Recurloop decoding engine for Standard, Cached(K), and Parallel-KV Full-Prefix(K).

Exact FP32 residual stream (matching native torch.autocast('cuda', bfloat16)) + packed BF16 GEMMs:
  - Packed BF16 linear weights (zero per-step FP32->BF16 weight casting, merged W_qkv and W_ab)
  - Fused Triton DynamicHC read/write + RMSNorm kernels (full FP32 residual stream!)
  - Fused Triton RoPE + QK-Norm + Head-Packed KV cache write kernel
  - Head-Packed FlashAttention-2 (flash_attn_with_kvcache, zero attn_mask, single SM wave for K=1..3)
  - Shared single-token embedding/gate/RoPE across K passes, LM head only on final pass K
  - Full-step static CUDA Graph (zero Python/launch overhead, zero CPU-GPU sync in decode loop)
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from flash_attn import flash_attn_with_kvcache


# ---------------------------------------------------------------------------
# Triton Kernels (exact FP32 residual stream matching native torch.autocast)
# ---------------------------------------------------------------------------

@triton.jit
def _hc_read_rmsnorm_kernel(
    X_ptr,          # [M, 2, D] fp32
    LN_W_ptr,       # [D] fp32
    LN_B_ptr,       # [D] fp32
    W_AB_ptr,       # [4, D] fp32
    SA_ptr,         # [2, 3] fp32
    AS_ptr,         # [1] fp32
    SB_ptr,         # [2] fp32
    BS_ptr,         # [1] fp32
    RMS_W_ptr,      # [D] fp32
    U_OUT_ptr,      # [M, D] bf16
    R_OUT_ptr,      # [M, 2, D] fp32
    B_OUT_ptr,      # [M, 2] fp32
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LN_EPS: tl.constexpr,
    RMS_EPS: tl.constexpr,
):
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    base = m * (2 * D)
    h0 = tl.load(X_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    h1 = tl.load(X_ptr + base + D + offs, mask=mask, other=0.0).to(tl.float32)

    ln_w = tl.load(LN_W_ptr + offs, mask=mask, other=0.0)
    ln_b = tl.load(LN_B_ptr + offs, mask=mask, other=0.0)

    mean0 = tl.sum(h0, axis=0) / D
    diff0 = tl.where(mask, h0 - mean0, 0.0)
    var0 = tl.sum(diff0 * diff0, axis=0) / D
    n0 = diff0 * tl.rsqrt(var0 + LN_EPS) * ln_w + ln_b

    mean1 = tl.sum(h1, axis=0) / D
    diff1 = tl.where(mask, h1 - mean1, 0.0)
    var1 = tl.sum(diff1 * diff1, axis=0) / D
    n1 = diff1 * tl.rsqrt(var1 + LN_EPS) * ln_w + ln_b

    w0 = tl.load(W_AB_ptr + 0 * D + offs, mask=mask, other=0.0)
    w1 = tl.load(W_AB_ptr + 1 * D + offs, mask=mask, other=0.0)
    w2 = tl.load(W_AB_ptr + 2 * D + offs, mask=mask, other=0.0)
    w3 = tl.load(W_AB_ptr + 3 * D + offs, mask=mask, other=0.0)

    a_scale = tl.load(AS_ptr)
    b_scale = tl.load(BS_ptr)

    p00 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w0, axis=0))
    p01 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w1, axis=0))
    p02 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w2, axis=0))
    p03 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w3, axis=0))

    p10 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w0, axis=0))
    p11 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w1, axis=0))
    p12 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w2, axis=0))
    p13 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w3, axis=0))

    a00 = tl.load(SA_ptr + 0) + a_scale * p00
    a01 = tl.load(SA_ptr + 1) + a_scale * p01
    a02 = tl.load(SA_ptr + 2) + a_scale * p02
    a10 = tl.load(SA_ptr + 3) + a_scale * p10
    a11 = tl.load(SA_ptr + 4) + a_scale * p11
    a12 = tl.load(SA_ptr + 5) + a_scale * p12

    b0 = tl.load(SB_ptr + 0) + b_scale * p03
    b1 = tl.load(SB_ptr + 1) + b_scale * p13

    u = a00 * h0 + a10 * h1
    r0 = a01 * h0 + a11 * h1
    r1 = a02 * h0 + a12 * h1

    # Full FP32 RMSNorm (matching native FP32 residual stream) -> bf16 for linear
    u_sq = tl.where(mask, u * u, 0.0)
    u_rstd = tl.rsqrt(tl.sum(u_sq, axis=0) / D + RMS_EPS)
    rms_w = tl.load(RMS_W_ptr + offs, mask=mask, other=0.0)
    u_norm = u * u_rstd * rms_w

    tl.store(U_OUT_ptr + m * D + offs, u_norm.to(tl.bfloat16), mask=mask)
    tl.store(R_OUT_ptr + base + offs, r0, mask=mask)
    tl.store(R_OUT_ptr + base + D + offs, r1, mask=mask)
    tl.store(B_OUT_ptr + m * 2 + 0, b0)
    tl.store(B_OUT_ptr + m * 2 + 1, b1)


@triton.jit
def _hc_write_read_rmsnorm_kernel(
    R_IN_ptr,       # [M, 2, D] fp32
    B_IN_ptr,       # [M, 2] fp32
    Z_IN_ptr,       # [M, D] bf16
    LN_W_ptr,       # [D] fp32
    LN_B_ptr,       # [D] fp32
    W_AB_ptr,       # [4, D] fp32
    SA_ptr,         # [2, 3] fp32
    AS_ptr,         # [1] fp32
    SB_ptr,         # [2] fp32
    BS_ptr,         # [1] fp32
    RMS_W_ptr,      # [D] fp32
    U_OUT_ptr,      # [M, D] bf16
    R_OUT_ptr,      # [M, 2, D] fp32
    B_OUT_ptr,      # [M, 2] fp32
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LN_EPS: tl.constexpr,
    RMS_EPS: tl.constexpr,
):
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    base = m * (2 * D)
    r0_in = tl.load(R_IN_ptr + base + offs, mask=mask, other=0.0)
    r1_in = tl.load(R_IN_ptr + base + D + offs, mask=mask, other=0.0)
    z_in = tl.load(Z_IN_ptr + m * D + offs, mask=mask, other=0.0).to(tl.float32)
    b0_in = tl.load(B_IN_ptr + m * 2 + 0)
    b1_in = tl.load(B_IN_ptr + m * 2 + 1)

    # Full FP32 residual update (matching native streams.dtype == fp32!)
    h0 = r0_in + b0_in * z_in
    h1 = r1_in + b1_in * z_in

    ln_w = tl.load(LN_W_ptr + offs, mask=mask, other=0.0)
    ln_b = tl.load(LN_B_ptr + offs, mask=mask, other=0.0)

    mean0 = tl.sum(h0, axis=0) / D
    diff0 = tl.where(mask, h0 - mean0, 0.0)
    var0 = tl.sum(diff0 * diff0, axis=0) / D
    n0 = diff0 * tl.rsqrt(var0 + LN_EPS) * ln_w + ln_b

    mean1 = tl.sum(h1, axis=0) / D
    diff1 = tl.where(mask, h1 - mean1, 0.0)
    var1 = tl.sum(diff1 * diff1, axis=0) / D
    n1 = diff1 * tl.rsqrt(var1 + LN_EPS) * ln_w + ln_b

    w0 = tl.load(W_AB_ptr + 0 * D + offs, mask=mask, other=0.0)
    w1 = tl.load(W_AB_ptr + 1 * D + offs, mask=mask, other=0.0)
    w2 = tl.load(W_AB_ptr + 2 * D + offs, mask=mask, other=0.0)
    w3 = tl.load(W_AB_ptr + 3 * D + offs, mask=mask, other=0.0)

    a_scale = tl.load(AS_ptr)
    b_scale = tl.load(BS_ptr)

    p00 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w0, axis=0))
    p01 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w1, axis=0))
    p02 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w2, axis=0))
    p03 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w3, axis=0))

    p10 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w0, axis=0))
    p11 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w1, axis=0))
    p12 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w2, axis=0))
    p13 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w3, axis=0))

    a00 = tl.load(SA_ptr + 0) + a_scale * p00
    a01 = tl.load(SA_ptr + 1) + a_scale * p01
    a02 = tl.load(SA_ptr + 2) + a_scale * p02
    a10 = tl.load(SA_ptr + 3) + a_scale * p10
    a11 = tl.load(SA_ptr + 4) + a_scale * p11
    a12 = tl.load(SA_ptr + 5) + a_scale * p12

    b0 = tl.load(SB_ptr + 0) + b_scale * p03
    b1 = tl.load(SB_ptr + 1) + b_scale * p13

    u = a00 * h0 + a10 * h1
    r0 = a01 * h0 + a11 * h1
    r1 = a02 * h0 + a12 * h1

    u_sq = tl.where(mask, u * u, 0.0)
    u_rstd = tl.rsqrt(tl.sum(u_sq, axis=0) / D + RMS_EPS)
    rms_w = tl.load(RMS_W_ptr + offs, mask=mask, other=0.0)
    u_norm = u * u_rstd * rms_w

    tl.store(U_OUT_ptr + m * D + offs, u_norm.to(tl.bfloat16), mask=mask)
    tl.store(R_OUT_ptr + base + offs, r0, mask=mask)
    tl.store(R_OUT_ptr + base + D + offs, r1, mask=mask)
    tl.store(B_OUT_ptr + m * 2 + 0, b0)
    tl.store(B_OUT_ptr + m * 2 + 1, b1)


@triton.jit
def _hc_write_inject_read_rmsnorm_kernel(
    R_IN_ptr, B_IN_ptr, Z_IN_ptr, DECAY_ptr, PROJ_ptr,
    LN_W_ptr, LN_B_ptr, W_AB_ptr, SA_ptr, AS_ptr, SB_ptr, BS_ptr, RMS_W_ptr,
    U_OUT_ptr, R_OUT_ptr, B_OUT_ptr,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
    LN_EPS: tl.constexpr, RMS_EPS: tl.constexpr,
):
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    base = m * (2 * D)
    r0_in = tl.load(R_IN_ptr + base + offs, mask=mask, other=0.0)
    r1_in = tl.load(R_IN_ptr + base + D + offs, mask=mask, other=0.0)
    z_in = tl.load(Z_IN_ptr + m * D + offs, mask=mask, other=0.0).to(tl.float32)
    b0_in = tl.load(B_IN_ptr + m * 2 + 0)
    b1_in = tl.load(B_IN_ptr + m * 2 + 1)

    decay = tl.load(DECAY_ptr + offs, mask=mask, other=0.0)
    proj0 = tl.load(PROJ_ptr + base + offs, mask=mask, other=0.0)
    proj1 = tl.load(PROJ_ptr + base + D + offs, mask=mask, other=0.0)

    x0 = r0_in + b0_in * z_in
    x1 = r1_in + b1_in * z_in
    h0 = x0 * decay + proj0
    h1 = x1 * decay + proj1

    ln_w = tl.load(LN_W_ptr + offs, mask=mask, other=0.0)
    ln_b = tl.load(LN_B_ptr + offs, mask=mask, other=0.0)

    mean0 = tl.sum(h0, axis=0) / D
    diff0 = tl.where(mask, h0 - mean0, 0.0)
    var0 = tl.sum(diff0 * diff0, axis=0) / D
    n0 = diff0 * tl.rsqrt(var0 + LN_EPS) * ln_w + ln_b

    mean1 = tl.sum(h1, axis=0) / D
    diff1 = tl.where(mask, h1 - mean1, 0.0)
    var1 = tl.sum(diff1 * diff1, axis=0) / D
    n1 = diff1 * tl.rsqrt(var1 + LN_EPS) * ln_w + ln_b

    w0 = tl.load(W_AB_ptr + 0 * D + offs, mask=mask, other=0.0)
    w1 = tl.load(W_AB_ptr + 1 * D + offs, mask=mask, other=0.0)
    w2 = tl.load(W_AB_ptr + 2 * D + offs, mask=mask, other=0.0)
    w3 = tl.load(W_AB_ptr + 3 * D + offs, mask=mask, other=0.0)

    a_scale = tl.load(AS_ptr)
    b_scale = tl.load(BS_ptr)

    p00 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w0, axis=0))
    p01 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w1, axis=0))
    p02 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w2, axis=0))
    p03 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w3, axis=0))

    p10 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w0, axis=0))
    p11 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w1, axis=0))
    p12 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w2, axis=0))
    p13 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w3, axis=0))

    a00 = tl.load(SA_ptr + 0) + a_scale * p00
    a01 = tl.load(SA_ptr + 1) + a_scale * p01
    a02 = tl.load(SA_ptr + 2) + a_scale * p02
    a10 = tl.load(SA_ptr + 3) + a_scale * p10
    a11 = tl.load(SA_ptr + 4) + a_scale * p11
    a12 = tl.load(SA_ptr + 5) + a_scale * p12

    b0 = tl.load(SB_ptr + 0) + b_scale * p03
    b1 = tl.load(SB_ptr + 1) + b_scale * p13

    u = a00 * h0 + a10 * h1
    r0 = a01 * h0 + a11 * h1
    r1 = a02 * h0 + a12 * h1

    u_sq = tl.where(mask, u * u, 0.0)
    u_rstd = tl.rsqrt(tl.sum(u_sq, axis=0) / D + RMS_EPS)
    rms_w = tl.load(RMS_W_ptr + offs, mask=mask, other=0.0)
    u_norm = u * u_rstd * rms_w

    tl.store(U_OUT_ptr + m * D + offs, u_norm.to(tl.bfloat16), mask=mask)
    tl.store(R_OUT_ptr + base + offs, r0, mask=mask)
    tl.store(R_OUT_ptr + base + D + offs, r1, mask=mask)
    tl.store(B_OUT_ptr + m * 2 + 0, b0)
    tl.store(B_OUT_ptr + m * 2 + 1, b1)


@triton.jit
def _hc_write_bf16_kernel(
    R_IN_ptr, B_IN_ptr, Z_IN_ptr, X_OUT_ptr,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Writes hc output cast to bf16 right before linear C(x)."""
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    base = m * (2 * D)
    r0 = tl.load(R_IN_ptr + base + offs, mask=mask, other=0.0)
    r1 = tl.load(R_IN_ptr + base + D + offs, mask=mask, other=0.0)
    z = tl.load(Z_IN_ptr + m * D + offs, mask=mask, other=0.0).to(tl.float32)
    b0 = tl.load(B_IN_ptr + m * 2 + 0)
    b1 = tl.load(B_IN_ptr + m * 2 + 1)
    tl.store(X_OUT_ptr + base + offs, (r0 + b0 * z).to(tl.bfloat16), mask=mask)
    tl.store(X_OUT_ptr + base + D + offs, (r1 + b1 * z).to(tl.bfloat16), mask=mask)


@triton.jit
def _hc_write_sum_rmsnorm_kernel(
    R_IN_ptr, B_IN_ptr, Z_IN_ptr, RMS_W_ptr, H_OUT_ptr,
    D: tl.constexpr, BLOCK_D: tl.constexpr, RMS_EPS: tl.constexpr,
):
    """Fuses final hc_mlp.write + sum_streams + ln_f -> bf16 (after coda C(x) which is bf16)."""
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    base = m * (2 * D)
    r0 = tl.load(R_IN_ptr + base + offs, mask=mask, other=0.0)
    r1 = tl.load(R_IN_ptr + base + D + offs, mask=mask, other=0.0)
    z = tl.load(Z_IN_ptr + m * D + offs, mask=mask, other=0.0).to(tl.float32)
    b0 = tl.load(B_IN_ptr + m * 2 + 0)
    b1 = tl.load(B_IN_ptr + m * 2 + 1)
    x0 = (r0 + b0 * z).to(tl.bfloat16).to(tl.float32)
    x1 = (r1 + b1 * z).to(tl.bfloat16).to(tl.float32)
    s = (x0 + x1).to(tl.bfloat16).to(tl.float32)
    sq = tl.where(mask, s * s, 0.0)
    rstd = tl.rsqrt(tl.sum(sq, axis=0) / D + RMS_EPS)
    rms_w = tl.load(RMS_W_ptr + offs, mask=mask, other=0.0)
    out = (s * rstd).to(tl.bfloat16).to(tl.float32) * rms_w
    tl.store(H_OUT_ptr + m * D + offs, out.to(tl.bfloat16), mask=mask)


@triton.jit
def _hc_write_read_rmsnorm_bf16res_kernel(
    R_IN_ptr, B_IN_ptr, Z_IN_ptr,
    LN_W_ptr, LN_B_ptr, W_AB_ptr, SA_ptr, AS_ptr, SB_ptr, BS_ptr, RMS_W_ptr,
    U_OUT_ptr, R_OUT_ptr, B_OUT_ptr,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
    LN_EPS: tl.constexpr, RMS_EPS: tl.constexpr,
):
    """Same as _hc_write_read_rmsnorm_kernel, for Coda where C(x) outputs bf16 residual stream."""
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    base = m * (2 * D)
    r0_in = tl.load(R_IN_ptr + base + offs, mask=mask, other=0.0)
    r1_in = tl.load(R_IN_ptr + base + D + offs, mask=mask, other=0.0)
    z_in = tl.load(Z_IN_ptr + m * D + offs, mask=mask, other=0.0).to(tl.float32)
    b0_in = tl.load(B_IN_ptr + m * 2 + 0)
    b1_in = tl.load(B_IN_ptr + m * 2 + 1)

    h0 = (r0_in + b0_in * z_in).to(tl.bfloat16).to(tl.float32)
    h1 = (r1_in + b1_in * z_in).to(tl.bfloat16).to(tl.float32)

    ln_w = tl.load(LN_W_ptr + offs, mask=mask, other=0.0)
    ln_b = tl.load(LN_B_ptr + offs, mask=mask, other=0.0)

    mean0 = tl.sum(h0, axis=0) / D
    diff0 = tl.where(mask, h0 - mean0, 0.0)
    var0 = tl.sum(diff0 * diff0, axis=0) / D
    n0 = diff0 * tl.rsqrt(var0 + LN_EPS) * ln_w + ln_b

    mean1 = tl.sum(h1, axis=0) / D
    diff1 = tl.where(mask, h1 - mean1, 0.0)
    var1 = tl.sum(diff1 * diff1, axis=0) / D
    n1 = diff1 * tl.rsqrt(var1 + LN_EPS) * ln_w + ln_b

    w0 = tl.load(W_AB_ptr + 0 * D + offs, mask=mask, other=0.0)
    w1 = tl.load(W_AB_ptr + 1 * D + offs, mask=mask, other=0.0)
    w2 = tl.load(W_AB_ptr + 2 * D + offs, mask=mask, other=0.0)
    w3 = tl.load(W_AB_ptr + 3 * D + offs, mask=mask, other=0.0)

    a_scale = tl.load(AS_ptr)
    b_scale = tl.load(BS_ptr)

    p00 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w0, axis=0))
    p01 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w1, axis=0))
    p02 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w2, axis=0))
    p03 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w3, axis=0))

    p10 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w0, axis=0))
    p11 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w1, axis=0))
    p12 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w2, axis=0))
    p13 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w3, axis=0))

    a00 = tl.load(SA_ptr + 0) + a_scale * p00
    a01 = tl.load(SA_ptr + 1) + a_scale * p01
    a02 = tl.load(SA_ptr + 2) + a_scale * p02
    a10 = tl.load(SA_ptr + 3) + a_scale * p10
    a11 = tl.load(SA_ptr + 4) + a_scale * p11
    a12 = tl.load(SA_ptr + 5) + a_scale * p12

    b0 = tl.load(SB_ptr + 0) + b_scale * p03
    b1 = tl.load(SB_ptr + 1) + b_scale * p13

    u = a00 * h0 + a10 * h1
    r0 = a01 * h0 + a11 * h1
    r1 = a02 * h0 + a12 * h1

    u_bf16 = u.to(tl.bfloat16).to(tl.float32)
    u_sq = tl.where(mask, u_bf16 * u_bf16, 0.0)
    u_rstd = tl.rsqrt(tl.sum(u_sq, axis=0) / D + RMS_EPS)
    rms_w = tl.load(RMS_W_ptr + offs, mask=mask, other=0.0)
    u_norm = (u_bf16 * u_rstd).to(tl.bfloat16).to(tl.float32) * rms_w

    tl.store(U_OUT_ptr + m * D + offs, u_norm.to(tl.bfloat16), mask=mask)
    tl.store(R_OUT_ptr + base + offs, r0, mask=mask)
    tl.store(R_OUT_ptr + base + D + offs, r1, mask=mask)
    tl.store(B_OUT_ptr + m * 2 + 0, b0)
    tl.store(B_OUT_ptr + m * 2 + 1, b1)


@triton.jit
def _rope_qknorm_kv_write_kernel(
    QKV_ptr,        # [K, 3 * H * HD] bf16
    FREQS_ptr,      # [L_max, HD//2, 2] fp32
    POS_ptr,        # [1] int32
    Q_OUT_ptr,      # [1, 1, K * H, HD] bf16
    KC_ptr,         # [1, L_max, K * H, HD] bf16
    VC_ptr,         # [1, L_max, K * H, HD] bf16
    H: tl.constexpr,
    HD: tl.constexpr,
    HALF_HD: tl.constexpr,
    K_TOTAL: tl.constexpr,
    STRIDE_KC_L: tl.constexpr,
    QK_EPS: tl.constexpr,
):
    gh = tl.program_id(0)
    k_idx = gh // H
    h_idx = gh % H
    pos = tl.load(POS_ptr)

    pair_offs = tl.arange(0, HALF_HD)
    even_offs = pair_offs * 2
    odd_offs = pair_offs * 2 + 1

    freq_base = pos * HD
    cos = tl.load(FREQS_ptr + freq_base + even_offs)
    sin = tl.load(FREQS_ptr + freq_base + odd_offs)

    D = H * HD
    qkv_row = k_idx * (3 * D)
    q_base = qkv_row + h_idx * HD
    k_base = qkv_row + D + h_idx * HD
    v_base = qkv_row + 2 * D + h_idx * HD

    q0 = tl.load(QKV_ptr + q_base + even_offs).to(tl.float32)
    q1 = tl.load(QKV_ptr + q_base + odd_offs).to(tl.float32)
    k0 = tl.load(QKV_ptr + k_base + even_offs).to(tl.float32)
    k1 = tl.load(QKV_ptr + k_base + odd_offs).to(tl.float32)

    qr0 = (q0 * cos - q1 * sin).to(tl.bfloat16).to(tl.float32)
    qr1 = (q1 * cos + q0 * sin).to(tl.bfloat16).to(tl.float32)
    kr0 = (k0 * cos - k1 * sin).to(tl.bfloat16).to(tl.float32)
    kr1 = (k1 * cos + k0 * sin).to(tl.bfloat16).to(tl.float32)

    q_rstd = tl.rsqrt((tl.sum(qr0 * qr0, axis=0) + tl.sum(qr1 * qr1, axis=0)) / HD + QK_EPS)
    k_rstd = tl.rsqrt((tl.sum(kr0 * kr0, axis=0) + tl.sum(kr1 * kr1, axis=0)) / HD + QK_EPS)

    qn0 = (qr0 * q_rstd).to(tl.bfloat16)
    qn1 = (qr1 * q_rstd).to(tl.bfloat16)
    kn0 = (kr0 * k_rstd).to(tl.bfloat16)
    kn1 = (kr1 * k_rstd).to(tl.bfloat16)

    q_out_base = gh * HD
    tl.store(Q_OUT_ptr + q_out_base + even_offs, qn0)
    tl.store(Q_OUT_ptr + q_out_base + odd_offs, qn1)

    kv_dst = pos * STRIDE_KC_L + gh * HD
    tl.store(KC_ptr + kv_dst + even_offs, kn0)
    tl.store(KC_ptr + kv_dst + odd_offs, kn1)

    full_offs = tl.arange(0, HD)
    v_val = tl.load(QKV_ptr + v_base + full_offs)
    tl.store(VC_ptr + kv_dst + full_offs, v_val)


@triton.jit
def _relu2_kernel(X_ptr, OUT_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(x, 0.0)
    y = 0.5 * r * r
    tl.store(OUT_ptr + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _prelude_post_kernel(
    R_IN_ptr, B_IN_ptr, Z_IN_ptr, RMS_W_ptr, P_OUT_ptr,
    D: tl.constexpr, BLOCK_D: tl.constexpr, RMS_EPS: tl.constexpr,
):
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    base = m * (2 * D)
    r0 = tl.load(R_IN_ptr + base + offs, mask=mask, other=0.0)
    r1 = tl.load(R_IN_ptr + base + D + offs, mask=mask, other=0.0)
    z = tl.load(Z_IN_ptr + m * D + offs, mask=mask, other=0.0).to(tl.float32)
    b0 = tl.load(B_IN_ptr + m * 2 + 0)
    b1 = tl.load(B_IN_ptr + m * 2 + 1)
    x0 = r0 + b0 * z
    x1 = r1 + b1 * z
    rms_w = tl.load(RMS_W_ptr + offs, mask=mask, other=0.0)
    rstd0 = tl.rsqrt(tl.sum(tl.where(mask, x0 * x0, 0.0), axis=0) / D + RMS_EPS)
    rstd1 = tl.rsqrt(tl.sum(tl.where(mask, x1 * x1, 0.0), axis=0) / D + RMS_EPS)
    p0 = x0 * rstd0 * rms_w
    p1 = x1 * rstd1 * rms_w
    tl.store(P_OUT_ptr + base + offs, p0.to(tl.bfloat16), mask=mask)
    tl.store(P_OUT_ptr + base + D + offs, p1.to(tl.bfloat16), mask=mask)


@triton.jit
def _init_core_inject_read_kernel(
    NOISE_ptr, STEP_ptr, DECAY_ptr, PROJ_ptr,
    LN_W_ptr, LN_B_ptr, W_AB_ptr, SA_ptr, AS_ptr, SB_ptr, BS_ptr, RMS_W_ptr,
    U_OUT_ptr, R_OUT_ptr, B_OUT_ptr,
    M: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    LN_EPS: tl.constexpr, RMS_EPS: tl.constexpr,
):
    m = tl.program_id(0)
    step = tl.load(STEP_ptr)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    init = tl.load(NOISE_ptr + (step * M + m) * D + offs, mask=mask, other=0.0)
    decay = tl.load(DECAY_ptr + offs, mask=mask, other=0.0)
    base = m * (2 * D)
    proj0 = tl.load(PROJ_ptr + base + offs, mask=mask, other=0.0)
    proj1 = tl.load(PROJ_ptr + base + D + offs, mask=mask, other=0.0)
    h0 = init * decay + proj0
    h1 = init * decay + proj1

    ln_w = tl.load(LN_W_ptr + offs, mask=mask, other=0.0)
    ln_b = tl.load(LN_B_ptr + offs, mask=mask, other=0.0)

    mean0 = tl.sum(h0, axis=0) / D
    diff0 = tl.where(mask, h0 - mean0, 0.0)
    var0 = tl.sum(diff0 * diff0, axis=0) / D
    n0 = diff0 * tl.rsqrt(var0 + LN_EPS) * ln_w + ln_b

    mean1 = tl.sum(h1, axis=0) / D
    diff1 = tl.where(mask, h1 - mean1, 0.0)
    var1 = tl.sum(diff1 * diff1, axis=0) / D
    n1 = diff1 * tl.rsqrt(var1 + LN_EPS) * ln_w + ln_b

    w0 = tl.load(W_AB_ptr + 0 * D + offs, mask=mask, other=0.0)
    w1 = tl.load(W_AB_ptr + 1 * D + offs, mask=mask, other=0.0)
    w2 = tl.load(W_AB_ptr + 2 * D + offs, mask=mask, other=0.0)
    w3 = tl.load(W_AB_ptr + 3 * D + offs, mask=mask, other=0.0)

    a_scale = tl.load(AS_ptr)
    b_scale = tl.load(BS_ptr)

    p00 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w0, axis=0))
    p01 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w1, axis=0))
    p02 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w2, axis=0))
    p03 = tl.extra.cuda.libdevice.tanh(tl.sum(n0 * w3, axis=0))

    p10 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w0, axis=0))
    p11 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w1, axis=0))
    p12 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w2, axis=0))
    p13 = tl.extra.cuda.libdevice.tanh(tl.sum(n1 * w3, axis=0))

    a00 = tl.load(SA_ptr + 0) + a_scale * p00
    a01 = tl.load(SA_ptr + 1) + a_scale * p01
    a02 = tl.load(SA_ptr + 2) + a_scale * p02
    a10 = tl.load(SA_ptr + 3) + a_scale * p10
    a11 = tl.load(SA_ptr + 4) + a_scale * p11
    a12 = tl.load(SA_ptr + 5) + a_scale * p12

    b0 = tl.load(SB_ptr + 0) + b_scale * p03
    b1 = tl.load(SB_ptr + 1) + b_scale * p13

    u = a00 * h0 + a10 * h1
    r0 = a01 * h0 + a11 * h1
    r1 = a02 * h0 + a12 * h1

    u_sq = tl.where(mask, u * u, 0.0)
    u_rstd = tl.rsqrt(tl.sum(u_sq, axis=0) / D + RMS_EPS)
    rms_w = tl.load(RMS_W_ptr + offs, mask=mask, other=0.0)
    u_norm = u * u_rstd * rms_w

    tl.store(U_OUT_ptr + m * D + offs, u_norm.to(tl.bfloat16), mask=mask)
    tl.store(R_OUT_ptr + base + offs, r0, mask=mask)
    tl.store(R_OUT_ptr + base + D + offs, r1, mask=mask)
    tl.store(B_OUT_ptr + m * 2 + 0, b0)
    tl.store(B_OUT_ptr + m * 2 + 1, b1)



@triton.jit
def _small_m_gemv_kernel(
    X_ptr, W_ptr, Y_ptr,
    N: tl.constexpr, K_IN: tl.constexpr, M: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    APPLY_RELU2: tl.constexpr,
):
    pid_n = tl.program_id(0)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if M >= 2:
        acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if M >= 3:
        acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k0 in range(0, K_IN, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(W_ptr + n_offs[:, None] * K_IN + k_offs[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
        x0 = tl.load(X_ptr + 0 * K_IN + k_offs).to(tl.float32)
        acc0 += tl.sum(w * x0[None, :], axis=1)
        if M >= 2:
            x1 = tl.load(X_ptr + 1 * K_IN + k_offs).to(tl.float32)
            acc1 += tl.sum(w * x1[None, :], axis=1)
        if M >= 3:
            x2 = tl.load(X_ptr + 2 * K_IN + k_offs).to(tl.float32)
            acc2 += tl.sum(w * x2[None, :], axis=1)

    if APPLY_RELU2:
        r0 = tl.maximum(acc0.to(tl.bfloat16).to(tl.float32), 0.0)
        acc0 = 0.5 * r0 * r0
        if M >= 2:
            r1 = tl.maximum(acc1.to(tl.bfloat16).to(tl.float32), 0.0)
            acc1 = 0.5 * r1 * r1
        if M >= 3:
            r2 = tl.maximum(acc2.to(tl.bfloat16).to(tl.float32), 0.0)
            acc2 = 0.5 * r2 * r2

    tl.store(Y_ptr + 0 * N + n_offs, acc0.to(tl.bfloat16), mask=n_mask)
    if M >= 2:
        tl.store(Y_ptr + 1 * N + n_offs, acc1.to(tl.bfloat16), mask=n_mask)
    if M >= 3:
        tl.store(Y_ptr + 2 * N + n_offs, acc2.to(tl.bfloat16), mask=n_mask)


def _fast_small_m_linear(x, w, out, apply_relu2=False):
    M, K_IN = x.shape
    N = w.shape[0]
    bn = 4 if N <= 2048 else 8
    bk = 256
    _small_m_gemv_kernel[(triton.cdiv(N, bn),)](
        x, w, out, N=N, K_IN=K_IN, M=M,
        BLOCK_N=bn, BLOCK_K=bk, APPLY_RELU2=apply_relu2,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# Packed Block Container
# ---------------------------------------------------------------------------

class PackedRouter:
    def __init__(self, hc):
        self.ln_w = hc.layer_norm.weight.detach().float().contiguous()
        self.ln_b = hc.layer_norm.bias.detach().float().contiguous()
        self.ln_eps = float(hc.layer_norm.eps)
        w_ab = torch.cat((hc.dynamic_alpha_fn.detach().float(),
                          hc.dynamic_beta_fn.detach().float().unsqueeze(1)), dim=1)
        self.w_ab_t = w_ab.T.contiguous()
        self.sa = hc.static_alpha.detach().float().contiguous()
        self.a_scale = hc.dynamic_alpha_scale.detach().float().contiguous()
        self.sb = hc.static_beta.detach().float().contiguous()
        self.b_scale = hc.dynamic_beta_scale.detach().float().contiguous()


class PackedBlock:
    def __init__(self, block):
        self.hc_attn = PackedRouter(block.hc_attn)
        self.hc_mlp = PackedRouter(block.hc_mlp)
        self.norm1_w = block.norm_1.weight.detach().float().contiguous()
        self.norm1_eps = float(block.norm_1.eps)
        self.norm2_w = block.norm_2.weight.detach().float().contiguous()
        self.norm2_eps = float(block.norm_2.eps)
        self.w_qkv = torch.cat((
            block.attn.c_q.weight.detach(),
            block.attn.c_k.weight.detach(),
            block.attn.c_v.weight.detach(),
        ), dim=0).to(torch.bfloat16).contiguous()
        self.w_o = block.attn.c_proj.weight.detach().to(torch.bfloat16).contiguous()
        self.w_fc = block.mlp.fc.weight.detach().to(torch.bfloat16).contiguous()
        self.w_proj = block.mlp.proj.weight.detach().to(torch.bfloat16).contiguous()


# ---------------------------------------------------------------------------
# Unified FastRecurloopEngine
# ---------------------------------------------------------------------------

class FastRecurloopEngine:
    def __init__(self, model, context, prefill_passes=2, decode_passes=2,
                 decode_feedback=True, T=8, use_cudagraph=True, max_capacity=None):
        self.model = model
        self.base = model.base
        self.context = context
        self.prefill_passes = prefill_passes
        self.decode_passes = decode_passes
        self.decode_feedback = decode_feedback
        self.T = T
        self.use_cudagraph = use_cudagraph
        self.D = self.base.config.n_embd
        self.BLOCK_D = triton.next_power_of_2(self.D)
        self.H = self.base.config.num_attention_heads
        self.HD = self.D // self.H
        self.QK_EPS = float(torch.finfo(torch.float32).eps)
        self.norm_eps = float(self.model.config.norm_eps)
        self.emb_scale = float(self.base.emb_scale)
        self.logit_scale = float(self.base.config.init.logit_scale)

        b = self.base
        self.prelude = [PackedBlock(blk) for blk in b.transformer.prelude]
        self.core = [PackedBlock(blk) for blk in b.transformer.core_block]
        self.coda = [PackedBlock(blk) for blk in b.transformer.coda]
        self.nslots = len(self.prelude) + self.T * len(self.core) + len(self.coda)

        self.ln_prelude_w = b.transformer.ln_prelude.weight.detach().float().contiguous()
        self.ln_prelude_eps = float(b.transformer.ln_prelude.eps)
        self.ln_f_w = b.transformer.ln_f.weight.detach().float().contiguous()
        self.ln_f_eps = float(b.transformer.ln_f.eps)

        inject = b.transformer.adapter
        dt = F.softplus(inject.dt_bias.detach().float())
        self.dt = dt.contiguous()
        self.decay = torch.exp(-dt * torch.exp(inject.A_log.detach().float())).contiguous()
        self.w_B = inject.B.detach().to(torch.bfloat16).contiguous()
        self.w_C = b.transformer.C.weight.detach().to(torch.bfloat16).contiguous()
        self.w_U = model.U.weight.detach().to(torch.bfloat16).contiguous()
        self.w_G = model.G.weight.detach().to(torch.bfloat16).contiguous()
        # Keep wte in fp32 to match native F.embedding output dtype!
        self.w_wte = b.transformer.wte.weight.detach().float().contiguous()
        self.w_lm_head = b.lm_head.weight.detach().to(torch.bfloat16).contiguous()

        self.freqs_cis = b.freqs_cis[0, :, 0].detach().float().contiguous()

        self.capacity = max_capacity if max_capacity is not None else min(context, 2048)
        num_sms = torch.cuda.get_device_properties(0).multi_processor_count
        split_cap = 2 if self.capacity <= 1536 else 4
        self.num_splits = max(1, min(num_sms // (self.decode_passes * self.H), split_cap))
        self.max_new = 512
        self._alloc_static_buffers()
        self.graph = None
        self.graph_captured = False

    def _alloc_static_buffers(self):
        K = self.decode_passes
        D, H, HD = self.D, self.H, self.HD
        self.k_caches = [
            torch.zeros((1, self.capacity, K * H, HD), dtype=torch.bfloat16, device="cuda")
            for _ in range(self.nslots)
        ]
        self.v_caches = [
            torch.zeros((1, self.capacity, K * H, HD), dtype=torch.bfloat16, device="cuda")
            for _ in range(self.nslots)
        ]
        self.token_gpu = torch.zeros((1,), dtype=torch.long, device="cuda")
        self.prev_token_gpu = torch.zeros((1,), dtype=torch.long, device="cuda")
        self.pos_gpu = torch.zeros((1,), dtype=torch.int32, device="cuda")
        self.seqlens_plus_1 = torch.ones((1,), dtype=torch.int32, device="cuda")
        self.step_idx_gpu = torch.zeros((1,), dtype=torch.int32, device="cuda")
        self.prev_h = torch.zeros((K, D), dtype=torch.bfloat16, device="cuda")
        self.noise_buf = torch.zeros((self.max_new + 8, K, D), dtype=torch.float32, device="cuda")
        self.logits_out = torch.zeros((1, self.w_lm_head.shape[0]), dtype=torch.float32, device="cuda")

        self.u_buf = torch.empty((K, D), dtype=torch.bfloat16, device="cuda")
        self.r_buf = torch.empty((K, 2, D), dtype=torch.float32, device="cuda")
        self.b_buf = torch.empty((K, 2), dtype=torch.float32, device="cuda")
        self.q_buf = torch.empty((1, 1, K * H, HD), dtype=torch.bfloat16, device="cuda")
        self.p_buf = torch.empty((K, 2, D), dtype=torch.bfloat16, device="cuda")
        self.x_buf_fp32 = torch.empty((K, 2, D), dtype=torch.float32, device="cuda")
        self.x_buf_bf16 = torch.empty((K, 2, D), dtype=torch.bfloat16, device="cuda")
        self.h_buf = torch.empty((K, D), dtype=torch.bfloat16, device="cuda")
        self.mlp_mid = torch.empty((K, self.prelude[0].w_fc.shape[0]), dtype=torch.bfloat16, device="cuda")
        self.qkv_buf = torch.empty((K, 3 * D), dtype=torch.bfloat16, device="cuda")
        self.z_buf = torch.empty((K, D), dtype=torch.bfloat16, device="cuda")

    def initial(self, length, seed):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(int(seed))
            torch.cuda.manual_seed(int(seed))
            template = torch.empty((1, length, self.D), dtype=torch.float32, device="cuda")
            return self.base.initialize_state(template)

    def _prefill_block(self, x, blk, freqs, slot_idx, cache_pass_idx):
        # Match native autocast exactly: residual keeps x.dtype (fp32 in prelude/core, bf16 in coda)
        in_dtype = x.dtype
        h = x.float()
        normal = F.layer_norm(h, (self.D,), blk.hc_attn.ln_w, blk.hc_attn.ln_b, blk.hc_attn.ln_eps)
        proj = normal @ blk.hc_attn.w_ab_t.T
        alpha = blk.hc_attn.sa + blk.hc_attn.a_scale * torch.tanh(proj[..., :3])
        beta = blk.hc_attn.sb + blk.hc_attn.b_scale * torch.tanh(proj[..., 3])
        mixed = alpha.transpose(-1, -2) @ h
        u = mixed[..., 0, :].to(in_dtype)
        res = mixed[..., 1:, :]

        u_f = u.float()
        u_n = ((u_f * torch.rsqrt(u_f.pow(2).mean(-1, keepdim=True) + blk.norm1_eps)).to(in_dtype).float() * blk.norm1_w).to(torch.bfloat16)
        qkv = F.linear(u_n, blk.w_qkv)
        L = qkv.shape[1]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(1, L, self.H, self.HD)
        k = k.view(1, L, self.H, self.HD)
        v = v.view(1, L, self.H, self.HD)

        qk_r2 = torch.cat((q, k), dim=2).unflatten(-1, (-1, 2)).float()
        fc = freqs[None, :L, None, :, :]
        rot = torch.stack((
            qk_r2[..., 0] * fc[..., 0] - qk_r2[..., 1] * fc[..., 1],
            qk_r2[..., 1] * fc[..., 0] + qk_r2[..., 0] * fc[..., 1],
        ), dim=-1).flatten(3).to(torch.bfloat16)
        q, k = rot.split(self.H, dim=2)
        q = F.rms_norm(q, (self.HD,), eps=self.QK_EPS)
        k = F.rms_norm(k, (self.HD,), eps=self.QK_EPS)

        if cache_pass_idx >= 0:
            h0 = cache_pass_idx * self.H
            self.k_caches[slot_idx][0, :L, h0:h0 + self.H].copy_(k[0])
            self.v_caches[slot_idx][0, :L, h0:h0 + self.H].copy_(v[0])

        from flash_attn import flash_attn_func
        y = flash_attn_func(q, k, v, causal=True).reshape(1, L, self.D)
        z = F.linear(y, blk.w_o)
        x = (res + beta.unsqueeze(-1) * z.float().unsqueeze(-2)).to(in_dtype)

        h = x.float()
        normal = F.layer_norm(h, (self.D,), blk.hc_mlp.ln_w, blk.hc_mlp.ln_b, blk.hc_mlp.ln_eps)
        proj = normal @ blk.hc_mlp.w_ab_t.T
        alpha = blk.hc_mlp.sa + blk.hc_mlp.a_scale * torch.tanh(proj[..., :3])
        beta = blk.hc_mlp.sb + blk.hc_mlp.b_scale * torch.tanh(proj[..., 3])
        mixed = alpha.transpose(-1, -2) @ h
        u = mixed[..., 0, :].to(in_dtype)
        res = mixed[..., 1:, :]

        u_f = u.float()
        u_n = ((u_f * torch.rsqrt(u_f.pow(2).mean(-1, keepdim=True) + blk.norm2_eps)).to(in_dtype).float() * blk.norm2_w).to(torch.bfloat16)
        mid = F.relu(F.linear(u_n, blk.w_fc)).float().pow(2).mul(0.5).to(torch.bfloat16)
        z = F.linear(mid, blk.w_proj)
        return (res + beta.unsqueeze(-1) * z.float().unsqueeze(-2)).to(in_dtype)

    def _prefill_trunk(self, z, init, cache_pass_idx):
        slot = 0
        x = z  # fp32
        for blk in self.prelude:
            x = self._prefill_block(x, blk, self.freqs_cis, slot, cache_pass_idx)
            slot += 1
        xf = x.float()
        P = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.ln_prelude_eps) * self.ln_prelude_w).to(torch.bfloat16)
        proj = self.dt * F.linear(P, self.w_B).float()
        x = torch.stack((init, init), dim=-2)  # fp32
        for _ in range(self.T):
            x = x * self.decay + proj  # fp32
            for blk in self.core:
                x = self._prefill_block(x, blk, self.freqs_cis, slot, cache_pass_idx)
                slot += 1
        x = F.linear(x.to(torch.bfloat16), self.w_C)  # bf16 (matches native autocast C(x)!)
        for blk in self.coda:
            x = self._prefill_block(x, blk, self.freqs_cis, slot, cache_pass_idx)
            slot += 1
        s = x.sum(-2)
        sf = s.float()
        h = ((sf * torch.rsqrt(sf.pow(2).mean(-1, keepdim=True) + self.ln_f_eps)).to(torch.bfloat16).float() * self.ln_f_w).to(torch.bfloat16)
        return h

    def _fuse_prefill(self, e, prev_h, boundary):
        # e is fp32 (matching native wte), prev_h is bf16
        en = F.rms_norm(e, (self.D,), eps=self.norm_eps).to(torch.bfloat16)
        g = F.linear(en, self.w_G).sigmoid()
        f = F.rms_norm(F.linear(prev_h.to(torch.bfloat16), self.w_U) * g, (self.D,), eps=self.norm_eps)
        scale = e.float().square().mean(-1, keepdim=True).add(self.norm_eps).sqrt()
        f = (f * scale.to(f.dtype)).masked_fill(boundary.unsqueeze(-1), 0)
        return torch.stack((e, e + 0.3 * f.float()), dim=-2)  # fp32!

    @torch.inference_mode()
    def prefill(self, ids_list, max_new=64, update_base=0):
        L = len(ids_list)
        if L + max_new + 8 > self.capacity or max_new > self.max_new:
            self.capacity = max(self.capacity, L + max_new + 8)
            self.max_new = max(self.max_new, max_new + 8)
            num_sms = torch.cuda.get_device_properties(0).multi_processor_count
            split_cap = 2 if self.capacity <= 1536 else 4
            self.num_splits = max(1, min(num_sms // (self.decode_passes * self.H), split_cap))
            self._alloc_static_buffers()
            self.graph = None
            self.graph_captured = False

        ids = torch.tensor([ids_list], device="cuda", dtype=torch.long)
        e = F.embedding(ids, self.w_wte) * self.emb_scale  # [1, L, D] fp32
        prev_h = None
        last_hiddens = []
        for pi in range(self.prefill_passes):
            if prev_h is None:
                z = torch.stack((e, e), dim=-2)
            else:
                previous = torch.cat((torch.zeros_like(prev_h[:, :1]), prev_h[:, :-1]), dim=1)
                boundary = torch.zeros_like(ids, dtype=torch.bool)
                boundary[:, 0] = True
                boundary[:, 1:] = ids[:, :-1].eq(1)
                z = self._fuse_prefill(e, previous, boundary)
            init = self.initial(L, 42 + update_base * 100003 + pi * 1009)
            if self.decode_passes == 1:
                cache_idx = 0 if pi == self.prefill_passes - 1 else -1
            else:
                cache_idx = pi
            prev_h = self._prefill_trunk(z, init, cache_idx)
            last_hiddens.append(prev_h[0, -1])

        if self.decode_passes == 1:
            self.prev_h[0].copy_(last_hiddens[-1])
            seed_pi = 0 if not self.decode_feedback else 1
            n0 = self.initial(max_new + 4, 42 + (update_base + 1) * 100003 + seed_pi * 1009)[0]
            self.noise_buf[:max_new + 4, 0].copy_(n0)
        else:
            for pi in range(self.decode_passes):
                self.prev_h[pi].copy_(last_hiddens[pi])
                ni = self.initial(max_new + 4, 42 + (update_base + 1) * 100003 + pi * 1009)[0]
                self.noise_buf[:max_new + 4, pi].copy_(ni)

        self.prev_token_gpu.fill_(ids_list[-1])
        self.pos_gpu.fill_(L)
        self.seqlens_plus_1.fill_(L + 1)
        self.step_idx_gpu.fill_(0)
        logits = (F.linear(last_hiddens[-1].unsqueeze(0).to(torch.bfloat16), self.w_lm_head).float() * self.logit_scale)
        return logits

    def _run_block_body(self, blk, slot_idx, next_hc=None, next_norm_w=None, next_norm_eps=None,
                        inject_decay=None, inject_proj=None, bf16_res=False):
        K, D, H, HD = self.decode_passes, self.D, self.H, self.HD
        qkv = F.linear(self.u_buf, blk.w_qkv)
        _rope_qknorm_kv_write_kernel[(K * H,)](
            qkv, self.freqs_cis, self.pos_gpu, self.q_buf,
            self.k_caches[slot_idx], self.v_caches[slot_idx],
            H=H, HD=HD, HALF_HD=HD // 2, K_TOTAL=K,
            STRIDE_KC_L=K * H * HD, QK_EPS=self.QK_EPS,
            num_warps=4,
        )
        y = flash_attn_with_kvcache(
            self.q_buf, self.k_caches[slot_idx], self.v_caches[slot_idx],
            cache_seqlens=self.seqlens_plus_1, causal=False, num_splits=self.num_splits,
        )
        z_attn = F.linear(y.view(K, D), blk.w_o)

        wr_kernel = _hc_write_read_rmsnorm_bf16res_kernel if bf16_res else _hc_write_read_rmsnorm_kernel
        wr_kernel[(K,)](
            self.r_buf, self.b_buf, z_attn,
            blk.hc_mlp.ln_w, blk.hc_mlp.ln_b, blk.hc_mlp.w_ab_t,
            blk.hc_mlp.sa, blk.hc_mlp.a_scale, blk.hc_mlp.sb, blk.hc_mlp.b_scale,
            blk.norm2_w,
            self.u_buf, self.r_buf, self.b_buf,
            D=D, BLOCK_D=self.BLOCK_D, LN_EPS=blk.hc_mlp.ln_eps, RMS_EPS=blk.norm2_eps,
            num_warps=4,
        )

        fc_out = F.linear(self.u_buf, blk.w_fc)
        n_elem = fc_out.numel()
        _relu2_kernel[(triton.cdiv(n_elem, 256),)](fc_out, self.mlp_mid, n_elem, BLOCK=256, num_warps=4)
        z_mlp = F.linear(self.mlp_mid, blk.w_proj)

        if next_hc is not None:
            if inject_decay is not None:
                _hc_write_inject_read_rmsnorm_kernel[(K,)](
                    self.r_buf, self.b_buf, z_mlp,
                    inject_decay, inject_proj,
                    next_hc.ln_w, next_hc.ln_b, next_hc.w_ab_t,
                    next_hc.sa, next_hc.a_scale, next_hc.sb, next_hc.b_scale,
                    next_norm_w,
                    self.u_buf, self.r_buf, self.b_buf,
                    D=D, BLOCK_D=self.BLOCK_D, LN_EPS=next_hc.ln_eps, RMS_EPS=next_norm_eps,
                    num_warps=4,
                )
            else:
                wr_kernel[(K,)](
                    self.r_buf, self.b_buf, z_mlp,
                    next_hc.ln_w, next_hc.ln_b, next_hc.w_ab_t,
                    next_hc.sa, next_hc.a_scale, next_hc.sb, next_hc.b_scale,
                    next_norm_w,
                    self.u_buf, self.r_buf, self.b_buf,
                    D=D, BLOCK_D=self.BLOCK_D, LN_EPS=next_hc.ln_eps, RMS_EPS=next_norm_eps,
                    num_warps=4,
                )
        return z_mlp

    def _decode_step_body(self):
        K, D = self.decode_passes, self.D
        e = F.embedding(self.token_gpu, self.w_wte) * self.emb_scale  # [1, D] fp32
        if K == 1 and not self.decode_feedback:
            self.x_buf_fp32[0, 0].copy_(e[0])
            self.x_buf_fp32[0, 1].copy_(e[0])
        else:
            en = F.rms_norm(e, (D,), eps=self.norm_eps).to(torch.bfloat16)
            g = F.linear(en, self.w_G).sigmoid()
            scale = e.square().mean(-1, keepdim=True).add(self.norm_eps).sqrt().to(torch.bfloat16)
            keep_mask = (1.0 - self.prev_token_gpu.eq(1).to(torch.bfloat16)).unsqueeze(-1)
            if K == 1:
                f = (F.rms_norm(F.linear(self.prev_h, self.w_U) * g, (D,), eps=self.norm_eps) * scale * keep_mask).float()
                self.x_buf_fp32[0, 0].copy_(e[0])
                self.x_buf_fp32[0, 1].copy_(e[0] + 0.3 * f[0])
            else:
                f_rest = (F.rms_norm(F.linear(self.prev_h[:K - 1], self.w_U) * g, (D,), eps=self.norm_eps) * scale * keep_mask).float()
                self.x_buf_fp32[:, 0].copy_(e.expand(K, D))
                self.x_buf_fp32[0, 1].copy_(e[0])
                self.x_buf_fp32[1:, 1].copy_(e + 0.3 * f_rest)

        # Prelude (fp32 residual stream)
        slot = 0
        blk0 = self.prelude[0]
        _hc_read_rmsnorm_kernel[(K,)](
            self.x_buf_fp32, blk0.hc_attn.ln_w, blk0.hc_attn.ln_b, blk0.hc_attn.w_ab_t,
            blk0.hc_attn.sa, blk0.hc_attn.a_scale, blk0.hc_attn.sb, blk0.hc_attn.b_scale,
            blk0.norm1_w, self.u_buf, self.r_buf, self.b_buf,
            D=D, BLOCK_D=self.BLOCK_D, LN_EPS=blk0.hc_attn.ln_eps, RMS_EPS=blk0.norm1_eps,
            num_warps=4,
        )
        n_pre = len(self.prelude)
        for i, blk in enumerate(self.prelude):
            nxt = self.prelude[i + 1] if i + 1 < n_pre else None
            z_mlp = self._run_block_body(
                blk, slot,
                next_hc=nxt.hc_attn if nxt else None,
                next_norm_w=nxt.norm1_w if nxt else None,
                next_norm_eps=nxt.norm1_eps if nxt else None,
                bf16_res=False,
            )
            slot += 1

        _prelude_post_kernel[(K,)](
            self.r_buf, self.b_buf, z_mlp, self.ln_prelude_w, self.p_buf,
            D=D, BLOCK_D=self.BLOCK_D, RMS_EPS=self.ln_prelude_eps,
            num_warps=4,
        )
        proj = F.linear(self.p_buf.view(2 * K, D), self.w_B).float().view(K, 2, D) * self.dt

        # Core x T (fp32 residual stream)
        n_core = len(self.core)
        c0 = self.core[0]
        _init_core_inject_read_kernel[(K,)](
            self.noise_buf, self.step_idx_gpu, self.decay, proj,
            c0.hc_attn.ln_w, c0.hc_attn.ln_b, c0.hc_attn.w_ab_t,
            c0.hc_attn.sa, c0.hc_attn.a_scale, c0.hc_attn.sb, c0.hc_attn.b_scale,
            c0.norm1_w, self.u_buf, self.r_buf, self.b_buf,
            M=K, D=D, BLOCK_D=self.BLOCK_D, LN_EPS=c0.hc_attn.ln_eps, RMS_EPS=c0.norm1_eps,
            num_warps=4,
        )
        for t in range(self.T):
            for i, blk in enumerate(self.core):
                if i + 1 < n_core:
                    nxt = self.core[i + 1]
                    z_mlp = self._run_block_body(
                        blk, slot,
                        next_hc=nxt.hc_attn, next_norm_w=nxt.norm1_w, next_norm_eps=nxt.norm1_eps,
                        bf16_res=False,
                    )
                elif t + 1 < self.T:
                    z_mlp = self._run_block_body(
                        blk, slot,
                        next_hc=c0.hc_attn, next_norm_w=c0.norm1_w, next_norm_eps=c0.norm1_eps,
                        inject_decay=self.decay, inject_proj=proj, bf16_res=False,
                    )
                else:
                    z_mlp = self._run_block_body(blk, slot, bf16_res=False)
                slot += 1

        # End of Core -> C(x) (outputs bf16, so Coda has bf16 residual stream)
        _hc_write_bf16_kernel[(K,)](self.r_buf, self.b_buf, z_mlp, self.x_buf_bf16, D=D, BLOCK_D=self.BLOCK_D, num_warps=4)
        x_c = F.linear(self.x_buf_bf16.view(2 * K, D), self.w_C).view(K, 2, D)

        # Coda (bf16 residual stream matching native C(x) output)
        d0 = self.coda[0]
        _hc_read_rmsnorm_kernel[(K,)](
            x_c, d0.hc_attn.ln_w, d0.hc_attn.ln_b, d0.hc_attn.w_ab_t,
            d0.hc_attn.sa, d0.hc_attn.a_scale, d0.hc_attn.sb, d0.hc_attn.b_scale,
            d0.norm1_w, self.u_buf, self.r_buf, self.b_buf,
            D=D, BLOCK_D=self.BLOCK_D, LN_EPS=d0.hc_attn.ln_eps, RMS_EPS=d0.norm1_eps,
            num_warps=4,
        )
        n_coda = len(self.coda)
        for i, blk in enumerate(self.coda):
            nxt = self.coda[i + 1] if i + 1 < n_coda else None
            z_mlp = self._run_block_body(
                blk, slot,
                next_hc=nxt.hc_attn if nxt else None,
                next_norm_w=nxt.norm1_w if nxt else None,
                next_norm_eps=nxt.norm1_eps if nxt else None,
                bf16_res=True,
            )
            slot += 1

        _hc_write_sum_rmsnorm_kernel[(K,)](
            self.r_buf, self.b_buf, z_mlp, self.ln_f_w, self.h_buf,
            D=D, BLOCK_D=self.BLOCK_D, RMS_EPS=self.ln_f_eps,
            num_warps=4,
        )

        # LM Head ONLY on final pass K-1
        logits = F.linear(self.h_buf[K - 1:K], self.w_lm_head).float() * self.logit_scale
        self.logits_out.copy_(logits)

        self.prev_h.copy_(self.h_buf)
        self.prev_token_gpu.copy_(self.token_gpu)
        self.pos_gpu.add_(1)
        self.seqlens_plus_1.add_(1)
        self.step_idx_gpu.add_(1)

    @torch.inference_mode()
    def warmup_and_capture(self):
        if not self.use_cudagraph or self.graph_captured:
            return
        saved = (
            self.prev_h.clone(),
            self.prev_token_gpu.clone(),
            self.pos_gpu.clone(),
            self.seqlens_plus_1.clone(),
            self.step_idx_gpu.clone(),
        )
        for _ in range(3):
            self.pos_gpu.copy_(saved[2])
            self.seqlens_plus_1.copy_(saved[3])
            self.step_idx_gpu.copy_(saved[4])
            self._decode_step_body()
        torch.cuda.synchronize()

        self.pos_gpu.copy_(saved[2])
        self.seqlens_plus_1.copy_(saved[3])
        self.step_idx_gpu.copy_(saved[4])
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._decode_step_body()
        torch.cuda.synchronize()
        self.graph_captured = True

        self.prev_h.copy_(saved[0])
        self.prev_token_gpu.copy_(saved[1])
        self.pos_gpu.copy_(saved[2])
        self.seqlens_plus_1.copy_(saved[3])
        self.step_idx_gpu.copy_(saved[4])

    @torch.inference_mode()
    def step(self, token_tensor):
        self.token_gpu.copy_(token_tensor.view(1))
        if self.use_cudagraph:
            if not self.graph_captured:
                self.warmup_and_capture()
            self.graph.replay()
        else:
            self._decode_step_body()
        return self.logits_out
