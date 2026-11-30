# -*- coding: utf-8 -*-
"""
QIFICON v13: v12c plus two structural options, found by the icon_linear control.

ICON with this exact linear attention (non-spiking, post-LN, GELU) reaches val
rel-L2 0.013. The v12c continuous twin reaches 0.030 and the spiking v12c
0.039. So the gap lives in the spike-driven block design, not in the attention
and not in spiking itself. v13 tests the two differences:

  v13b  QIFICON_POST_NORM=1  Normalise the residual (membrane) stream after each
        residual add, as ICON's post-LN does, with the same PTBN (LN -> BN)
        normalisation. At inference it is BN, a per-channel affine on the
        membrane (a per-channel gain/leak), folded into the next neurons.
  v13a  QIFICON_D_IN=8, QIFICON_B_INIT_HID  Transfer function of the synapse-input
        neurons: D_in spike levels on sn_in (attention and MLP) and sn_v (less
        clipping of the membrane range), and a lower initial rheobase for the MLP
        hidden neurons (less dead zone).

Both default to v12c behaviour (POST_NORM=0, D_IN=4, B_INIT_HID=0.5).

---------------------------------------------------------------------------
v12c notes
---------------------------------------------------------------------------
QIFICON v12c: v12 with standard (SDT-style) BatchNorm in PTBN.

v12 normalised each prompt by its own statistics in training (bad train/eval
mismatch). v12b normalised with running statistics and no gradient through
them. That was consistent, but once BN outweighed LN (theta_p < 0.6) the
membrane scale drifted, the firing rate rose from 0.17 to 0.31, and
validation fell apart in both the spiking and the continuous run.

v12c uses ordinary BatchNorm: training normalises with the batch statistics
pooled over all prompts and tokens of the batch (lax.pmean over the vmapped
batch axis), with gradients through them. Inference uses running statistics,
which are recalibrated on training batches before evaluation ("precise BN").
The LN -> BN blend runs over 80% of training. At inference BN is still a
per-channel affine that folds into each QIF neuron's gain and rheobase.

---------------------------------------------------------------------------
v12b notes
---------------------------------------------------------------------------
QIFICON v12b: v12 with train/eval-consistent BatchNorm.

v12 trained PTBN's BN branch with per-prompt batch statistics (the batch is
vmapped one prompt at a time, so each prompt was normalised by its own 1700
tokens) and evaluated with running averages over prompts. v12 and its
continuous twin both reached a train MSE below v11's while validation was 3x
worse. v12b normalises with the running statistics in the forward pass in
training too (as at inference). Those statistics are pooled over the whole
batch (E[x], E[x^2]) and updated with momentum from each batch, without a
gradient through them (the scheme of EMA / online normalisation). Training and
inference therefore see the same operation, and it is still a per-channel
affine that folds into each QIF neuron's gain and rheobase. When theta_p
reaches 0, a static `pure_bn` path skips the LayerNorm branch (speed only).

---------------------------------------------------------------------------
v12 notes
---------------------------------------------------------------------------
QIFICON v12: spike-driven in the Spike-driven Transformer V1/V3 sense, trained better.

Purity (matches Yao et al. SDT V1, NeurIPS 2023; SDT V3 / E-SpikeFormer SFA):
  * PTBN membrane normalisation (QIFICON_PTBN=1). Training blends per-token
    LayerNorm into BatchNorm, theta_p*LN + (1-theta_p)*BN with theta_p 1 -> 0
    (Decision SpikeFormer, CVPR 2025). The last half of training and inference
    are pure BN with running statistics. At inference that is a per-channel
    affine a*x + c, which folds into each QIF neuron's rheobase and drive gain
    (time constant): count = round(D*sqrt(relu(a*(x - b')))). No per-token
    statistics are computed at inference.
  * Division-free attention (QIFICON_NODIV=1). v6-v11 divided each row by its
    data-dependent key mass. v12 scales each run by the static constant
    1/N_vis(run), the number of keys the ICON mask lets that run see, like
    E-SDSA's `scale`, which is reparameterised into the neuron threshold.

Training (the forward pass is always the exact integer QIF count):
  * Surrogate "rate_et" (QIFICON_SURR). The backward is the derivative of the
    unrounded QIF rate D*sqrt(relu(u-b)), i.e. straight-through only the
    rounding (as SFA / STE). The slope is capped at rheobase, and there are
    exponential tails below rheobase and above saturation (in the spirit of
    ReLSG-ET, arXiv 2604.25688), so silent and saturated neurons keep learning.
  * Random initial QIF phase during training (QIFICON_DITHER=1). The window
    starts at phase theta ~ U(0,1) instead of 1/2, so n = floor(r + theta)
    and E[n] = r exactly: the straight-through gradient is unbiased. theta
    comes from a per-call uniform offset plus a Weyl sequence over neuron
    indices (each theta is exactly U(0,1), at almost no cost). The last 20%
    of steps and all inference use theta = 1/2 (half phase = round).

---------------------------------------------------------------------------
v11 notes
---------------------------------------------------------------------------
QIFICON v11: v10 (fast, every synapse spike-driven) with targeted spike precision.

The trained v10 checkpoint showed its quantisers never left their init: every
input rheobase stayed near b = 0.5 and every membrane LayerNorm gain near 1.
For a unit-Gaussian membrane that code (signed, round, D=4) keeps 11.5 dB
SQNR: 39% of inputs fall in the dead zone and 20% saturate. v11 changes only
the operating point and the spike window of chosen populations:

1. Synaptic-input populations (sn_in in the attention and MLP blocks, sn_v,
   sn_o) start at b = 0.05 and membrane gain 0.4 (QIFICON_B_INIT_IN,
   QIFICON_LN_INIT_IN): 14.4 dB at D=4 for about 15% more spikes. Q/K keep
   b = 0.5 (v10 learned them sparser, which keeps attention selective) and the
   MLP hidden layer keeps b = 0.5 (it is the nonlinearity).
2. sn_o, the attention output that feeds W_o, gets D_o = 8 (QIFICON_D_O).
   This is where v10 lost most against v9. W_o's binary unroll uses D_o spike
   planes. On hardware this is a population with tau_o = tau * D / D_o in the
   same window.
3. Place cells get D_place = 16 (QIFICON_D_PLACE), so the learned shifted
   kernel is not a coarse 5-level staircase.
4. Diagnostics only: QIFICON_CONT_GROUPS=attn_in,q,k,v,o,mlp_in,hidden,place
   replaces the named groups' integer counts by the unquantised QIF rate
   D*sqrt(relu(u-b)), to measure how much accuracy each quantiser costs.
   The training script refuses to run with it set.

Rates are normalised per population by its own D (stats "capacity").

---------------------------------------------------------------------------
v10 notes
---------------------------------------------------------------------------
QIFICON v10: v9 made fully spike-driven again and fast again.

Changes from v9 (the math of the attention operator is unchanged):

A. Run-level exact block attention (QIFICON_FAST_ATTN=1). The ICON prompt is
   a fixed sequence of contiguous runs (pair p, role r) of equal length (the
   grid). v9 built [N, pairs, H, d] one-hot broadcasts and read all 2P states
   for every token, then selected one. With d = 128 features per head that
   tensor traffic made the step 42 ms. v10 reshapes tokens to
   [runs, len, H, d], forms one K^T V state per run with a batched matmul,
   mixes run states with a static 0/1 visibility matrix (the ICON mask at run
   granularity), and lets each run read only its own state. Same numbers,
   exact, no wasted reads. If the runs are not all the same length it falls
   back to the v9 kernel.

B. Spiking W_o input (QIFICON_ANALOG_O=0). The attention ratio goes through a
   signed, half-phase ON/OFF QIF (LayerNorm membrane, counts in {-D..D})
   before W_o, so every synaptic layer again takes only spike counts.

C. Spiking place cells (QIFICON_PLACE_SPIKE=1). Each place feature is the
   count of a place cell, round(D * phi), trained with a straight-through
   gradient. The per-head gain is a synaptic weight on the key-side place
   spikes. The attention kernel is then spike x spike for both the content
   and the position part.

---------------------------------------------------------------------------
v9 notes
---------------------------------------------------------------------------
QIFICON v9: v6 (D=4 exact QIF, spike-only synapses) plus four accuracy fixes
that keep the GPU cost of v6.

v6 lost accuracy in four places. Each fix below has its own env switch so it
can be ablated.

1. Half-phase QIF start (QIFICON_HALF_PHASE=1). With I0 = 1/4 - b the QIF is
   tau dV/dt = (V - 1/2)^2 + (u - b). Starting the window at V(0) = 1/2
   (phase 0) instead of V = -inf (phase -pi/2), the k-th spike comes at
   (k - 1/2) * pi * tau / sqrt(u - b), so the exact count is
   round(D * sqrt(relu(u - b))) instead of floor(...). The quantisation
   error becomes zero-mean, which matches the smooth surrogate. Below
   rheobase, V = 1/2 sits between the stable and unstable fixed points, so
   the neuron stays silent.

2. ON/OFF (signed) QIF populations (QIFICON_SIGNED=1). v6 coded only
   u > b; the negative half of every LayerNorm membrane was lost. v9 pairs
   each channel with an OFF neuron that counts -u. Synapses receive the
   integer n_on - n_off in {-D..D} (+W for ON, -W for OFF, still
   accumulate-only). The Q and K features are the nonnegative pair
   [n_on, n_off], so the attention kernel stays nonnegative. V is signed.
   Background: ternary spikes (Guo et al., AAAI 2024) and hybrid
   binary/ternary neurons (A2OS2A, CVPR 2025).

3. Place-cell positional kernel in the attention (QIFICON_POS_P=64).
   Row-normalised linear attention on counts has rank <= d per head and
   cannot form the sharp, shifted stencils a Burgers solution operator
   needs (u(x,T) depends on the IC near x - u t). Each head also gets P
   nonnegative periodic Gaussian place features at fixed centres. Keys use
   phi(x_j); queries use phi(x_i - s_h) with a learned shift s_h, width
   sigma_h and gain g_h. So K_pos(x_i, x_j) ~ g_h exp(-(x_i - s_h - x_j)^2
   / 4 sigma_h^2), a positive, shiftable local kernel. It is concatenated to
   the spike features, so the exact ICON block mask and the O(N d^2) cost are
   unchanged. Head widths are initialised multiscale. The position
   factors are static constants of the token position, not activations.
   Background: locality bias for spiking attention (LRF-Dyn, arXiv:2603.19290;
   LSFormer, arXiv:2605.13887); linear attention plus a local path for PDE
   operators (LLT, arXiv:2607.07718).

4. No re-quantisation of the attention output (QIFICON_ANALOG_O=1). v6 put
   the attention output (a ratio of accumulated spike counts) through
   another D=4 one-sided QIF before W_o. By linearity,
       W_o sum_j a_ij v_j = sum_j a_ij (W_o v_j),
   so feeding the ratio straight into W_o equals routing each value spike's
   synaptic current to the query membrane with weight a_ij. The energy model
   charges this conservatively as dense MACs (see analog_macs_total).

Everything else is v6: exact integer forward and a surrogate backward,
membrane shortcuts, and the exact block-linear ICON mask.

---------------------------------------------------------------------------
v4 notes (kept for reference)
---------------------------------------------------------------------------
QIFICON v4: a truly spiking ICON backbone built from exact excitable-QIF neurons.

Why v1-v3 were not spiking
--------------------------
v1-v3 fed analog LayerNorm outputs into every Dense, mixed analog "rates" in
QK^T V, and used the oscillatory theta neuron (I0 > 1/4) whose phase reset at
Theta/2 made the T=4 transfer function discontinuous and non-monotonic.

What v4 does
------------
1. Spike-only synapses. Every synaptic layer inside the backbone (Q, K, V, O,
   MLP-up, MLP-down) receives only spike counts n in {0, 1, ..., D}. With
   `binary_unroll=True` each count is fed as D binary 0/1 spike planes
   (thermometer code s_t = [n >= t]) and the output is identical, because
   W n = sum_t W s_t. On neuromorphic hardware that is accumulate-only.

2. Exact QIF neuron, excitable regime.
       tau dV/dt = V (V - 1) + I0 + u,   I0 = 1/4 - b,   b = softplus(b_raw) > 0
   Reset at V = -inf, spike at V = +inf. For drive u held over the window
   T_w = D * pi * tau, starting from reset, the spike times are exactly
       t_k = k * pi * tau / sqrt(u - b),
   so the exact spike count is n = floor(D * sqrt(relu(u - b))), clipped at D.
   Zero drive -> zero spikes (a real rest state, so sparsity is possible).
   The count is monotonic in u, so there are no hidden forward cliffs.

3. Training: integer forward (the exact QIF count) with a smooth QIF
   surrogate in the backward pass. Below rheobase, a softplus pseudo-drive
   keeps gradients alive for silent neurons (the role SpikeGD pseudospikes
   play in event-based training).

4. Membrane shortcuts (Spike-driven Transformer). The residual stream is the
   membrane potential. Spikes never add to spikes, so every synaptic input
   stays a count in [0, D].

5. Attention: softmax-free linear attention on spike counts, row-normalised
   by visible key mass, computed EXACTLY for the ICON block mask in O(N d^2)
   instead of O(N^2 d). Rows see earlier pairs' cond + qoi_kv, their own cond,
   qoi_kv rows also their own qoi_kv, and qoi_k rows only themselves.

6. Only the encoder (pre_projection of analog Burgers values) and the readout
   (post_projection from the membrane) are MACs: the usual SNN boundary.

Energy accounting (qificon_op_estimate) charges E_AC per measured synaptic
event (spike x fan-out) and per attention accumulate, E_MAC per analog MAC,
and E_MAC per neuron-side op (membrane LayerNorm + count + attention divide).
"""

from __future__ import annotations

import math
import os
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn


QIF_TAU = 1.0
QIF_B_INIT = 0.5            # initial rheobase b (in LayerNorm units of the membrane)
QIF_SURR_BETA = 4.0         # softplus sharpness of the pseudo-drive surrogate
QIF_SURR_EPS = 1e-2         # smooths sqrt at rheobase in the surrogate
QIF_N_LATENT = 64           # kept for report compatibility
QIF_N_VIRTUAL = 32          # kept for report compatibility
SSA_SCALE = 1.0             # no scale needed: attention is row-normalised
NEURON_OPS_PER_ELEM = 12    # membrane LN (~8) + drive/sqrt/floor/clip (~4), charged at E_MAC
E_MAC_J = 4.6e-12           # Horowitz 45 nm, fp32 MAC
E_AC_J = 0.9e-12            # Horowitz 45 nm, fp32 add


def _env_flag(name: str, default: str) -> bool:
    return os.environ.get(name, default) == "1"


def conv_k() -> int:
    """ANN-to-SNN conversion baseline (evaluation only): each window is K times longer, a neuron sends
    floor(K r + offset) spikes and the synapse divides by K (rate coding). Env QIFICON_CONV_K, default 1."""
    return int(os.environ.get("QIFICON_CONV_K", "1"))


def half_phase() -> bool:
    """Start the QIF window at V=1/2: count = round(.) not floor(.). Env QIFICON_HALF_PHASE."""
    return _env_flag("QIFICON_HALF_PHASE", "1")


def signed_neurons() -> bool:
    """ON/OFF QIF populations on synaptic inputs and Q/K/V. Env QIFICON_SIGNED."""
    return _env_flag("QIFICON_SIGNED", "1")


def analog_o() -> bool:
    """Feed the attention ratio straight into W_o (v9). v10 default 0: signed QIF re-spike. Env QIFICON_ANALOG_O."""
    return _env_flag("QIFICON_ANALOG_O", "0")


B_INIT_IN = float(os.environ.get("QIFICON_B_INIT_IN", "0.05"))
LN_INIT_IN = float(os.environ.get("QIFICON_LN_INIT_IN", "0.4"))


def d_o() -> int:
    """Spike window of the attention-output population feeding W_o. Env QIFICON_D_O."""
    return max(int(os.environ.get("QIFICON_D_O", "8")), 1)


def post_norm() -> bool:
    """v13b: PTBN on the residual membrane stream after each add. Env QIFICON_POST_NORM."""
    return _env_flag("QIFICON_POST_NORM", "0")


def d_in() -> int:
    """v13a: spike window of the synapse-input neurons (sn_in, sn_v). Env QIFICON_D_IN."""
    return max(int(os.environ.get("QIFICON_D_IN", "4")), 1)


B_INIT_HID = float(os.environ.get("QIFICON_B_INIT_HID", "0.5"))


def d_place() -> int:
    """Spike window of the place cells. Env QIFICON_D_PLACE."""
    return max(int(os.environ.get("QIFICON_D_PLACE", "16")), 1)


def cont_groups() -> frozenset:
    """Neuron groups run unquantised (diagnostics only). Env QIFICON_CONT_GROUPS."""
    raw = os.environ.get("QIFICON_CONT_GROUPS", "")
    return frozenset(g.strip() for g in raw.split(",") if g.strip())


def use_ptbn() -> bool:
    """PTBN (LN -> BN) membrane normalisation, BN at inference. Env QIFICON_PTBN."""
    return _env_flag("QIFICON_PTBN", "1")


def nodiv_attn() -> bool:
    """Static 1/N_vis(run) attention scale instead of per-row division. Env QIFICON_NODIV."""
    return _env_flag("QIFICON_NODIV", "1")


def surrogate_kind() -> str:
    """'rate_et' (v12) or 'softplus' (v6-v11). Env QIFICON_SURR."""
    return os.environ.get("QIFICON_SURR", "rate_et")


# -----------------------------------------------------------------------------
# v15: Loihi 2 compatibility (graded spikes, 8-bit weights, fixed-point state)
# -----------------------------------------------------------------------------
# References for every constraint below (see LOIHI2_COMPATIBILITY.md):
#   Intel, "Taking Neuromorphic Computing to the Next Level with Loihi 2" (technology brief, 2021):
#     graded spikes carry an integer payload that multiplies the downstream weights (typically 8 bits
#     used); <= 128 KB synaptic memory and <= 8192 neurons per core; neuron microcode has ADD/NEG/MIN,
#     MUL_SHR (fixed-precision multiply), LT/GE/EQ, branches; no divide, no square root.
#   Lava Dense process: 8-bit weights with a shared power-of-two exponent (num_weight_bits, weight_exp),
#     num_message_bits > 0 for graded spikes.
#   Orchard et al. 2021 (arXiv:2111.03746): fixed-point neuron states; synaptic input accumulated for
#     the next algorithmic timestep.
#   Abreu et al. 2025 (arXiv:2503.18002): W8A16 / 24-bit fixed-point (12 fractional bits) activations,
#     element-wise products of dynamic values in programmable neurons, LUT/Newton for non-linearities.

def graded_spikes() -> bool:
    """Signed graded spikes: one event carries the signed count s = n_on - n_off (Loihi 2 payload).
    The forward math is unchanged; only the event accounting (and the hardware mapping) differ."""
    return _env_flag("QIFICON_GRADED", "0")


def weight_bits() -> int:
    """Synaptic weight precision (0 = float). Loihi 2 / Lava Dense: 8."""
    return int(os.environ.get("QIFICON_W_BITS", "0"))


def fixed_point() -> bool:
    """Fixed-point membrane and neuron parameters (24-bit words, FRAC_BITS fractional bits)."""
    return _env_flag("QIFICON_FIXED_POINT", "0")


def final_norm_ptbn() -> bool:
    """Replace the final per-token LayerNorm by PTBN (per-channel affine at inference)."""
    return _env_flag("QIFICON_FINAL_PTBN", "0")


FRAC_BITS = 12                      # Abreu et al. 2025: 24-bit integers with 12 fractional bits
STATE_LIMIT = 2.0 ** (23 - FRAC_BITS)


def _ste(x, xq):
    """Straight-through: forward xq, gradient of identity."""
    return x + jax.lax.stop_gradient(xq - x)


def quant_weight_pow2(w, bits=None):
    """Symmetric per-tensor weight quantisation to a signed `bits`-bit mantissa times a power-of-two
    scale 2^e, i.e. the Lava Dense format (num_weight_bits, weight_exp). Straight-through gradient."""
    bits = weight_bits() if bits is None else bits
    if bits <= 0:
        return w
    qmax = 2.0 ** (bits - 1) - 1.0
    amax = jax.lax.stop_gradient(jnp.max(jnp.abs(w))) + 1e-12
    scale = 2.0 ** jnp.ceil(jnp.log2(amax / qmax))
    return _ste(w, jnp.clip(jnp.round(w / scale), -qmax, qmax) * scale)


def quant_fixed(x):
    """24-bit fixed point with FRAC_BITS fractional bits (saturating). Straight-through gradient."""
    if not fixed_point():
        return x
    step = 2.0 ** (-FRAC_BITS)
    return _ste(x, jnp.clip(jnp.round(x / step) * step, -STATE_LIMIT, STATE_LIMIT - step))


def quant_mul_shr(x, mant_bits=16):
    """A static multiplier as Loihi 2's MUL_SHR applies it: a mant_bits-bit mantissa and a right shift,
    i.e. relative precision 2^-(mant_bits-1) (used for the per-run constant 1/N_vis, ~1e-3)."""
    if not fixed_point():
        return x
    e = jnp.floor(jnp.log2(jnp.abs(x) + 1e-30))
    step = 2.0 ** (e - (mant_bits - 1))
    return _ste(x, jnp.round(x / step) * step)


def qif_count_ladder(u, b, d_max):
    """The exact half-phase QIF count written as a threshold ladder (no square root):
    round(D*sqrt(relu(u-b))) = sum_{k=1..D} [u >= b + ((k - 1/2)/D)^2].
    This is the form a Loihi 2 neuron program evaluates with GE comparisons."""
    ks = (jnp.arange(1, d_max + 1, dtype=u.dtype) - 0.5) / float(d_max)
    thr = jnp.asarray(b, u.dtype)[..., None] + ks ** 2
    return jnp.sum((u[..., None] >= thr).astype(u.dtype), axis=-1)


class QDense(nn.Module):
    """nn.Dense with Loihi-format weights (quant_weight_pow2) and a fixed-point bias."""

    features: int
    kernel_init: Callable = nn.initializers.lecun_normal()

    @nn.compact
    def __call__(self, x):
        kernel = self.param("kernel", self.kernel_init, (x.shape[-1], self.features))
        bias = self.param("bias", nn.initializers.zeros, (self.features,))
        return x @ quant_weight_pow2(kernel).astype(x.dtype) + quant_fixed(bias).astype(x.dtype)


ALL_GROUPS = "attn_in,q,k,v,o,place,mlp_in,hidden"
ET_EPS = 4e-3        # caps the rate slope D/(2 sqrt(eps)) at rheobase
ET_TAIL = 0.1        # tail slope, as a fraction of D per unit drive
ET_TAU = 0.25        # tail length (membrane units)
BN_MOMENTUM = 0.99
BN_EPS = 1e-5


def valid_scale() -> bool:
    """ICON-19 fix A: division-free attention scaled by the number of VALID visible keys of each run (a count fixed by
    the prompt layout, i.e. how many points each function has), not by the padded run length. Env QIFICON_VALID_SCALE."""
    return _env_flag("QIFICON_VALID_SCALE", "0")


def bn_mask() -> bool:
    """ICON-19 fix B: padded tokens are excluded from the BatchNorm batch statistics (training and recalibration only;
    inference is unchanged). Env QIFICON_BN_MASK."""
    return _env_flag("QIFICON_BN_MASK", "0")


def block_gains() -> bool:
    """ICON-19 E1: learned per-head gains for each block of the ICON mask (own condition, own QoI, earlier
    conditions, earlier QoIs, self), separately for the spike (content) kernel and for each coordinate's place-cell
    kernel. Static synaptic scales. Env QIFICON_BLOCK_GAINS."""
    return _env_flag("QIFICON_BLOCK_GAINS", "0")


def local_heads() -> int:
    """ICON-19 E2: number of heads that see only their own pair (own condition, own QoI for QoI tokens, self);
    the remaining heads see the full ICON mask. Env QIFICON_LOCAL_HEADS (0 = off)."""
    return max(int(os.environ.get("QIFICON_LOCAL_HEADS", "0")), 0)


def time_shifts() -> tuple:
    """ICON-19 F: initial query time shifts (coordinate 0 = t) for the last heads, e.g. "0.5,0.45": a question token at
    time t then reads tokens at t - 0.5 and t - 0.45 (its own past, for time extrapolation). Learnable afterwards;
    multi-coordinate place cells only. Env QIFICON_TSHIFT (empty = all shifts start at 0)."""
    v = os.environ.get("QIFICON_TSHIFT", "").strip()
    return tuple(float(a) for a in v.split(",")) if v else ()


def noise_smooth() -> bool:
    """Noise-smoothed count neurons (neuron_smooth/math/smooth_count.tex): in training the drive above rheobase gets
    Gaussian noise xi ~ N(0, sigma^2) and the forward count is the ladder n(x + xi); the backward pass is the exact
    derivative of the expected count, sum_k phi((x - theta_k)/sigma)/sigma. sigma = S1 + (S0 - S1) * theta_p follows the
    PTBN blend (0.1 -> 0.02 over 80% of training). Needs the 'dither' rng in training (set QIFICON_DITHER_STOP=1.0 to keep
    it for all steps); inference is the deterministic ladder. QIF and IF counts. Env QIFICON_NOISE_SMOOTH."""
    return _env_flag("QIFICON_NOISE_SMOOTH", "0")


NOISE_S0, NOISE_S1 = 0.1, 0.02
_NOISY_LADDERS = {}


def ladder_thresholds(kind: str, d_max: int):
    k = np.arange(1, d_max + 1, dtype=np.float64)
    return tuple(((k - 0.5) / d_max) ** 2) if kind == "qif" else tuple((k - 0.5) / d_max)


def noisy_ladder(kind: str, d_max: int):
    """custom-VJP count n(x + xi) with the exact gradient of E_xi[n] (cached per neuron kind and window)."""
    key = (kind, d_max)
    if key not in _NOISY_LADDERS:
        th = ladder_thresholds(kind, d_max)

        def _ladder(x):
            return jnp.sum((x[..., None] >= jnp.asarray(th, x.dtype)).astype(x.dtype), axis=-1)

        @jax.custom_vjp
        def f(x, xi, sigma):
            return _ladder(x + xi)

        def fwd(x, xi, sigma):
            return _ladder(x + xi), (x, sigma)

        def bwd(res, g):
            x, sigma = res
            z = (x[..., None] - jnp.asarray(th, x.dtype)) / sigma
            dens = jnp.sum(jnp.exp(-0.5 * z * z), axis=-1) / (sigma * math.sqrt(2.0 * math.pi))
            return g * dens, jnp.zeros_like(x), jnp.zeros_like(sigma)

        f.defvjp(fwd, bwd)
        _NOISY_LADDERS[key] = f
    return _NOISY_LADDERS[key]


def _noise_xi(module, shape, dtype, mix):
    """Training noise and sigma for the noise-smoothed neuron, or None at inference / when off."""
    if not noise_smooth() or not module.has_rng("dither"):
        return None
    sigma = NOISE_S1 + (NOISE_S0 - NOISE_S1) * jnp.asarray(mix, dtype)
    return sigma * jax.random.normal(module.make_rng("dither"), shape, dtype), sigma


def d_qk() -> int:
    """ICON-19 fix D: spike window of the Q and K populations (0 = the global window QIFICON_T). Env QIFICON_D_QK."""
    return max(int(os.environ.get("QIFICON_D_QK", "0")), 0)


def fast_attn() -> bool:
    """Run-level exact block attention (v10). Env QIFICON_FAST_ATTN."""
    return _env_flag("QIFICON_FAST_ATTN", "1")


def place_spike() -> bool:
    """Place features as integer place-cell counts round(D*phi) (v10). Env QIFICON_PLACE_SPIKE."""
    return _env_flag("QIFICON_PLACE_SPIKE", "1")


def pos_centers() -> int:
    """P place-cell features per head in the attention kernel (0 disables). Env QIFICON_POS_P."""
    return max(int(os.environ.get("QIFICON_POS_P", "64")), 0)


POS_GAIN_INIT = float(os.environ.get("QIFICON_POS_GAIN", "32.0"))  # peak kernel value at init
POS_SIGMA_MIN = 1.0 / 64.0   # narrowest head, about 1.5 grid cells at n_grid=100
POS_SIGMA_MAX = 1.0 / 4.0    # widest head


def spike_window() -> int:
    """D: max spikes per neuron per window, T_w = D * pi * tau. Env QIFICON_T."""
    return max(int(os.environ.get("QIFICON_T", "4")), 1)


def use_remat() -> bool:
    """Activation checkpointing per block (saves GPU memory). Env QIFICON_REMAT=1."""
    return os.environ.get("QIFICON_REMAT", "0") == "1"


def ssa_time_steps() -> int:
    """Backward-compatible alias used by the training script."""
    return spike_window()


def count_params(params) -> int:
    leaves = jax.tree_util.tree_leaves(params)
    return int(sum(int(x.size) for x in leaves))


def _inv_softplus(y: float) -> float:
    return float(math.log(math.expm1(y)))


# =============================================================================
# Exact excitable QIF neuron
# =============================================================================

def qif_exact_count(u: jnp.ndarray, b: jnp.ndarray, d_max: int) -> jnp.ndarray:
    """Exact QIF spike count in T_w = D*pi*tau for constant drive u.

    Start at V=-inf: floor(D*sqrt(u-b)). Start at V=1/2 (half phase): round(D*sqrt(u-b)).
    """
    drive = jax.nn.relu(u - b)
    offset = 0.5 if half_phase() else 0.0
    K = conv_k()
    return jnp.clip(jnp.floor(float(K * d_max) * jnp.sqrt(drive) + offset), 0.0, float(K * d_max)) / K


def qif_surrogate(u: jnp.ndarray, b: jnp.ndarray, d_max: int) -> jnp.ndarray:
    """Smooth QIF f-I proxy: D*sqrt(pseudo-drive), pseudo-drive = softplus(u-b)."""
    x = u - b
    pseudo = jax.nn.softplus(QIF_SURR_BETA * x) / QIF_SURR_BETA
    eps = jnp.asarray(QIF_SURR_EPS, dtype=u.dtype)
    r = float(d_max) * (jnp.sqrt(pseudo + eps) - jnp.sqrt(eps))
    return jnp.clip(r, 0.0, float(d_max))


def qif_rate(u: jnp.ndarray, b: jnp.ndarray, d_max: int) -> jnp.ndarray:
    """Unquantised QIF rate D*sqrt(relu(u-b)), clipped (diagnostic stand-in for the count)."""
    return jnp.clip(float(d_max) * jnp.sqrt(jax.nn.relu(u - b)), 0.0, float(d_max))


def qif_surrogate_et(u: jnp.ndarray, b: jnp.ndarray, d_max: int) -> jnp.ndarray:
    """Backward-only stand-in: unrounded QIF rate with capped slope and exponential tails."""
    D = float(d_max)
    x = u - b
    eps = ET_EPS
    se = math.sqrt(eps)
    x_sat = (1.0 + se) ** 2 - eps                       # where the rate part reaches D
    pos = D * (jnp.sqrt(jnp.clip(x, 0.0, x_sat) + eps) - se)
    neg = ET_TAIL * D * ET_TAU * (jnp.exp(jnp.minimum(x, 0.0) / ET_TAU) - 1.0)
    sat = ET_TAIL * D * ET_TAU * (1.0 - jnp.exp(-jnp.maximum(x - x_sat, 0.0) / ET_TAU))
    return jnp.where(x < 0.0, neg, pos + sat)


def weyl_phase(shape, offset: jnp.ndarray, dtype) -> jnp.ndarray:
    """theta_i = frac(offset + i * golden) with uint32 arithmetic: each theta_i ~ U(0,1) if offset is."""
    size = int(np.prod(shape)) if len(shape) else 1
    idx = jax.lax.iota(jnp.uint32, size) * jnp.uint32(2654435769)
    w = (idx >> jnp.uint32(8)).astype(jnp.float32) * (1.0 / 16777216.0)
    th = jnp.mod(w + offset.astype(jnp.float32), 1.0)
    return th.reshape(shape).astype(dtype)


def neuron_kind() -> str:
    """'qif' (exact QIF count, default), 'lif' (LIF baseline), 'if' (IF control) or 'qif_time' (v17: exact
    time-coded QIF/theta spikes, Klos & Memmesheimer 2025, no surrogate)."""
    return os.environ.get("QIFICON_NEURON", "qif")


def attn_kind() -> str:
    """'linear' (QIFICON spike-kernel attention, default), 'sdsa' (Spike-driven Self-Attention,
    Yao et al. NeurIPS 2023: Q (*) SN(sum_j K_j (*) V_j), here under the ICON mask), 'statten' (STAtten,
    Lee et al. CVPR 2025: Spikformer's Q K^T V on binary spikes over chunks of time steps) or 'qkformer'
    (QKFormer, Zhou et al. NeurIPS 2024: Q-K token attention in the first two layers, Spikformer SSA after).
    statten and qkformer run on the LIF spike trains (QIFICON_NEURON=lif)."""
    return os.environ.get("QIFICON_ATTN", "linear")


def statten_chunk() -> int:
    """Time steps per STAtten chunk (their configurations: 2). Env QIFICON_STATTEN_CHUNK."""
    return int(os.environ.get("QIFICON_STATTEN_CHUNK", "2"))


LIF_TAU = 2.0          # SpikingJelly LIFNode default (tau=2, v_threshold=1, hard reset to 0, decay_input)
LIF_ALPHA = 2.0        # SpikingJelly surrogate.ATan default alpha


@jax.custom_jvp
def _heaviside_atan(x):
    return (x >= 0.0).astype(x.dtype)


@_heaviside_atan.defjvp
def _heaviside_atan_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    g = (LIF_ALPHA / 2.0) / (1.0 + (math.pi / 2.0 * LIF_ALPHA * x) ** 2)   # ATan surrogate derivative
    return _heaviside_atan(x), g * dx


def lif_spike_count(u, b, d_max):
    """Spike count of a discrete LIF neuron over D steps with constant input, as SpikingJelly's LIFNode:
    H_t = V_{t-1} + (X - V_{t-1})/tau, spike s_t = [H_t >= 1], hard reset V_t = H_t (1 - s_t)
    (reset detached). Input current X = u - b + 1, so the neuron fires (eventually) iff u > b, the same
    rheobase role as the QIF neuron. Trained with the ATan surrogate through the unrolled steps."""
    x = u - b + 1.0
    v = jnp.zeros_like(x)
    n = jnp.zeros_like(x)
    K = conv_k() if "QIFICON_CONV_K" in os.environ else 1   # conversion (evaluation only): K windows, count / K
    for _ in range(d_max * K):
        h = v + (x - v) / LIF_TAU
        sp = _heaviside_atan(h - 1.0)
        n = n + sp
        v = h * (1.0 - jax.lax.stop_gradient(sp))
    return n / K


def lif_spike_train(x_seq):
    """Spike train of SpikingJelly's LIFNode (as lif_spike_count) for an input current sequence x_seq [T, ...]."""
    v = jnp.zeros_like(x_seq[0])
    out = []
    for t in range(x_seq.shape[0]):
        h = v + (x_seq[t] - v) / LIF_TAU
        sp = _heaviside_atan(h - 1.0)
        out.append(sp)
        v = h * (1.0 - jax.lax.stop_gradient(sp))
    return jnp.stack(out)


def if_spike_count(u, b, d_max, theta=None):
    """Control neuron for the review (QIFICON_NEURON=if): non-leaky integrate-and-fire with soft reset and the
    same half-phase / random-phase start as the QIF neuron. Constant drive x = u - b over D steps gives the
    LINEAR staircase n = clip(round(D * relu(x)), 0, D) (random phase: floor(D relu(x) + theta)).
    Everything else (window, rounding, dither, ON/OFF, surrogate tails) matches QIF; only sqrt -> linear.
    Backward: D * min(relu(x), 1) with the same exponential tails as the rate_et QIF surrogate."""
    x = u - b
    D = float(d_max)
    r = D * jax.nn.relu(x)
    if theta is not None:
        n = jnp.clip(jnp.floor(r + theta), 0.0, D)
    elif "QIFICON_CONV_K" in os.environ:          # ANN-to-SNN conversion (evaluation only): K windows, synapse / K
        K = conv_k()
        off = 0.5 if half_phase() else 0.0
        n = jnp.clip(jnp.floor(K * r + off), 0.0, K * D) / K
    else:
        n = jnp.clip(jnp.floor(r + (0.5 if half_phase() else 0.0)), 0.0, D)   # floor count when HALF_PHASE=0
    neg = ET_TAIL * D * ET_TAU * (jnp.exp(jnp.minimum(x, 0.0) / ET_TAU) - 1.0)
    sat = ET_TAIL * D * ET_TAU * (1.0 - jnp.exp(-jnp.maximum(x - 1.0, 0.0) / ET_TAU))
    p = jnp.where(x < 0.0, neg, D * jnp.minimum(x, 1.0) + sat)
    return jax.lax.stop_gradient(n) + (p - jax.lax.stop_gradient(p))


PSEUDO_ALPHA = float(os.environ.get("QIFICON_PSEUDO_ALPHA", "0.05"))   # v17: softplus scale of the pseudo drive


def time_coded(r, d_max):
    """v17: exact time-coded readout of a QIF/theta neuron with constant drive over a window T_w.

    Spikes at t_k = (k - 1/2) T_w / r (half-phase start, r = expected spikes per window); each spike delivers
    charge 2 (1 - t_k / T_w) by the window end (a current switched on at the spike):
        s = sum_{k<=n} 2 (1 - (k - 1/2)/r) = 2n - n^2 / r,   n = min(floor(r + 1/2), D).
    A spike that appears at the window end enters with weight 0, so s is continuous in r and its gradient is the
    exact derivative (Klos & Memmesheimer 2025); no surrogate, no straight-through. s ~ r for many spikes."""
    D = float(d_max)
    n = jax.lax.stop_gradient(jnp.clip(jnp.floor(r + 0.5), 0.0, D))   # piecewise constant: d n/d r = 0 a.e.
    r_safe = jnp.maximum(r, 1e-6)
    return jnp.where(n > 0, 2.0 * n - n * n / r_safe, 0.0)


def qif_time_output(u, b, d_max, pseudo: bool):
    """v17 QIF neuron: true spike times in the forward pass, exact gradients. With pseudo=True (training phase),
    a silent neuron emits a pseudospike after the window (spikegd's pseudodynamics: drive softplus(u-b)), whose
    charge 2 (1 - t_p/T_w) < 0 is smoothly bounded by -2; it joins the true readout continuously at r = 1/2."""
    x = u - b
    D = float(d_max)
    r = D * jnp.sqrt(jax.nn.relu(x) + 1e-12)
    s = time_coded(r, d_max)
    if not pseudo:
        return s
    r_p = D * jnp.sqrt(PSEUDO_ALPHA * jax.nn.softplus(x / PSEUDO_ALPHA) + 1e-12)
    z = jax.nn.relu(1.0 / jnp.maximum(r_p, 1e-6) - 2.0)          # t_p / T_w - 1 >= 0 for a spike after the window
    s_p = -2.0 * z / (2.0 + z)
    silent = jax.lax.stop_gradient(r) < 0.5
    return jnp.where(silent, s_p, s)


def member_rate(u, b, d_max, kind):
    """Continuous twin of the IF or LIF count (QIFICON_CONT_GROUPS with QIFICON_NEURON=if|lif): the unrounded rate
    of that member instead of the QIF rate.
      IF : r = D * min(relu(x), 1)                         (the IF count before rounding)
      LIF: r = min(D / log2(1 + 1/x), D) for x > 0, else 0 (the LIF count D / m(x) with the ceiling on m removed)
    x = u - b. Backward: the rate itself, with the exponential tail below rheobase of the rate_et surrogate so that
    silent neurons keep a gradient (for IF this is exactly the IF count's surrogate)."""
    x = u - b
    D = float(d_max)
    neg = ET_TAIL * D * ET_TAU * (jnp.exp(jnp.minimum(x, 0.0) / ET_TAU) - 1.0)
    if kind == "if":
        r = D * jnp.clip(jax.nn.relu(x), 0.0, 1.0)
        sat = ET_TAIL * D * ET_TAU * (1.0 - jnp.exp(-jnp.maximum(x - 1.0, 0.0) / ET_TAU))
        p = jnp.where(x < 0.0, neg, D * jnp.minimum(x, 1.0) + sat)
    else:
        xs = jnp.maximum(x, 1e-6)
        r = jnp.where(x > 0.0, jnp.minimum(D / jnp.log2(1.0 + 1.0 / xs), D), 0.0)
        p = jnp.where(x < 0.0, neg, r)
    return jax.lax.stop_gradient(r) + (p - jax.lax.stop_gradient(p))


def qif_spike_count(u: jnp.ndarray, b: jnp.ndarray, d_max: int, continuous: bool = False,
                    theta=None) -> jnp.ndarray:
    """Forward: exact integer spike count (or the unrounded rate if continuous).

    theta: None -> deterministic start phase (half phase = round); else an
    array of start phases in [0, 1): n = floor(D*sqrt(relu(u-b)) + theta).
    Backward: the surrogate selected by QIFICON_SURR.
    """
    if neuron_kind() == "lif" and not continuous:
        return lif_spike_count(u, b, d_max)
    if neuron_kind() == "if" and not continuous:
        return if_spike_count(u, b, d_max, theta)
    if continuous and neuron_kind() in ("if", "lif"):
        return member_rate(u, b, d_max, neuron_kind())
    if neuron_kind() == "qif_time" and not continuous:
        # v17: theta is not None only during the random-phase (first 80%) training phase -> pseudospikes on
        return qif_time_output(u, b, d_max, pseudo=theta is not None)
    if surrogate_kind() == "rate_et":
        p = qif_surrogate_et(u, b, d_max)
    else:
        p = qif_surrogate(u, b, d_max)
    if continuous:
        n = qif_rate(u, b, d_max)
    elif theta is not None:
        r = float(d_max) * jnp.sqrt(jax.nn.relu(u - b))
        n = jnp.clip(jnp.floor(r + theta), 0.0, float(d_max))
    else:
        n = qif_exact_count(u, b, d_max)
    # n + (p - sg(p)) is EXACTLY the integer n in the forward pass (p - p = 0),
    # unlike p + sg(n - p), which can round to 0.99999994 and drop a spike.
    return jax.lax.stop_gradient(n) + (p - jax.lax.stop_gradient(p))


class PTBNorm(nn.Module):
    """Progressive LN -> BN membrane normalisation (PTBN), then a per-channel affine.

    mix = 1: per-token LayerNorm; mix = 0: BatchNorm over tokens (running
    statistics when not training). With QIFICON_PTBN=0 it is v11's LayerNorm.
    """

    scale_init: float = 1.0

    @nn.compact
    def __call__(self, x, mix=1.0, train=False, valid=None):
        feat = x.shape[-1]
        if not use_ptbn():
            return nn.LayerNorm(scale_init=nn.initializers.constant(self.scale_init), name="ln")(x)
        # Running statistics: E[x] and E[x^2] per channel. The forward pass always
        # normalises with them (train == eval). Training updates them from the
        # batch; the per-prompt updates are averaged over the batch by the train
        # step, which pools the statistics over all prompts and tokens.
        ra_mean = self.variable("batch_stats", "mean", lambda: jnp.zeros((feat,), jnp.float32))
        ra_msq = self.variable("batch_stats", "meansq", lambda: jnp.ones((feat,), jnp.float32))
        if train:
            # Batch statistics with gradients. train may be an axis name: then
            # the statistics are pooled over the vmapped batch (all prompts).
            if valid is not None and bn_mask():
                w = valid.astype(x.dtype).reshape((-1,) + (1,) * (x.ndim - 1))
                cnt = jnp.maximum(jnp.sum(w), 1.0)
                m1 = jnp.sum(x * w, axis=0) / cnt
                m2 = jnp.sum(x * x * w, axis=0) / cnt
            else:
                m1 = jnp.mean(x, axis=0)
                m2 = jnp.mean(x * x, axis=0)
            if isinstance(train, str):
                m1 = jax.lax.pmean(m1, train)
                m2 = jax.lax.pmean(m2, train)
            mean = m1
            var = jnp.maximum(m2 - m1 * m1, 0.0)
            if not self.is_initializing():
                rdt = ra_mean.value.dtype        # keep the stored precision (float64 in the exactness gates)
                ra_mean.value = BN_MOMENTUM * ra_mean.value + (1.0 - BN_MOMENTUM) * jax.lax.stop_gradient(m1).astype(rdt)
                ra_msq.value = BN_MOMENTUM * ra_msq.value + (1.0 - BN_MOMENTUM) * jax.lax.stop_gradient(m2).astype(rdt)
        else:
            mean = ra_mean.value.astype(x.dtype)
            var = jnp.maximum(ra_msq.value.astype(x.dtype) - mean * mean, 0.0)
        bn = (x - mean) * jax.lax.rsqrt(var + BN_EPS)
        if isinstance(mix, float) and mix == 0.0:
            y = bn                                   # static pure-BN path: no LayerNorm work
        else:
            mu_t = jnp.mean(x, axis=-1, keepdims=True)
            var_t = jnp.var(x, axis=-1, keepdims=True)
            ln = (x - mu_t) * jax.lax.rsqrt(var_t + 1e-6)
            mix = jnp.asarray(mix, dtype=x.dtype)
            y = mix * ln + (1.0 - mix) * bn
        scale = self.param("scale", nn.initializers.constant(self.scale_init), (feat,))
        bias = self.param("bias", nn.initializers.zeros, (feat,))
        # fixed point: the folded per-channel gain/offset are 24-bit words (MUL_SHR + ADD on Loihi 2)
        return quant_fixed(y * quant_fixed(scale).astype(x.dtype) + quant_fixed(bias).astype(x.dtype))


def _start_phase(module, shape, dtype, cont):
    """Random start phases during dithered training; None (half phase) otherwise."""
    if cont or not module.has_rng("dither"):
        return None
    off = jax.random.uniform(module.make_rng("dither"), ())
    return weyl_phase(shape, off, dtype)


class QIFNeuron(nn.Module):
    """Membrane normalisation + exact excitable-QIF spike count per channel."""

    d_max: int
    b_init: float = QIF_B_INIT
    ln_scale_init: float = 1.0
    group: str = ""

    @nn.compact
    def __call__(self, x, mix=1.0, train=False, valid=None):
        feat = x.shape[-1]
        u = PTBNorm(self.ln_scale_init, name="membrane_norm")(x, mix, train, valid)
        b_raw = self.param(
            "b_raw", nn.initializers.constant(_inv_softplus(self.b_init)), (feat,)
        )
        b = quant_fixed(jax.nn.softplus(b_raw).astype(u.dtype))
        cont = self.group in cont_groups()
        nz = None if cont else _noise_xi(self, u.shape, u.dtype, mix)
        if nz is not None and neuron_kind() in ("qif", "if"):
            n = noisy_ladder(neuron_kind(), self.d_max)(u - b, nz[0], nz[1])
        else:
            n = qif_spike_count(u, b, self.d_max, continuous=cont,
                                theta=_start_phase(self, u.shape, u.dtype, cont))
        n_true = jax.lax.stop_gradient(qif_exact_count(u, b, self.d_max)) if neuron_kind() == "qif_time" else n
        stats = {
            "spikes": jnp.sum(n_true) * conv_k(),
            "neurons": jnp.asarray(float(n.size), dtype=u.dtype),
            "capacity": jnp.asarray(float(n.size * self.d_max * conv_k()), dtype=u.dtype),
        }
        return n, stats


class QIFSignedNeuron(nn.Module):
    """Membrane normalisation + an ON and an OFF exact-QIF population per channel.

    ON counts u, OFF counts -u, each with its own rheobase. Because b > 0 the
    two never fire together, so n_on - n_off lies in {-D..D}.
    """

    d_max: int
    b_init: float = QIF_B_INIT
    ln_scale_init: float = 1.0
    group: str = ""

    @nn.compact
    def __call__(self, x, mix=1.0, train=False, valid=None):
        feat = x.shape[-1]
        u = PTBNorm(self.ln_scale_init, name="membrane_norm")(x, mix, train, valid)
        init = nn.initializers.constant(_inv_softplus(self.b_init))
        b_on = quant_fixed(jax.nn.softplus(self.param("b_raw", init, (feat,))).astype(u.dtype))
        b_off = quant_fixed(jax.nn.softplus(self.param("b_raw_off", init, (feat,))).astype(u.dtype))
        cont = self.group in cont_groups()
        # ON and OFF never fire together (b > 0), so they can share start phases.
        nz = None if cont else _noise_xi(self, u.shape, u.dtype, mix)
        if nz is not None and neuron_kind() in ("qif", "if"):
            f = noisy_ladder(neuron_kind(), self.d_max)
            n_on = f(u - b_on, nz[0], nz[1])                 # ON and OFF share the noise on the shared drive
            n_off = f(-u - b_off, -nz[0], nz[1])
        else:
            th = _start_phase(self, u.shape, u.dtype, cont)
            n_on = qif_spike_count(u, b_on, self.d_max, continuous=cont, theta=th)
            n_off = qif_spike_count(-u, b_off, self.d_max, continuous=cont, theta=th)
        if neuron_kind() == "qif_time":
            spk = jax.lax.stop_gradient(qif_exact_count(u, b_on, self.d_max) + qif_exact_count(-u, b_off, self.d_max))
        else:
            spk = n_on + n_off
        stats = {
            "spikes": jnp.sum(spk) * conv_k(),
            "neurons": jnp.asarray(2.0 * float(u.size), dtype=u.dtype),
            "capacity": jnp.asarray(2.0 * float(u.size * self.d_max * conv_k()), dtype=u.dtype),
        }
        return n_on, n_off, stats


class LIFTrainNeuron(nn.Module):
    """Membrane normalisation + LIF neuron returning its spike train [T, N, C] (STAtten, QKFormer).

    x: [N, C] (constant drive over T = d_max steps) or [T, N, C] (time-varying, seq_input=True; the
    membrane normalisation pools time and tokens, as BatchNorm over T*B in SpikingJelly models)."""

    d_max: int
    b_init: float = QIF_B_INIT
    ln_scale_init: float = 1.0
    group: str = ""

    @nn.compact
    def __call__(self, x, mix=1.0, train=False, valid=None, seq_input=False):
        T = x.shape[0] if seq_input else self.d_max
        feat = x.shape[-1]
        xs = x.reshape(-1, feat) if seq_input else x
        vs = None if valid is None else (jnp.tile(valid, T) if seq_input else valid)
        u = PTBNorm(self.ln_scale_init, name="membrane_norm")(xs, mix, train, vs)
        b_raw = self.param("b_raw", nn.initializers.constant(_inv_softplus(self.b_init)), (feat,))
        b = jax.nn.softplus(b_raw).astype(u.dtype)
        drive = u - b + 1.0                                  # fires iff u > b, as lif_spike_count
        drive = drive.reshape(x.shape) if seq_input else jnp.broadcast_to(drive, (T,) + drive.shape)
        s = lif_spike_train(drive)
        stats = {"spikes": jnp.sum(s), "neurons": jnp.asarray(float(s[0].size), dtype=u.dtype),
                 "capacity": jnp.asarray(float(s.size), dtype=u.dtype)}
        return s, stats


def icon_run_chunk_attention(qT, kT, vT, layout, key_valid, chunk):
    """Spikformer / STAtten attention on spike trains under the ICON mask: o_t = q_t (sum_{t' in chunk(t)} K_t'^T V_t')
    over the visible keys, scaled by the static 1/N_vis. chunk = 1: Spikformer SSA (each step alone)."""
    T = qT.shape[0]
    out = []
    for t in range(T):
        c0 = (t // chunk) * chunk
        out.append(sum(icon_run_linear_attention_nodiv(qT[t], kT[s], vT[s], layout, key_valid)
                       for s in range(c0, c0 + chunk)))
    return jnp.stack(out)


class InputNeuron(nn.Module):
    """Synaptic-input neuron: signed count n_on - n_off, or v6's one-sided count."""

    d_max: int
    signed: bool
    b_init: float = QIF_B_INIT
    ln_scale_init: float = 1.0
    group: str = ""

    @nn.compact
    def __call__(self, x, mix=1.0, train=False, valid=None):
        kw = dict(b_init=self.b_init, ln_scale_init=self.ln_scale_init, group=self.group, name="qif")
        if self.signed:
            n_on, n_off, st = QIFSignedNeuron(self.d_max, **kw)(x, mix, train, valid)
            return n_on - n_off, st
        return QIFNeuron(self.d_max, **kw)(x, mix, train, valid)


# =============================================================================
# Spike-driven synapse
# =============================================================================

class SpikeDense(nn.Module):
    """Dense layer whose input is a (signed) spike count.

    binary_unroll feeds D spike planes s_t = [n >= t] - [n <= -t] in {-1,0,1}:
    an ON spike adds a weight and an OFF spike subtracts it.
    """

    features: int
    d_max: int
    binary_unroll: bool = False
    kernel_init: Callable = nn.initializers.lecun_normal()

    @nn.compact
    def __call__(self, n):
        kernel = self.param("kernel", self.kernel_init, (n.shape[-1], self.features))
        bias = quant_fixed(self.param("bias", nn.initializers.zeros, (self.features,)))
        kernel = quant_weight_pow2(kernel).astype(n.dtype)
        if self.binary_unroll:
            y = jnp.zeros(n.shape[:-1] + (self.features,), dtype=n.dtype)
            for t in range(1, self.d_max + 1):
                s_t = (n >= float(t)).astype(n.dtype) - (n <= -float(t)).astype(n.dtype)
                y = y + s_t @ kernel
        else:
            y = n @ kernel
        sops = jnp.sum(jnp.abs(n)) * float(self.features * conv_k())   # each spike hits `features` synapses
        # graded spikes: one event per non-zero signed count, its payload multiplies the weight
        self.sow("graded", "sops", jnp.sum((n != 0).astype(n.dtype)) * float(self.features))
        self.sow("graded", "events", jnp.sum((n != 0).astype(n.dtype)))
        self.sow("graded", "inputs", jnp.asarray(float(n.size), n.dtype))   # one graded neuron per channel
        # per-token synaptic operations (binary-unrolled), to attribute cost to demo vs question tokens
        self.sow("pertoken", "sops", jnp.sum(jnp.abs(n), axis=-1) * float(self.features))
        return y + bias.astype(n.dtype), sops


# =============================================================================
# Exact ICON-masked linear attention
# =============================================================================

def icon_block_linear_attention(q, k, v, pair_id, role, n_pairs, key_valid=None):
    """
    Exact row-normalised linear attention under the ICON basic_mask.

    q, k: [N, H, d] non-negative spike counts; v: [N, H, e].
    pair_id: [N] in [0, n_pairs); role: [N], 0=cond, 1=qoi_kv, 2=qoi_k.
    Output row i = sum_{j visible} (q_i.k_j) v_j / max(sum_{j visible} q_i.k_j, 1).
    """
    dtype = q.dtype
    if key_valid is not None:
        k = k * key_valid.astype(dtype)[:, None, None]
    oh = jax.nn.one_hot(pair_id, n_pairs, dtype=dtype)                    # [N,P]
    is_c = (role == 0).astype(dtype)
    is_v = (role == 1).astype(dtype)
    is_q = (role == 2).astype(dtype)

    kc = k * is_c[:, None, None]
    kv_ = k * is_v[:, None, None]
    S_c = jnp.einsum("nphd,nhe->phde", oh[:, :, None, None] * kc[:, None], v)
    S_v = jnp.einsum("nphd,nhe->phde", oh[:, :, None, None] * kv_[:, None], v)
    z_c = jnp.einsum("np,nhd->phd", oh, kc)
    z_v = jnp.einsum("np,nhd->phd", oh, kv_)

    S_prev = jnp.cumsum(S_c + S_v, axis=0) - (S_c + S_v)                   # exclusive prefix
    z_prev = jnp.cumsum(z_c + z_v, axis=0) - (z_c + z_v)
    S_row = S_prev + S_c                                                   # every row: prefix + own cond
    z_row = z_prev + z_c
    S_all = jnp.concatenate([S_row, S_row + S_v], axis=0)                  # [2P,H,d,e]
    z_all = jnp.concatenate([z_row, z_row + z_v], axis=0)
    state_id = pair_id + n_pairs * (role == 1).astype(pair_id.dtype)       # qoi_kv rows also see own qoi_kv
    oh2 = jax.nn.one_hot(state_id, 2 * n_pairs, dtype=dtype)

    read = jnp.einsum("nhd,phde->nphe", q, S_all)
    num = jnp.einsum("np,nphe->nhe", oh2, read)
    den = jnp.einsum("np,nhd,phd->nh", oh2, q, z_all)

    self_s = jnp.sum(q * k, axis=-1)                                       # qoi_k rows: self only
    num = num + is_q[:, None, None] * self_s[..., None] * v
    den = den + is_q[:, None] * self_s
    return num / jnp.maximum(den, 1.0)[..., None]


def static_run_layout(index_pos):
    """Contiguous runs of equal index_pos, as a static tuple, or None.

    Returns (run_len, runs) with runs = ((pair, role), ...) in sequence order,
    only when index_pos is concrete, every run has the same length, and the
    runs follow the ICON order (pairs ascending, roles ascending in a pair).
    """
    try:
        ip = np.asarray(index_pos)
    except Exception:                      # traced (e.g. under remat): no static layout
        return None
    if ip.ndim != 1 or ip.size == 0:
        return None
    cut = np.flatnonzero(np.diff(ip)) + 1
    starts = np.concatenate([[0], cut])
    ends = np.concatenate([cut, [ip.size]])
    lens = ends - starts
    if not np.all(lens == lens[0]):
        return None
    vals = ip[starts]
    if not np.all(np.diff(vals) > 0):
        return None
    runs = tuple((int(v) // 3, int(v) % 3) for v in vals)
    return int(lens[0]), runs


def _run_visibility(runs):
    """[R, R] 0/1: key run s is visible (as a whole) to query run r under the ICON basic_mask.

    Earlier pairs' cond + qoi_kv; own cond; qoi_kv runs also their own qoi_kv.
    qoi_k runs additionally see themselves token-by-token (handled as a self term).
    """
    R = len(runs)
    W = np.zeros((R, R), dtype=np.float32)
    for r, (pr, rr) in enumerate(runs):
        for c, (pc, rc) in enumerate(runs):
            if rc == 2:
                continue
            if pc < pr or (pc == pr and rc == 0) or (pc == pr and rc == 1 and rr == 1):
                W[r, c] = 1.0
    return W


def icon_run_linear_attention(q, k, v, layout, key_valid=None):
    """Exact ICON-masked row-normalised linear attention on a static run layout.

    Same operator as icon_block_linear_attention, without one-hot broadcasts:
    one K^T V state per run, a static run-visibility mix, and each run reads its
    own state. q, k: [N, H, d]; v: [N, H, e].
    """
    run_len, runs = layout
    R = len(runs)
    n, h, d = q.shape
    e = v.shape[-1]
    dtype = q.dtype
    if key_valid is not None:
        k = k * key_valid.astype(dtype)[:, None, None]
    role = np.array([rr for _, rr in runs])
    is_key = jnp.asarray((role < 2).astype(np.float32), dtype)[:, None, None, None]
    qr = q.reshape(R, run_len, h, d)
    kr = k.reshape(R, run_len, h, d)
    vr = v.reshape(R, run_len, h, e)
    S = jnp.einsum("rlhd,rlhe->rhde", kr, vr) * is_key                 # per-run state
    z = jnp.sum(kr, axis=1) * is_key[..., 0]                           # [R,H,d]
    W = jnp.asarray(_run_visibility(runs), dtype)
    S_vis = jnp.einsum("rs,shde->rhde", W, S)
    z_vis = jnp.einsum("rs,shd->rhd", W, z)
    num = jnp.einsum("rlhd,rhde->rlhe", qr, S_vis)
    den = jnp.einsum("rlhd,rhd->rlh", qr, z_vis)
    is_q = jnp.asarray((role == 2).astype(np.float32), dtype)[:, None, None]
    self_s = jnp.sum(qr * kr, axis=-1) * is_q                          # qoi_k: self only
    num = num + self_s[..., None] * vr
    den = den + self_s
    out = num / jnp.maximum(den, 1.0)[..., None]
    return out.reshape(n, h, e)


def icon_run_sdsa_state(q, k, v, layout, key_valid=None):
    """SDSA state under the ICON mask at run granularity: (sum_{j visible} k_j * v_j) / N_vis(run),
    plus the self term for qoi_k runs. q, k, v: [N, H, d] (same d). Returns [N, H, d]."""
    run_len, runs = layout
    R = len(runs)
    n, h, d = q.shape
    dtype = q.dtype
    if key_valid is not None:
        k = k * key_valid.astype(dtype)[:, None, None]
    role = np.array([rr for _, rr in runs])
    is_key = jnp.asarray((role < 2).astype(np.float32), dtype)[:, None, None]
    kr = k.reshape(R, run_len, h, d)
    vr = v.reshape(R, run_len, h, d)
    S = jnp.sum(kr * vr, axis=1) * is_key                              # [R, H, d]
    W = jnp.asarray(_run_visibility(runs), dtype)
    S_vis = jnp.einsum("rs,shd->rhd", W, S)
    is_q = jnp.asarray((role == 2).astype(np.float32), dtype)[:, None, None, None]
    st = S_vis[:, None] + is_q * kr * vr
    inv = jnp.asarray(1.0 / run_visible_counts(layout), dtype)[:, None, None, None]
    return (st * inv).reshape(n, h, d)


def run_visible_counts(layout):
    """[R] static number of keys each run sees under the ICON mask (qoi_k: + itself)."""
    run_len, runs = layout
    W = _run_visibility(runs)
    role = np.array([rr for _, rr in runs])
    return W.sum(axis=1) * run_len + (role == 2).astype(np.float32)


def icon_run_linear_attention_nodiv(q, k, v, layout, key_valid=None):
    """Division-free ICON-masked linear attention: (sum_j visible (q_i.k_j) v_j) / N_vis(run).

    N_vis is a constant of the mask layout (not of the data), so the scale is a
    fixed per-run factor that folds into the next neuron's threshold (E-SDSA `scale`).
    """
    run_len, runs = layout
    R = len(runs)
    n, h, d = q.shape
    e = v.shape[-1]
    dtype = q.dtype
    if key_valid is not None:
        k = k * key_valid.astype(dtype)[:, None, None]
    role = np.array([rr for _, rr in runs])
    is_key = jnp.asarray((role < 2).astype(np.float32), dtype)[:, None, None, None]
    qr = q.reshape(R, run_len, h, d)
    kr = k.reshape(R, run_len, h, d)
    vr = v.reshape(R, run_len, h, e)
    S = jnp.einsum("rlhd,rlhe->rhde", kr, vr) * is_key
    W = jnp.asarray(_run_visibility(runs), dtype)
    S_vis = jnp.einsum("rs,shde->rhde", W, S)
    num = jnp.einsum("rlhd,rhde->rlhe", qr, S_vis)
    is_q = jnp.asarray((role == 2).astype(np.float32), dtype)[:, None, None]
    self_s = jnp.sum(qr * kr, axis=-1) * is_q
    num = num + self_s[..., None] * vr
    if valid_scale() and key_valid is not None:
        # fix A: count only the valid keys each run sees (set by how many points each function has, not by values)
        n_valid = jnp.sum(key_valid.astype(dtype).reshape(R, run_len), axis=1) * is_key[:, 0, 0, 0]
        cnt = W @ n_valid + is_q[:, 0, 0]
        inv = quant_mul_shr(1.0 / jnp.maximum(cnt, 1.0))[:, None, None, None]
    else:
        inv = quant_mul_shr(jnp.asarray(1.0 / run_visible_counts(layout), dtype))[:, None, None, None]
    return (num * inv).reshape(n, h, e)


def _run_blocks(runs):
    """[4, R, R] one-hot block type of key run s for query run r under the ICON mask:
    0 own condition, 1 own QoI (QoI tokens only), 2 earlier conditions, 3 earlier QoIs."""
    R = len(runs)
    M = np.zeros((4, R, R), dtype=np.float32)
    for r, (pr, rr) in enumerate(runs):
        for c, (pc, rc) in enumerate(runs):
            if rc == 2:
                continue
            if pc == pr and rc == 0:
                M[0, r, c] = 1.0
            elif pc == pr and rc == 1 and rr == 1:
                M[1, r, c] = 1.0
            elif pc < pr and rc == 0:
                M[2, r, c] = 1.0
            elif pc < pr and rc == 1:
                M[3, r, c] = 1.0
    return M


def icon_run_attention_blocks(qc, kc, qp, kp, v, layout, key_valid, g_c, g_p, g_self, n_local):
    """Division-free ICON-masked attention with the spike (content) kernel and the per-coordinate place kernels kept
    apart, so each (head, mask block) can weight them with its own static gain (E1), and with the first n_local heads
    restricted to their own pair (E2). With all gains 1 and n_local 0 it equals icon_run_linear_attention_nodiv.
    qc, kc: [N, H, dc] spike features; qp, kp: [N, H, C, P] place-cell features (key side already weighted);
    v: [N, H, e]; g_c: [H, 4]; g_p: [H, 4, C]; g_self: [H]."""
    run_len, runs = layout
    R = len(runs)
    n, h, dc = qc.shape
    C, P = qp.shape[2], qp.shape[3]
    e = v.shape[-1]
    dt = qc.dtype
    if key_valid is not None:
        kvd = key_valid.astype(dt)
        kc = kc * kvd[:, None, None]
        kp = kp * kvd[:, None, None, None]
    role = np.array([rr for _, rr in runs])
    is_key = jnp.asarray((role < 2).astype(np.float32), dt)
    is_q = (role == 2).astype(np.float32)
    M = _run_blocks(runs)
    keep = np.ones((h, 4), dtype=np.float32)
    keep[:n_local, 2:] = 0.0                                     # local heads: no earlier pairs
    Mj = jnp.asarray(M, dt)
    Wc = jnp.einsum("hb,brs->hrs", g_c * jnp.asarray(keep, dt), Mj)
    Wp = jnp.einsum("hbc,brs->hcrs", g_p * jnp.asarray(keep, dt)[:, :, None], Mj)
    qcr, kcr = qc.reshape(R, run_len, h, dc), kc.reshape(R, run_len, h, dc)
    qpr, kpr = qp.reshape(R, run_len, h, C, P), kp.reshape(R, run_len, h, C, P)
    vr = v.reshape(R, run_len, h, e)
    Sc = jnp.einsum("rlhd,rlhe->rhde", kcr, vr) * is_key[:, None, None, None]
    Sp = jnp.einsum("rlhcp,rlhe->rhcpe", kpr, vr) * is_key[:, None, None, None, None]
    num = jnp.einsum("rlhd,rhde->rlhe", qcr, jnp.einsum("hrs,shde->rhde", Wc, Sc))
    num = num + jnp.einsum("rlhcp,rhcpe->rlhe", qpr, jnp.einsum("hcrs,shcpe->rhcpe", Wp, Sp))
    self_s = (jnp.sum(qcr * kcr, -1) + jnp.sum(qpr * kpr, axis=(-2, -1))) * jnp.asarray(is_q, dt)[:, None, None]
    num = num + (self_s * g_self[None, None, :])[..., None] * vr
    n_glob = M.sum(axis=(0, 2)) * run_len + is_q                  # static visible counts per run
    n_loc = (M[0] + M[1]).sum(axis=1) * run_len + is_q
    local = (np.arange(h) < n_local)[None, :]
    cnt = np.where(local, n_loc[:, None], n_glob[:, None])        # [R, H]
    inv = quant_mul_shr(jnp.asarray(1.0 / np.maximum(cnt, 1.0), dt))[:, None, :, None]
    return (num * inv).reshape(n, h, e)


def dense_masked_linear_attention_nodiv(q, k, v, mask):
    """O(N^2) reference for the division-free operator (startup / profiling gates)."""
    m = mask.astype(q.dtype)
    s = jnp.einsum("qhd,khd->hqk", q, k) * m[None]
    num = jnp.einsum("hqk,khe->qhe", s, v)
    return num / jnp.sum(m, axis=-1)[:, None, None]


def dense_masked_linear_attention(q, k, v, mask):
    """O(N^2) reference for the same operator (used only in the startup check)."""
    m = mask.astype(q.dtype)
    if m.ndim == 2:
        m = m[None]
    s = jnp.einsum("qhd,khd->hqk", q, k) * m
    num = jnp.einsum("hqk,khe->qhe", s, v)
    den = jnp.sum(s, axis=-1).T
    return num / jnp.maximum(den, 1.0)[..., None]


def attention_ac_count(q, k, v, role, n_pairs, key_valid=None):
    """Accumulate count of the spike-driven attention, plus neuron-side divides."""
    dtype = q.dtype
    q, k, v = (x * float(conv_k()) for x in (q, k, v))     # spike units (conversion baseline: count / K)
    if key_valid is not None:
        k = k * key_valid.astype(dtype)[:, None, None]
    n_tok, h, d = q.shape
    e = v.shape[-1]
    is_key = (role < 2).astype(dtype)[:, None]
    is_v = (role == 1).astype(dtype)[:, None]
    is_q = (role == 2).astype(dtype)[:, None]
    k1 = jnp.sum(k, -1)
    v1 = jnp.sum(v, -1)
    q1 = jnp.sum(q, -1)
    state = jnp.sum(is_key * k1 * (v1 + 1.0))           # K^T V and key-mass z
    prefix = 2.0 * n_pairs * h * d * (e + 1.0)          # prefix sums of per-pair states
    read = jnp.sum(q1 * (e + 1.0) * (1.0 + is_v))       # each q spike reads a row of S and z
    qk = jnp.sum(q * k, -1)
    self_t = jnp.sum(is_q * qk * (1.0 + v1))
    acs = state + prefix + read + self_t
    divs = jnp.asarray(float(n_tok * h * e), dtype=dtype)
    return acs, divs


# =============================================================================
# Spiking blocks
# =============================================================================

def _resid_init(n_layers: int):
    return nn.initializers.variance_scaling(1.0 / max(n_layers, 1), "fan_in", "truncated_normal")


def _merge(*dicts):
    out = {}
    for dct in dicts:
        for key, val in dct.items():
            out[key] = out.get(key, 0.0) + val
    return out


PLACE_NONPERIODIC = os.environ.get("QIFICON_PLACE_NONPERIODIC", "0") == "1"   # Dirichlet domains: no wrap


def place_features(pos, centers, sigma, shift):
    """Gaussian place-cell features (periodic unless QIFICON_PLACE_NONPERIODIC=1). pos [N], centers [P],
    sigma/shift [H] -> [N,H,P]. Multi-coordinate tokens: pos [N,C], shift [H,C] -> [N,H,C*P], one population
    of P cells per coordinate, so the kernel is the sum of the per-coordinate kernels."""
    if pos.ndim == 2:
        d = (pos[:, None, :] - shift[None, :, :])[..., None] - centers[None, None, None, :]   # [N,H,C,P]
        if not PLACE_NONPERIODIC:
            d = d - jax.lax.stop_gradient(jnp.round(d))
        f = jnp.exp(-0.5 * jnp.square(d / sigma[None, :, None, None]))
        return f.reshape(f.shape[0], f.shape[1], -1)
    d = (pos[:, None] - shift[None, :])[..., None] - centers[None, None, :]
    if not PLACE_NONPERIODIC:
        d = d - jax.lax.stop_gradient(jnp.round(d))        # periodic wrap to [-1/2, 1/2)
    return jnp.exp(-0.5 * jnp.square(d / sigma[None, :, None]))


class QIFSpikingAttention(nn.Module):
    """Spike -> Q/K/V synapses -> ON/OFF QIF -> exact block-linear attention
    (spike kernel + place-cell kernel) -> W_o into the membrane."""

    n_heads: int
    head_dim: int
    model_dim: int
    d_max: int
    n_pairs: int
    n_layers: int
    binary_unroll: bool = False
    signed: bool = True
    analog_o: bool = True
    pos_p: int = 0
    place_spike: bool = False
    layout: tuple | None = None
    d_o: int = 4
    d_place: int = 4
    nodiv: bool = False
    d_in: int = 4
    layer_idx: int = 0

    @nn.compact
    def __call__(self, x, pair_id, role, key_valid=None, pos=None, mix=1.0, train=False):
        seq = x.shape[0]
        H, dh = self.n_heads, self.head_dim
        inner = H * dh
        D, bu = self.d_max, self.binary_unroll

        inp = dict(b_init=B_INIT_IN, ln_scale_init=LN_INIT_IN)
        Di = self.d_in
        s, st_in = InputNeuron(Di, self.signed, group="attn_in", name="sn_in", **inp)(x, mix, train, key_valid)
        qm, sop_q = SpikeDense(inner, Di, bu, name="qif_q")(s)
        km, sop_k = SpikeDense(inner, Di, bu, name="qif_k")(s)
        vm, sop_v = SpikeDense(inner, Di, bu, name="qif_v")(s)

        if self.signed:
            # Q/K features are the nonnegative ON/OFF pair, so q.k >= 0 and
            # same-sign channels match. V is the signed count.
            Dqk = d_qk() or D
            q_on, q_off, st_q = QIFSignedNeuron(Dqk, group="q", name="sn_q")(qm, mix, train, key_valid)
            k_on, k_off, st_k = QIFSignedNeuron(Dqk, group="k", name="sn_k")(km, mix, train, key_valid)
            v_on, v_off, st_v = QIFSignedNeuron(Di, group="v", name="sn_v", **inp)(vm, mix, train, key_valid)
            q = jnp.concatenate([q_on.reshape(seq, H, dh), q_off.reshape(seq, H, dh)], -1)
            k = jnp.concatenate([k_on.reshape(seq, H, dh), k_off.reshape(seq, H, dh)], -1)
            v = (v_on - v_off).reshape(seq, H, dh)
        elif attn_kind() in ("statten", "qkformer"):
            qT, st_q = LIFTrainNeuron(D, group="q", name="sn_q")(qm, mix, train, key_valid)
            kT, st_k = LIFTrainNeuron(D, group="k", name="sn_k")(km, mix, train, key_valid)
            vT, st_v = LIFTrainNeuron(D, group="v", name="sn_v", **inp)(vm, mix, train, key_valid)
            qT, kT, vT = (a.reshape(D, seq, H, dh) for a in (qT, kT, vT))
            q, k, v = qT.sum(0), kT.sum(0), vT.sum(0)        # counts (stats and AC fallback)
        else:
            Dqk = d_qk() or D
            q, st_q = QIFNeuron(Dqk, group="q", name="sn_q")(qm, mix, train, key_valid)
            k, st_k = QIFNeuron(Dqk, group="k", name="sn_k")(km, mix, train, key_valid)
            v, st_v = QIFNeuron(D, group="v", name="sn_v", **inp)(vm, mix, train, key_valid)
            q = q.reshape(seq, H, dh)
            k = k.reshape(seq, H, dh)
            v = v.reshape(seq, H, dh)

        analog_macs = jnp.asarray(0.0, dtype=x.dtype)
        place_qk = None
        q_ac, k_ac = q, k                                  # spike features, for the AC count
        qf, kf = q, k
        if self.pos_p > 0:
            if pos is None:
                raise ValueError("pos_p > 0 needs token positions `pos`.")
            P = self.pos_p
            centers = (jnp.arange(P, dtype=x.dtype) + 0.5) / P
            log_sig0 = jnp.linspace(math.log(POS_SIGMA_MIN), math.log(POS_SIGMA_MAX), H)
            log_sigma = self.param(
                "pos_log_sigma", lambda _k, _s: log_sig0.astype(jnp.float32), (H,)
            )
            n_coord = pos.shape[1] if pos.ndim == 2 else 1         # coordinates per token (1 = the paper's 1-D case)
            def shift_init(_k, shape):
                s0 = np.zeros(shape, dtype=np.float32)
                if len(shape) == 2:                                  # last heads start shifted in time (F)
                    for i, val in enumerate(time_shifts()):
                        s0[shape[0] - 1 - i, 0] = val
                return jnp.asarray(s0)
            shift = self.param("pos_shift", shift_init, (H,) if n_coord == 1 else (H, n_coord))
            log_gain = self.param(
                "pos_log_gain", nn.initializers.constant(math.log(POS_GAIN_INIT)), (H,)
            )
            sigma = jnp.exp(log_sigma).astype(x.dtype)
            # sum_p phi_p(a) phi_p(b) peaks near P*sigma*sqrt(pi); normalise so the
            # kernel peak equals the learned gain for every head width.
            peak = P * sigma * math.sqrt(math.pi)
            if n_coord > 1:
                peak = peak * n_coord                           # the C per-coordinate kernels add at coincidence
            amp = jnp.sqrt(jnp.exp(log_gain).astype(x.dtype) / peak)[None, :, None]
            pos = pos.astype(x.dtype)
            phi_k = place_features(pos, centers, sigma, jnp.zeros_like(shift, dtype=x.dtype))
            phi_q = place_features(pos, centers, sigma, shift.astype(x.dtype))
            if self.place_spike:
                # Place-cell counts in {0..D}; forward exact integer, straight-through backward.
                Dp = self.d_place
                cont_place = "place" in cont_groups()

                def pc(phi):
                    r = float(Dp) * phi
                    if cont_place:
                        return r
                    if neuron_kind() == "qif_time":
                        return time_coded(r, Dp)            # v17: exact time-coded place cells
                    K = conv_k()
                    n = jnp.floor(K * r + (0.5 if half_phase() else 0.0)) / K
                    return jax.lax.stop_gradient(n) + (r - jax.lax.stop_gradient(r))
                n_pk, n_pq = pc(phi_k), pc(phi_q)
                # sum_p n_q n_k ~ Dp^2 * peak; per-head synaptic weight on key place spikes.
                w_key = quant_weight_pow2((jnp.exp(log_gain).astype(x.dtype) / (peak * float(Dp * Dp))))[None, :, None]
                qf = jnp.concatenate([q, n_pq], -1)
                kf = jnp.concatenate([k, w_key * n_pk], -1)
                place_qk = (n_pq.reshape(seq, H, n_coord, P), (w_key * n_pk).reshape(seq, H, n_coord, P))
                q_ac = jnp.concatenate([q, n_pq], -1)
                k_ac = jnp.concatenate([k, n_pk], -1)
            else:
                phi_k = amp * phi_k
                phi_q = amp * phi_q
                qf = jnp.concatenate([q, phi_q], -1)
                kf = jnp.concatenate([k, phi_k], -1)
                # key-side state (static weight x value spike) and query-side read, as MACs
                analog_macs = analog_macs + 2.0 * seq * H * P * (dh + 1.0)

        acs, divs = attention_ac_count(q_ac, k_ac, jnp.abs(v), role, self.n_pairs, key_valid)
        if attn_kind() == "sdsa":
            # Spike-driven Self-Attention (SDT V1) under the ICON mask: per head and channel the state is
            # sum_{j visible} k_j * v_j (element-wise, no q.k product), scaled by the static 1/N_vis,
            # re-encoded by a spiking neuron, then gated element-wise by the query spikes.
            if self.signed or self.pos_p > 0 or self.layout is None:
                raise ValueError("QIFICON_ATTN=sdsa needs QIFICON_SIGNED=0, QIFICON_POS_P=0 and the run layout")
            o_state = icon_run_sdsa_state(q, k, v, self.layout, key_valid)
            s_state, st_sd = QIFNeuron(D, group="sdsa", name="sn_sdsa")(o_state.reshape(seq, inner), mix, train)
            o = q * s_state.reshape(seq, H, dh)
            st_q = _merge(st_q, st_sd)
            divs = jnp.asarray(0.0, dtype=x.dtype)
        elif attn_kind() in ("statten", "qkformer"):
            if self.signed or self.pos_p > 0 or self.layout is None or neuron_kind() != "lif":
                raise ValueError("QIFICON_ATTN=statten/qkformer needs QIFICON_SIGNED=0, QIFICON_POS_P=0, "
                                 "QIFICON_NEURON=lif and the run layout")
            if attn_kind() == "qkformer" and self.layer_idx < 2:
                # Q-K token attention (QKFormer stages 1-2): per head, the summed query spikes drive a LIF
                # (attn_lif) whose spikes gate the key spikes. No token mixing, no V.
                aT, st_a = LIFTrainNeuron(D, group="attn", name="sn_attn")(qT.sum(-1), mix, train, key_valid,
                                                                            seq_input=True)
                oT = aT[..., None] * kT
                acs = jnp.sum(qT)                              # one add per query spike
            else:
                chunk = 1 if attn_kind() == "qkformer" else statten_chunk()
                aT = icon_run_chunk_attention(qT, kT, vT, self.layout, key_valid, chunk)
                oT, st_a = LIFTrainNeuron(D, group="attn", name="sn_attn")(aT.reshape(D, seq, inner), mix, train,
                                                                            key_valid, seq_input=True)
                oT = oT.reshape(D, seq, H, dh)
                acs = sum(attention_ac_count(qT[t], kT[t], vT[t], role, self.n_pairs, key_valid)[0] * chunk
                          for t in range(D))                   # binary products per step; each state read per chunk
            o = oT.sum(0)                                      # spike count of the attention output
            st_q = _merge(st_q, st_a)
            divs = jnp.asarray(0.0, dtype=x.dtype)
        elif self.nodiv:
            if self.layout is None:
                raise ValueError("division-free attention needs the static run layout")
            if block_gains() or local_heads() > 0:
                if place_qk is None:                       # no place cells (ablation): an empty place kernel
                    z = jnp.zeros((seq, H, 1, 1), x.dtype)
                    place_qk = (z, z)
                C = place_qk[0].shape[2]
                if block_gains():
                    g_c = jnp.exp(self.param("blk_log_gc", nn.initializers.zeros, (H, 4))).astype(x.dtype)
                    g_p = jnp.exp(self.param("blk_log_gp", nn.initializers.zeros, (H, 4, C))).astype(x.dtype)
                    g_s = jnp.exp(self.param("blk_log_gself", nn.initializers.zeros, (H,))).astype(x.dtype)
                else:
                    g_c, g_p, g_s = (jnp.ones((H, 4), x.dtype), jnp.ones((H, 4, C), x.dtype), jnp.ones((H,), x.dtype))
                o = icon_run_attention_blocks(q, k, place_qk[0], place_qk[1], v, self.layout, key_valid,
                                              quant_mul_shr(g_c), quant_mul_shr(g_p), quant_mul_shr(g_s), local_heads())
            else:
                o = icon_run_linear_attention_nodiv(qf, kf, v, self.layout, key_valid)
            divs = jnp.asarray(0.0, dtype=x.dtype)      # static scale folds into sn_o's threshold
        elif self.layout is not None:
            o = icon_run_linear_attention(qf, kf, v, self.layout, key_valid)
        else:
            o = icon_block_linear_attention(qf, kf, v, pair_id, role, self.n_pairs, key_valid)

        if self.analog_o:
            y = nn.Dense(
                self.model_dim, kernel_init=_resid_init(self.n_layers), name="qif_o"
            )(o.reshape(seq, inner))
            sop_o = jnp.asarray(0.0, dtype=x.dtype)
            analog_macs = analog_macs + float(seq * inner * self.model_dim)
            st_o = {}
        else:
            so, st_o = InputNeuron(self.d_o, self.signed, group="o", name="sn_o", **inp)(
                o.reshape(seq, inner), mix, train, key_valid
            )
            y, sop_o = SpikeDense(
                self.model_dim, self.d_o, bu, kernel_init=_resid_init(self.n_layers), name="qif_o"
            )(so)

        st = _merge(st_in, st_q, st_k, st_v, st_o)
        st["sops"] = sop_q + sop_k + sop_v + sop_o
        st["attn_acs"] = acs
        st["div_ops"] = divs
        st["analog_macs"] = analog_macs
        return y, st


class QIFMLP(nn.Module):
    """Spike -> up synapse -> QIF -> down synapse (ICON FFN width).

    The input neuron is ON/OFF when signed; the hidden neuron stays one-sided
    (it is the nonlinearity, and one-sided keeps it sparse).
    """

    hidden_dim: int
    out_dim: int
    d_max: int
    n_layers: int
    binary_unroll: bool = False
    signed: bool = True
    d_in: int = 4

    @nn.compact
    def __call__(self, x, mix=1.0, train=False, valid=None):
        D, bu = self.d_max, self.binary_unroll
        s, st_in = InputNeuron(
            self.d_in, self.signed, b_init=B_INIT_IN, ln_scale_init=LN_INIT_IN, group="mlp_in", name="sn_in"
        )(x, mix, train, valid)
        h, sop_up = SpikeDense(self.hidden_dim, self.d_in, bu, name="qif_up")(s)
        sh, st_h = QIFNeuron(D, b_init=B_INIT_HID, group="hidden", name="sn_hidden")(h, mix, train, valid)
        y, sop_dn = SpikeDense(
            self.out_dim, D, bu, kernel_init=_resid_init(self.n_layers), name="qif_down"
        )(sh)
        st = _merge(st_in, st_h)
        st["sops"] = sop_up + sop_dn
        return y, st


class QIFThetaBackbone(nn.Module):
    """L x (membrane += SpikingAttn(spikes); membrane += SpikingMLP(spikes)), final LN."""

    n_layers: int
    n_heads: int
    head_dim: int
    model_dim: int
    widening_factor: int
    n_pairs: int = 6
    d_max: int = 4
    binary_unroll: bool = False
    remat: bool = False
    n_latent: int = QIF_N_LATENT
    n_virtual: int = QIF_N_VIRTUAL
    signed: bool = True
    analog_o: bool = True
    pos_p: int = 0
    place_spike: bool = False
    fast_attn: bool = True
    d_o: int = 4
    d_place: int = 4
    nodiv: bool = False
    d_in: int = 4
    post_norm: bool = False

    @nn.compact
    def __call__(self, inputs, index_pos, key_valid=None, pos=None, return_stats: bool = False,
                 train: bool = False, pure_bn: bool = False):
        layout = static_run_layout(index_pos) if (self.fast_attn or self.nodiv) else None
        # PTBN blend factor theta_p lives in batch_stats so eval always sees the current value.
        mix = self.variable("batch_stats", "ptbn_mix", lambda: jnp.asarray(1.0, jnp.float32)).value
        if pure_bn:
            mix = 0.0                                # static: theta_p has reached 0
        index_pos = jnp.asarray(index_pos)
        pair_id = index_pos // 3
        role = index_pos % 3
        x = inputs
        seq, dim = x.shape
        per_layer = []
        # train (a bool or the batch axis name) must stay static under remat; self counts as argument 0
        attn_cls = nn.remat(QIFSpikingAttention, static_argnums=(7,)) if self.remat else QIFSpikingAttention
        mlp_cls = nn.remat(QIFMLP, static_argnums=(3,)) if self.remat else QIFMLP
        for i in range(self.n_layers):
            y, st_a = attn_cls(
                n_heads=self.n_heads,
                head_dim=self.head_dim,
                model_dim=self.model_dim,
                d_max=self.d_max,
                n_pairs=self.n_pairs,
                n_layers=self.n_layers,
                binary_unroll=self.binary_unroll,
                signed=self.signed,
                analog_o=self.analog_o,
                pos_p=self.pos_p,
                place_spike=self.place_spike,
                layout=layout,
                d_o=self.d_o,
                d_place=self.d_place,
                nodiv=self.nodiv,
                d_in=self.d_in,
                layer_idx=i,
                name=f"qif_mixer_{i}",
            )(x, pair_id, role, key_valid, pos, mix, train)
            x = quant_fixed(x + y)                      # membrane shortcut (24-bit fixed point if enabled)
            if self.post_norm:                          # v13b: normalise the membrane stream (post-norm)
                x = PTBNorm(1.0, name=f"post_attn_{i}")(x, mix, train, key_valid)
            y, st_m = mlp_cls(
                hidden_dim=self.model_dim * self.widening_factor,
                out_dim=self.model_dim,
                d_max=self.d_max,
                n_layers=self.n_layers,
                binary_unroll=self.binary_unroll,
                signed=self.signed,
                d_in=self.d_in,
                name=f"qif_mlp_{i}",
            )(x, mix, train, key_valid)
            x = quant_fixed(x + y)                      # membrane shortcut
            if self.post_norm:
                x = PTBNorm(1.0, name=f"post_mlp_{i}")(x, mix, train, key_valid)
            st = _merge(st_a, st_m)
            # residual adds, plus the post-norm per-channel affine (2 ops/element) if enabled
            st["residual_adds"] = jnp.asarray((2.0 + (4.0 if self.post_norm else 0.0)) * seq * dim, dtype=x.dtype)
            per_layer.append(st)
        if final_norm_ptbn():
            x = PTBNorm(1.0, name="ln_out_ptbn")(x, mix, train, key_valid)   # v15: per-channel affine at inference
        else:
            x = nn.LayerNorm(name="ln_out")(x)

        if not return_stats:
            return x

        def stack(key):
            return jnp.stack([jnp.asarray(s[key], dtype=x.dtype) for s in per_layer])

        spikes = stack("spikes")
        neurons = stack("neurons")
        sops = stack("sops")
        capacity = stack("capacity")
        rates = spikes / capacity
        ops_per = 4.0 if use_ptbn() else float(NEURON_OPS_PER_ELEM)   # BN folds into the neuron
        neuron_ops = neurons * ops_per + stack("div_ops")
        stats_out = {
            "n_net_spikes_per_layer": spikes,
            "n_events_per_layer": sops,
            "n_net_spikes_total": jnp.sum(spikes),
            "n_events_total": jnp.sum(sops),
            "synaptic_sops_total": jnp.sum(sops),
            "attn_acs_total": jnp.sum(stack("attn_acs")),
            "analog_macs_total": jnp.sum(stack("analog_macs")),
            "residual_adds_total": jnp.sum(stack("residual_adds")),
            "neuron_ops_total": jnp.sum(neuron_ops),
            "n_neurons_total": jnp.sum(neurons),
            "mean_rate_per_layer": rates,
            "mean_rate": jnp.sum(spikes) / jnp.sum(capacity),
            "x_end_finite_frac": jnp.mean(jnp.isfinite(x).astype(x.dtype)),
        }
        return x, stats_out


# =============================================================================
# Operation / energy accounting
# =============================================================================

def icon_transformer_macs(seq_len: int, n_layers: int, model_dim: int, widening: int) -> dict:
    s, d, l, w = seq_len, model_dim, n_layers, widening
    attn_proj = 4 * s * d * d
    attn_scores = 2 * s * s * d
    mlp = 2 * s * d * (w * d)
    per_layer = attn_proj + attn_scores + mlp
    return {
        "seq_len": s,
        "n_layers": l,
        "attn_proj_macs": attn_proj * l,
        "attn_scores_macs": attn_scores * l,
        "mlp_macs": mlp * l,
        "total_macs": per_layer * l,
        "kind": "dense_transformer",
        "theoretical_energy_j": (per_layer * l) * E_MAC_J,
    }


def qificon_op_estimate(
    stats: dict,
    seq_len: int,
    n_layers: int,
    model_dim: int,
    widening: int,
    in_dim: int = 2,
    out_dim: int = 1,
    n_heads: int = 8,
    head_dim: int = 32,
    **_unused,
) -> dict:
    """
    Energy from MEASURED spike statistics of one test-mode inference.

    stats: scalar floats from QIFICON_LM.predict_with_stats (synaptic_sops_total,
    attn_acs_total, residual_adds_total, neuron_ops_total, mean_rate, ...).
    """
    s, d = seq_len, model_dim
    D = spike_window()
    analog_macs = s * in_dim * d + s * d * out_dim            # encoder + readout
    analog_macs += float(stats.get("analog_macs_total", 0.0))  # v9: W_o on attention ratio, place kernel
    sops = float(stats.get("synaptic_sops_total", 0.0))
    attn_acs = float(stats.get("attn_acs_total", 0.0))
    resid = float(stats.get("residual_adds_total", 0.0)) + s * d   # + positional add
    neuron_ops = float(stats.get("neuron_ops_total", 0.0))
    rate = float(stats.get("mean_rate", 0.0))

    e_analog = analog_macs * E_MAC_J
    e_neuron = neuron_ops * E_MAC_J
    e_syn = sops * E_AC_J
    e_attn = attn_acs * E_AC_J
    e_res = resid * E_AC_J
    e_total = e_analog + e_neuron + e_syn + e_attn + e_res
    icon = icon_transformer_macs(s, n_layers, d, widening)
    return {
        "seq_len": s,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "t_steps": D,
        "spike_window_D": D,
        "ssa_scale": SSA_SCALE,
        "n_latent": QIF_N_LATENT,
        "n_virtual": QIF_N_VIRTUAL,
        "dense_macs": analog_macs,
        "attn_rate_macs": 0,
        "attn_sops": attn_acs,
        "event_synops": sops,
        "residual_adds": resid,
        "neuron_ops": neuron_ops,
        "mean_rate_used": rate,
        "mix_is_rate_mac": False,
        "kind": "spiking_exact_qif_v13",
        "note": (
            "Every backbone synapse (Q/K/V/O, MLP-up/down) takes only signed spike counts in "
            "{-D..D} (ternary planes at inference); attention is exact block-linear on content "
            "spikes and place-cell spikes; only encoder and readout are MACs "
            "(plus W_o / place products if QIFICON_ANALOG_O=1 / QIFICON_PLACE_SPIKE=0). "
            "Neuron-side ops (membrane LN, count, attention divide) charged at E_MAC. "
            "Memory traffic not modelled; compare mean_rate with the ~5-6% break-even "
            "reported by Yan et al. (arXiv:2409.08290) for T~5."
        ),
        "theoretical_mix_energy_j": e_attn,
        "theoretical_dense_energy_j": e_analog + e_syn + e_res + e_neuron,
        "theoretical_energy_j": e_total,
        "energy_breakdown_j": {
            "analog_mac": e_analog,
            "neuron_ops": e_neuron,
            "synaptic_ac": e_syn,
            "attention_ac": e_attn,
            "residual_ac": e_res,
        },
        "icon_dense_energy_j_same_len": icon["theoretical_energy_j"],
        "energy_ratio_vs_icon": e_total / max(icon["theoretical_energy_j"], 1e-30),
        "e_mac_j": E_MAC_J,
        "e_ac_j": E_AC_J,
    }