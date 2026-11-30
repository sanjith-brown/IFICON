# -*- coding: utf-8 -*-
"""
QIFICON: ICON Burgers with the transformer backbone replaced by a TRULY SPIKING
exact-QIF backbone. Apple-to-apple vs the trained ICON run (job 6496423).

Original ICON script is untouched (icon_burgers.py). This is the parallel entry.

Hyperparameters (data, steps, batch, lr, warmup/decay, seed, width, depth)
match ICON unless noted. Backbone is QIFICON v4 (see qificon_backbone.py):
  - excitable QIF neurons, exact spike count n = floor(D*sqrt(relu(u-b))) in {0..D}
  - every synaptic layer inside the backbone consumes spikes only
  - membrane-shortcut residuals, exact block-linear ICON-masked attention on spikes
  - no softmax, no ICON distillation. QIFICON_T = D (default 4).
Extra env knobs: QIFICON_RATE_LAMBDA (default 1e-4), QIFICON_RATE_TARGET (0.10).

v13: v12c + QIFICON_POST_NORM (v13b: PTBN on the membrane stream after each
residual add) and QIFICON_D_IN / QIFICON_B_INIT_HID (v13a: synapse-input
neuron transfer function).

v12c: standard SDT-style BN in PTBN. Training uses batch statistics pooled
over all prompts of the batch (pmean over the vmapped axis), with gradients
through them. Evaluation uses running statistics recalibrated on training
batches ("precise BN"). The LN -> BN blend runs over 80% of the steps.
QIFICON_DEGRADE_GATE=1 exits nonzero if the final raw val rel-L2 is > 1.3x the
best seen, or the firing rate drifted above 0.28 (used by the short test run).

v12b: v12 with train/eval-consistent BN (running statistics in the forward
pass, pooled over the batch, no gradient through them), a static pure-BN
train step once theta_p = 0, and a startup gate that train-mode and eval-mode
forwards agree.

v12: spike-driven in the SDT V1/V3 sense (PTBN membrane normalisation, BN at
inference; division-free attention with a static per-run scale), trained with
a rate-matched straight-through surrogate with exponential tails and random QIF
start phases. QIFICON_MODEL selects the model trained by the same loop:
  qificon      v12 (default)
  v12_rate     v12 with every neuron continuous (ANN twin; isolates spiking)
  icon_linear  ICON (GELU MLP, post-LN) with the same run-level place-kernel
               linear attention, elu+1 features (isolates linear vs softmax)
  icon_ema     original softmax ICON, same loop and EMA (fair baseline)

v11: v10 with the synaptic-input quantisers started at a good operating point
(b=0.05, membrane gain 0.4), D_o=8 on the attention-output population feeding
W_o, D_place=16 place cells, EMA every QIFICON_EMA_EVERY steps, and jitted
inference benchmarks for both ICON and QIFICON (eager numbers kept, labelled).

v10: v9 with run-level exact attention (speed), spiking W_o input and spiking
place cells (every backbone synapse spike-driven). Env QIFICON_FAST_ATTN,
QIFICON_PLACE_SPIKE; QIFICON_ANALOG_O now defaults to 0.

v9 (see qificon_backbone.py): half-phase QIF (round), ON/OFF signed QIF
populations, place-cell positional kernel in the block-linear attention, and
no re-quantisation before W_o. Env switches QIFICON_HALF_PHASE, QIFICON_SIGNED,
QIFICON_POS_P, QIFICON_ANALOG_O. Training adds an EMA of the parameters
(QIFICON_EMA, default 0.9995; 0 disables). The EMA weights are the ones
evaluated after training; the raw-weight validation is printed next to them.
"""

from __future__ import annotations

from collections import namedtuple
from typing import Tuple
import json
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
import jax.tree_util as tree
from flax import linen as nn
from flax.linen import MultiHeadDotProductAttention
from flax import serialization
import optax
from einshape import jax_einshape as einshape

_HERE = os.path.dirname(os.path.abspath(__file__))
_VENDOR = os.environ.get("SPIKEGD_PATH", os.path.join(_HERE, "..", "..", "vendor", "spikegd"))
if _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)

import qificon.icon_utils as mu
from qificon_ext.backbone import (
    QDense,
    quant_fixed,
    graded_spikes,
    weight_bits,
    fixed_point,
    final_norm_ptbn,
    qif_count_ladder,
    qif_exact_count,
    QIFThetaBackbone,
    count_params,
    icon_transformer_macs,
    qificon_op_estimate,
    ssa_time_steps,
    use_remat,
    signed_neurons,
    analog_o,
    pos_centers,
    half_phase,
    fast_attn,
    place_spike,
    d_o,
    d_place,
    cont_groups,
    B_INIT_IN,
    LN_INIT_IN,
    B_INIT_HID,
    post_norm,
    d_in,
    ALL_GROUPS,
    use_ptbn,
    nodiv_attn,
    place_features,
    run_visible_counts,
    icon_run_linear_attention_nodiv,
    dense_masked_linear_attention_nodiv,
    POS_SIGMA_MIN,
    POS_SIGMA_MAX,
    POS_GAIN_INIT,
    static_run_layout,
    icon_run_linear_attention,
    icon_block_linear_attention,
    dense_masked_linear_attention,
)


# =============================================================================
# 0. User configuration
# =============================================================================

seed = 0

# Prompt structure.
demo_num = int(os.environ.get("QIFICON_DEMO_NUM", "5"))   # demos per prompt (0 = plain operator network)
num_pairs = demo_num + 1                                   # demos + 1 question pair
n_grid = 100           # tokens per condition/QoI function

# Random initial condition settings.
n_modes = 16
fourier_decay = 1.0
bias_scale = 0.0
initial_amp = 0.7      # smaller is easier / safer for small viscosity
normalize_each_function = False

# Burgers hidden viscosity distribution. The model never receives c.
# For a first run, use (0.005, 0.05). For harder nearly-inviscid cases,
# try (0.001, 0.02) and increase n_solver_steps / solver_grid.
T_final = 0.25
c_range: Tuple[float, float] = (0.005, 0.05)

# Offline dataset size.
offline_train = True
num_train_operators = int(os.environ.get("QIFICON_NUM_TRAIN_OPS", "2000"))
pairs_per_operator = 20
num_val_operators = int(os.environ.get("QIFICON_NUM_VAL_OPS", "128"))

# Solver resolution and accuracy.
# solver_grid is the actual PDE grid. If equal to n_grid, no downsampling is needed.
solver_grid = n_grid
n_solver_steps = 800           # increase for smaller c or sharper initial data
generation_chunk_ops = 64      # generate offline pool in operator chunks

# Training setup. Defaults match ICON; override via env for smoke tests.
batch_size = int(os.environ.get("QIFICON_BATCH", "4"))
num_steps = int(os.environ.get("QIFICON_NUM_STEPS", "200000"))
print_every = int(os.environ.get("QIFICON_PRINT_EVERY", "2000"))
learning_rate = float(os.environ.get("QIFICON_LR", "2e-4"))
weight_decay = 1e-4
warmup_steps = 2000
clip_norm = 1.0
val_eval_batch_size = 1

# Spike-rate regulariser (hinge above target). 0 disables it.
RATE_LAMBDA = float(os.environ.get("QIFICON_RATE_LAMBDA", "1e-4"))
RATE_TARGET = float(os.environ.get("QIFICON_RATE_TARGET", "0.10"))

# Exponential moving average of the parameters, used for evaluation. 0 disables.
EMA_DECAY = float(os.environ.get("QIFICON_EMA", "0.9995"))
# Update the EMA every k steps with decay^k: same averaging horizon, 1/k the cost.
EMA_EVERY = max(int(os.environ.get("QIFICON_EMA_EVERY", "10")), 1)

# v12: which model this run trains (see header), and the training schedules.
# Comparison study: PDE family and fixed-operator mode (benchmarks/qificon/problems.py).
PROBLEM = os.environ.get("QIFICON_PROBLEM", "burgers")
FIXED_OP = os.environ.get("QIFICON_FIXED_OP", "0") == "1"
BENCH_OUT = os.environ.get("QIFICON_BENCH_OUT", "")        # metrics.json destination for bench runs
BENCH_MODE = PROBLEM != "burgers" or FIXED_OP or os.environ.get("QIFICON_BENCH_REPORT", "0") == "1"
# Protocol (PROTOCOL.md): data keys fixed at seed 0; QIFICON_SEED changes init, batch order, phases only.
MODEL_SEED = int(os.environ.get("QIFICON_SEED", "0"))
DATA_NPZ = os.environ.get("QIFICON_DATA_NPZ", "")            # fixed-operator track: shared exported arrays
TEST_KEY = 20260930                                         # held-out in-context test pool (256 operators)
N_TEST_OPS = int(os.environ.get("QIFICON_NUM_TEST_OPS", "256"))

MODEL = os.environ.get("QIFICON_MODEL", "qificon")
if MODEL not in ("qificon", "v12_rate", "icon_linear", "icon_ema", "theta"):
    raise ValueError(f"unknown QIFICON_MODEL={MODEL}")
if MODEL == "v12_rate":
    os.environ["QIFICON_CONT_GROUPS"] = ALL_GROUPS     # every neuron continuous (ANN twin)
IS_SNN = MODEL == "qificon"                  # integer spikes: binary-plane checks apply
HAS_STATS = MODEL in ("qificon", "v12_rate")  # QIFICON backbone (stats, batch_stats)
DITHER = os.environ.get("QIFICON_DITHER", "1") == "1" and IS_SNN
DITHER_STOP = float(os.environ.get("QIFICON_DITHER_STOP", "0.8"))   # fraction of steps with random phase
PTBN_FRAC = float(os.environ.get("QIFICON_PTBN_FRAC", "0.8"))       # LN -> BN over this fraction
RECAL_EVAL = int(os.environ.get("QIFICON_RECAL_EVAL", "20"))        # BN recalibration batches for EMA eval
RECAL_FINAL = int(os.environ.get("QIFICON_RECAL_FINAL", "200"))     # ... for the final raw / EMA evaluation
DEGRADE_GATE = os.environ.get("QIFICON_DEGRADE_GATE", "0") == "1"

save_every = int(os.environ.get("QIFICON_SAVE_EVERY", "10000"))
ckpt_dir = os.environ.get("QIFICON_CKPT_DIR", "./qificon_burgers_viscosity_ckpt")
os.makedirs(ckpt_dir, exist_ok=True)
# Default ON: Jacobian/spectrum diagnostics hung the v1 job for >90 min.
SKIP_HEAVY_DIAGNOSTICS = os.environ.get("QIFICON_SKIP_HEAVY_DIAGNOSTICS", "1") == "1"
ICON_CKPT_PATH = os.environ.get(
    "ICON_CKPT_PATH",
    "runs/icon_burgers_ckpt/params_step_200000.msgpack",
)

MODEL_SIZE = "paper_like"  # options: 'paper_like', 'small'

if MODEL_SIZE == "paper_like":
    model_config = {
        "demo_max_num": num_pairs,
        "index_mode": "learn",
        "transformer": {
            "n_layers": int(os.environ.get("QIFICON_NLAYERS", "6")),                  # review: ANN Pareto sweep
            "n_heads": int(os.environ.get("QIFICON_DMODEL", "256")) // 32,
            "head_dim": 32,
            "model_dim": int(os.environ.get("QIFICON_DMODEL", "256")),
            "widening_factor": int(os.environ.get("QIFICON_WIDEN", "4")),   # v16: 2 (narrower MLP)
        },
        "out_dim": 1,
    }
elif MODEL_SIZE == "small":
    model_config = {
        "demo_max_num": num_pairs,
        "index_mode": "learn",
        "transformer": {
            "n_layers": 4,
            "n_heads": 4,
            "head_dim": 32,
            "model_dim": 128,
            "widening_factor": 4,
        },
        "out_dim": 1,
    }
else:
    raise ValueError(f"Unknown MODEL_SIZE={MODEL_SIZE}")


# =============================================================================
# 1. Data containers
# =============================================================================

Data = namedtuple(
    "Data",
    [
        "demo_cond_k", "demo_cond_v", "demo_cond_mask",
        "demo_qoi_k", "demo_qoi_v", "demo_qoi_mask",
        "quest_cond_k", "quest_cond_v", "quest_cond_mask",
        "quest_qoi_k", "quest_qoi_mask",
    ],
)

RawBurgers = namedtuple(
    "RawBurgers",
    ["cond_k", "cond_v", "qoi_k", "qoi_v", "c", "coeff_sin", "coeff_cos", "bias"],
)


# =============================================================================
# 2. Random initial functions
# =============================================================================

def eval_random_fourier(
    x: jnp.ndarray,
    coeff_sin: jnp.ndarray,
    coeff_cos: jnp.ndarray,
    bias: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate random periodic functions."""
    n_modes_local = coeff_sin.shape[-1]
    modes = jnp.arange(1, n_modes_local + 1, dtype=x.dtype)
    phase = 2.0 * jnp.pi * x[..., None] * modes
    y = jnp.sum(
        coeff_sin[..., None, :] * jnp.sin(phase)
        + coeff_cos[..., None, :] * jnp.cos(phase),
        axis=-1,
    )
    return y + bias[..., None]


def maybe_normalize_pair(cond_v: jnp.ndarray, qoi_v: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    if not normalize_each_function:
        return cond_v, qoi_v
    mean = jnp.mean(cond_v, axis=2, keepdims=True)
    std = jnp.std(cond_v, axis=2, keepdims=True) + 1e-6
    return (cond_v - mean) / std, (qoi_v - mean) / std


# =============================================================================
# 3. Periodic Burgers solver
# =============================================================================

def _burgers_rhs(u: jnp.ndarray, c: jnp.ndarray, k: jnp.ndarray, dealias: jnp.ndarray) -> jnp.ndarray:
    """
    RHS for u_t + u u_x = c u_xx using conservative spectral form:
        u_t = -0.5 * d_x(u^2) + c u_xx.

    u: [B, N]
    c: [B]
    k: [N], angular wave numbers 2*pi*m
    dealias: [N] boolean / float mask for 2/3 dealiasing.
    """
    u_hat = jnp.fft.fft(u, axis=-1)
    u2_hat = jnp.fft.fft(u * u, axis=-1) * dealias

    nonlin = -0.5 * jnp.fft.ifft(1j * k * u2_hat, axis=-1).real
    diff = c[:, None] * jnp.fft.ifft(-(k ** 2) * u_hat, axis=-1).real
    return nonlin + diff


def _rk4_step(u: jnp.ndarray, c: jnp.ndarray, dt: float, k: jnp.ndarray, dealias: jnp.ndarray) -> jnp.ndarray:
    k1 = _burgers_rhs(u, c, k, dealias)
    k2 = _burgers_rhs(u + 0.5 * dt * k1, c, k, dealias)
    k3 = _burgers_rhs(u + 0.5 * dt * k2, c, k, dealias)
    k4 = _burgers_rhs(u + dt * k3, c, k, dealias)
    return u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def solve_burgers_batch(u0: jnp.ndarray, c: jnp.ndarray, T: float, nsteps: int) -> jnp.ndarray:
    """
    Solve a batch of periodic viscous Burgers equations.

    u0: [B, N]
    c:  [B]
    return u(T): [B, N]

    Notes:
      - Explicit RK4 is simple and robust for the moderate settings here.
      - For smaller viscosity or sharper profiles, increase nsteps and/or N.
    """
    N = u0.shape[-1]
    dt_step = T / float(nsteps)

    freq = jnp.fft.fftfreq(N, d=1.0 / N)
    k = 2.0 * jnp.pi * freq
    dealias = (jnp.abs(freq) <= (N / 3.0)).astype(jnp.complex64)

    def body(u, _):
        return _rk4_step(u, c, dt_step, k, dealias), None

    uT, _ = jax.lax.scan(body, u0, xs=None, length=nsteps)
    return uT


solve_burgers_batch_jit = jax.jit(solve_burgers_batch, static_argnames=("nsteps",))


# =============================================================================
# 4. Offline data generation
# =============================================================================

def generate_burgers_raw_data(
    key: jax.Array,
    num_operators: int,
    pairs_per_operator: int,
    n_grid: int = 100,
    n_modes: int = 8,
    c_range: Tuple[float, float] = (0.005, 0.05),
    T_final: float = 0.25,
    fourier_decay: float = 1.0,
    bias_scale: float = 0.0,
    initial_amp: float = 0.7,
    n_solver_steps: int = 800,
) -> RawBurgers:
    """
    Generate an offline pool:
        [num_operators, pairs_per_operator] input-output pairs.

    Each operator has one hidden viscosity c. All pairs under the same operator
    use the same c but different initial functions.
    """
    key_c, key_coef, key_bias = jax.random.split(key, 3)

    c = jax.random.uniform(
        key_c,
        shape=(num_operators,),
        minval=c_range[0],
        maxval=c_range[1],
    )

    modes = jnp.arange(1, n_modes + 1, dtype=jnp.float32)
    scale = initial_amp / (modes ** fourier_decay)

    coeff = jax.random.normal(
        key_coef,
        shape=(num_operators, pairs_per_operator, 2, n_modes),
    ) * scale
    coeff_sin = coeff[:, :, 0, :]
    coeff_cos = coeff[:, :, 1, :]
    bias = bias_scale * jax.random.normal(key_bias, shape=(num_operators, pairs_per_operator))

    x = jnp.linspace(0.0, 1.0, n_grid, endpoint=False, dtype=jnp.float32)
    x_full = jnp.broadcast_to(x, (num_operators, pairs_per_operator, n_grid))

    cond_k = x_full[..., None]
    qoi_k = x_full[..., None]

    cond_v0 = eval_random_fourier(x_full, coeff_sin, coeff_cos, bias)

    flat_u0 = cond_v0.reshape(num_operators * pairs_per_operator, n_grid)
    flat_c = jnp.repeat(c, pairs_per_operator)
    flat_uT = solve_burgers_batch_jit(flat_u0, flat_c, T_final, nsteps=n_solver_steps)

    cond_v = cond_v0[..., None]
    qoi_v = flat_uT.reshape(num_operators, pairs_per_operator, n_grid, 1)

    cond_v, qoi_v = maybe_normalize_pair(cond_v, qoi_v)

    return RawBurgers(
        cond_k=cond_k.astype(jnp.float32),
        cond_v=cond_v.astype(jnp.float32),
        qoi_k=qoi_k.astype(jnp.float32),
        qoi_v=qoi_v.astype(jnp.float32),
        c=c.astype(jnp.float32),
        coeff_sin=coeff_sin.astype(jnp.float32),
        coeff_cos=coeff_cos.astype(jnp.float32),
        bias=bias.astype(jnp.float32),
    )


def concat_raw_burgers(raw_list: list[RawBurgers]) -> RawBurgers:
    return RawBurgers(
        cond_k=jnp.concatenate([r.cond_k for r in raw_list], axis=0),
        cond_v=jnp.concatenate([r.cond_v for r in raw_list], axis=0),
        qoi_k=jnp.concatenate([r.qoi_k for r in raw_list], axis=0),
        qoi_v=jnp.concatenate([r.qoi_v for r in raw_list], axis=0),
        c=jnp.concatenate([r.c for r in raw_list], axis=0),
        coeff_sin=jnp.concatenate([r.coeff_sin for r in raw_list], axis=0),
        coeff_cos=jnp.concatenate([r.coeff_cos for r in raw_list], axis=0),
        bias=jnp.concatenate([r.bias for r in raw_list], axis=0),
    )


def generate_burgers_pool_in_chunks(key: jax.Array, num_operators: int, pairs_per_operator: int) -> RawBurgers:
    """Generate offline pool in chunks to avoid memory spikes."""
    raw_chunks = []
    n_done = 0
    chunk_id = 0
    while n_done < num_operators:
        n_chunk = min(generation_chunk_ops, num_operators - n_done)
        key_i = jax.random.fold_in(key, chunk_id)
        raw_i = generate_burgers_raw_data(
            key_i,
            num_operators=n_chunk,
            pairs_per_operator=pairs_per_operator,
            n_grid=n_grid,
            n_modes=n_modes,
            c_range=c_range,
            T_final=T_final,
            fourier_decay=fourier_decay,
            bias_scale=bias_scale,
            initial_amp=initial_amp,
            n_solver_steps=n_solver_steps,
        )
        raw_chunks.append(jax.device_get(raw_i))
        n_done += n_chunk
        chunk_id += 1
        print(f"  generated {n_done}/{num_operators} operators")
    return concat_raw_burgers(raw_chunks)


# =============================================================================
# 5. ICON data construction and offline prompt sampling
# =============================================================================

def build_icon_data(raw: RawBurgers, demo_num: int = 5) -> tuple[Data, jnp.ndarray]:
    """
    Convert a raw prompt batch into ICON Data.
    raw fields should have shape [bs, num_pairs, n_grid, ...].
    """
    bs = raw.cond_k.shape[0]
    cond_len = raw.cond_k.shape[2]
    qoi_len = raw.qoi_k.shape[2]

    data = Data(
        demo_cond_k=raw.cond_k[:, :demo_num],
        demo_cond_v=raw.cond_v[:, :demo_num],
        demo_cond_mask=jnp.ones((bs, demo_num, cond_len), dtype=bool),
        demo_qoi_k=raw.qoi_k[:, :demo_num],
        demo_qoi_v=raw.qoi_v[:, :demo_num],
        demo_qoi_mask=jnp.ones((bs, demo_num, qoi_len), dtype=bool),
        quest_cond_k=raw.cond_k[:, demo_num:demo_num + 1],
        quest_cond_v=raw.cond_v[:, demo_num:demo_num + 1],
        quest_cond_mask=jnp.ones((bs, 1, cond_len), dtype=bool),
        quest_qoi_k=raw.qoi_k[:, demo_num:demo_num + 1],
        quest_qoi_mask=jnp.ones((bs, 1, qoi_len), dtype=bool),
    )
    label = raw.qoi_v[:, demo_num:demo_num + 1]
    return data, label


@jax.jit
def sample_offline_prompt_batch(raw_pool: RawBurgers, key: jax.Array) -> tuple[Data, jnp.ndarray]:
    """
    JIT prompt assembly from offline pool.

    Choose batch_size hidden operators, then choose num_pairs stored pairs per
    operator. First demo_num are demos and the last one is the query.
    """
    key_op, key_pair = jax.random.split(key)
    num_ops = raw_pool.cond_k.shape[0]
    pp = raw_pool.cond_k.shape[1]

    op_idx = jax.random.randint(key_op, shape=(batch_size,), minval=0, maxval=num_ops)

    # Randomly select num_pairs distinct-ish pairs by sorting random scores.
    scores = jax.random.uniform(key_pair, shape=(batch_size, pp))
    pair_idx = jnp.argsort(scores, axis=1)[:, :num_pairs]

    def gather_field(field):
        selected = field[op_idx]  # [bs, pp, n_grid, d]
        return jnp.take_along_axis(selected, pair_idx[:, :, None, None], axis=1)

    raw_batch = RawBurgers(
        cond_k=gather_field(raw_pool.cond_k),
        cond_v=gather_field(raw_pool.cond_v),
        qoi_k=gather_field(raw_pool.qoi_k),
        qoi_v=gather_field(raw_pool.qoi_v),
        c=raw_pool.c[op_idx],
        coeff_sin=jnp.zeros((batch_size, num_pairs, n_modes), dtype=jnp.float32),
        coeff_cos=jnp.zeros((batch_size, num_pairs, n_modes), dtype=jnp.float32),
        bias=jnp.zeros((batch_size, num_pairs), dtype=jnp.float32),
    )
    return build_icon_data(raw_batch, demo_num=demo_num)


# =============================================================================
# 6. ICON model
# =============================================================================

class MLP(nn.Module):
    hidden_dim: int
    out_dim: int
    depth: int

    @nn.compact
    def __call__(self, inputs):
        x = inputs
        for _ in range(self.depth):
            x = nn.Dense(features=self.hidden_dim)(x)
            x = nn.gelu(x)
        x = nn.Dense(features=self.out_dim)(x)
        return x


class SelfAttnTransformer(nn.Module):
    n_layers: int
    n_heads: int
    head_dim: int
    model_dim: int
    widening_factor: int

    @nn.compact
    def __call__(self, inputs, mask=None):
        x = inputs
        for _ in range(self.n_layers):
            attn_block = MultiHeadDotProductAttention(
                num_heads=self.n_heads,
                qkv_features=self.head_dim * self.n_heads,
                out_features=self.model_dim,
            )
            x = attn_block(inputs_q=x, inputs_k=x, inputs_v=x, mask=mask) + x
            x = nn.LayerNorm()(x)
            dense_block = MLP(
                hidden_dim=self.model_dim * self.widening_factor,
                out_dim=self.model_dim,
                depth=1,
            )
            x = dense_block(x) + x
            x = nn.LayerNorm()(x)
        return x


def build_matrices_from_data_shape(data_shape, mode, shot_num_min, return_shape_list=False):
    demo_num_local = data_shape.demo_cond_k[0]
    demo_cond_len = data_shape.demo_cond_k[1]
    demo_qoi_len = data_shape.demo_qoi_k[1]
    quest_cond_len = data_shape.quest_cond_k[1]
    quest_qoi_len = data_shape.quest_qoi_k[1]

    cond_bool_list, qoi_kv_bool_list, qoi_k_bool_list = mu.build_bool_sequence(
        demo_num_local, mode, shot_num_min
    )
    cond_len_raw = [demo_cond_len] * demo_num_local + [quest_cond_len]
    qoi_kv_len_raw = [demo_qoi_len] * demo_num_local + [quest_qoi_len]
    qoi_k_len_raw = [demo_qoi_len] * demo_num_local + [quest_qoi_len]

    cond_len_list = [a * b for a, b in zip(cond_bool_list, cond_len_raw)]
    qoi_kv_len_list = [a * b for a, b in zip(qoi_kv_bool_list, qoi_kv_len_raw)]
    qoi_k_len_list = [a * b for a, b in zip(qoi_k_bool_list, qoi_k_len_raw)]

    basic_mask = mu.build_basic_mask(cond_len_list, qoi_kv_len_list, qoi_k_len_list)
    index_pos = mu.build_index_integer(cond_len_list, qoi_kv_len_list, qoi_k_len_list)
    out_mask = mu.build_out_mask(
        cond_len_list, qoi_kv_len_list, qoi_k_len_list,
        num_range=(shot_num_min, demo_num_local + 1),
    )

    if return_shape_list:
        return basic_mask, index_pos, out_mask, cond_len_list, qoi_kv_len_list, qoi_k_len_list
    return basic_mask, index_pos, out_mask


class ICON_LM(nn.Module):
    config: dict
    basic_mask: jnp.ndarray
    index_pos: jnp.ndarray
    out_mask: jnp.ndarray

    def setup(self):
        self.pre_projection = nn.Dense(
            self.config["transformer"]["model_dim"], name="pre_projection"
        )
        self.func_pos_embedding = nn.Embed(
            self.config["demo_max_num"] * 3,
            self.config["transformer"]["model_dim"],
            name="func_pos_embedding",
        )
        self.transformer = SelfAttnTransformer(
            **self.config["transformer"], name="transformer"
        )
        self.post_projection = nn.Dense(self.config["out_dim"], name="post_projection")

    def basic_forward(self, data, mode, index_pos, basic_mask):
        demo_num_local = len(data.demo_cond_k)
        cond_bool_list, qoi_kv_bool_list, qoi_k_bool_list = mu.build_bool_sequence(
            demo_num_local, mode=mode, shot_num_min=0
        )
        sequence = mu.build_data_sequence(
            data, cond_bool_list, qoi_kv_bool_list, qoi_k_bool_list
        )
        token_mask = mu.build_data_mask(
            data, cond_bool_list, qoi_kv_bool_list, qoi_k_bool_list
        )

        sequence = self.pre_projection(sequence)
        sequence = sequence + self.func_pos_embedding(index_pos)

        token_mask = einshape("i->ji", token_mask, j=sequence.shape[0])
        attn_mask = token_mask * basic_mask
        attn_mask = einshape("ij->mij", attn_mask, m=self.config["transformer"]["n_heads"])

        sequence = self.transformer(sequence, mask=attn_mask)
        sequence = self.post_projection(sequence)
        return sequence

    def __call__(self, data):
        sequence = self.basic_forward(data, "train", self.index_pos, self.basic_mask)
        return sequence[self.out_mask]

    def predict(self, data):
        data_shape = tree.tree_map(lambda x: x.shape, data)
        basic_mask, index_pos, _ = build_matrices_from_data_shape(
            data_shape, mode="test", shot_num_min=0
        )
        sequence = self.basic_forward(data, "test", index_pos, basic_mask)
        return sequence[-data.quest_qoi_mask.shape[-1]:, :]


def test_index_pos_np(data_shape) -> np.ndarray:
    """Test-mode index_pos as a NumPy array.

    build_matrices_from_data_shape returns jnp arrays, which are tracers when
    called inside jit, so the static run layout could not be read there. This
    builds the same index from the (static) shape lists with NumPy only.
    """
    _, _, _, cl, kvl, kl = build_matrices_from_data_shape(
        data_shape, mode="test", shot_num_min=0, return_shape_list=True
    )
    idx = []
    for i, (c, kv, k) in enumerate(zip(cl, kvl, kl)):
        idx += [3 * i] * int(c) + [3 * i + 1] * int(kv) + [3 * i + 2] * int(k)
    return np.asarray(idx, dtype=np.int32)


class QIFICON_LM(nn.Module):
    """
    ICON prompt model with a truly spiking exact-QIF backbone (no ICON distillation).

    The ICON basic_mask is realised EXACTLY inside the backbone from index_pos
    (pair = index_pos // 3, role = index_pos % 3), so the O(N^2) mask is never
    materialised. The token mask is applied to keys, as in ICON.
    """

    config: dict
    basic_mask: jnp.ndarray
    index_pos: jnp.ndarray
    out_mask: jnp.ndarray
    binary_unroll: bool = False

    def setup(self):
        # v15: encoder/readout synapses in the Loihi 2 weight format (8-bit mantissa x 2^e)
        self.pre_projection = QDense(self.config["transformer"]["model_dim"], name="pre_projection")
        self.func_pos_embedding = nn.Embed(
            self.config["demo_max_num"] * 3,
            self.config["transformer"]["model_dim"],
            name="func_pos_embedding",
        )
        self.backbone = QIFThetaBackbone(
            **self.config["transformer"],
            n_pairs=self.config["demo_max_num"],
            d_max=ssa_time_steps(),
            binary_unroll=self.binary_unroll,
            remat=use_remat(),
            signed=signed_neurons(),
            analog_o=analog_o(),
            pos_p=pos_centers(),
            place_spike=place_spike(),
            fast_attn=fast_attn(),
            d_o=d_o(),
            d_place=d_place(),
            nodiv=nodiv_attn(),
            d_in=d_in(),
            post_norm=post_norm(),
            name="qif_backbone",
        )
        self.post_projection = QDense(self.config["out_dim"], name="post_projection")

    def basic_forward(self, data, mode, index_pos, basic_mask, return_stats=False, train=False,
                      pure_bn=False):
        demo_num_local = len(data.demo_cond_k)
        cond_bool_list, qoi_kv_bool_list, qoi_k_bool_list = mu.build_bool_sequence(
            demo_num_local, mode=mode, shot_num_min=0
        )
        sequence = mu.build_data_sequence(
            data, cond_bool_list, qoi_kv_bool_list, qoi_k_bool_list
        )
        token_mask = mu.build_data_mask(
            data, cond_bool_list, qoi_kv_bool_list, qoi_k_bool_list
        )

        # Token coordinate x in [0, 1) (first input channel) for the place-cell kernel.
        pos = sequence[:, 0]
        # v15: input values enter as graded-spike payloads (24-bit fixed point, 12 fractional bits)
        sequence = self.pre_projection(quant_fixed(sequence))
        sequence = quant_fixed(sequence + quant_fixed(self.func_pos_embedding(index_pos)))

        # basic_mask is not materialised: the backbone applies it exactly
        # from index_pos. token_mask masks keys, identical to ICON.
        key_valid = token_mask.astype(sequence.dtype)

        if return_stats:
            sequence, stats = self.backbone(
                sequence, index_pos=index_pos, key_valid=key_valid, pos=pos, return_stats=True,
                train=train, pure_bn=pure_bn,
            )
        else:
            sequence = self.backbone(
                sequence, index_pos=index_pos, key_valid=key_valid, pos=pos, train=train,
                pure_bn=pure_bn,
            )
            stats = None
        sequence = self.post_projection(sequence)
        if return_stats:
            return sequence, stats
        return sequence

    def __call__(self, data):
        sequence = self.basic_forward(data, "train", self.index_pos, self.basic_mask)
        return sequence[self.out_mask]

    def call_with_rate(self, data, pure_bn=False, bn_axis=None):
        """Training forward: BN uses batch statistics (pooled over the vmapped axis
        `bn_axis` if given) and updates the running statistics (mutable batch_stats)."""
        sequence, stats = self.basic_forward(
            data, "train", self.index_pos, self.basic_mask, return_stats=True,
            train=(bn_axis if bn_axis else True), pure_bn=pure_bn,
        )
        return sequence[self.out_mask], stats["mean_rate"]

    def predict(self, data):
        data_shape = tree.tree_map(lambda x: x.shape, data)
        index_pos = test_index_pos_np(data_shape)      # static even under jit
        sequence = self.basic_forward(data, "test", index_pos, None)
        return sequence[-data.quest_qoi_mask.shape[-1]:, :]

    def predict_with_stats(self, data):
        data_shape = tree.tree_map(lambda x: x.shape, data)
        index_pos = test_index_pos_np(data_shape)
        sequence, stats = self.basic_forward(
            data, "test", index_pos, None, return_stats=True
        )
        return sequence[-data.quest_qoi_mask.shape[-1]:, :], stats


class PlaceKernel(nn.Module):
    """Continuous place features, same parametrisation as the QIFICON attention (control models)."""

    n_heads: int
    pos_p: int

    @nn.compact
    def __call__(self, pos, dtype):
        H, P = self.n_heads, self.pos_p
        centers = (jnp.arange(P, dtype=dtype) + 0.5) / P
        log_sig0 = jnp.linspace(np.log(POS_SIGMA_MIN), np.log(POS_SIGMA_MAX), H)
        log_sigma = self.param("pos_log_sigma", lambda _k, _s: log_sig0.astype(jnp.float32), (H,))
        shift = self.param("pos_shift", nn.initializers.zeros, (H,))
        log_gain = self.param("pos_log_gain", nn.initializers.constant(np.log(POS_GAIN_INIT)), (H,))
        sigma = jnp.exp(log_sigma).astype(dtype)
        peak = P * sigma * np.sqrt(np.pi)
        amp = jnp.sqrt(jnp.exp(log_gain).astype(dtype) / peak)[None, :, None]
        phi_k = amp * place_features(pos, centers, sigma, jnp.zeros_like(shift, dtype=dtype))
        phi_q = amp * place_features(pos, centers, sigma, shift.astype(dtype))
        return phi_q, phi_k


QAT = os.environ.get("QIFICON_QAT", "0") == "1"                 # review: quantisation-aware ICON-linear
QAT_WBITS = int(os.environ.get("QIFICON_QAT_WBITS", "8"))
QAT_ABITS = int(os.environ.get("QIFICON_QAT_ABITS", "4"))


def _fake_quant(x, bits):
    """Symmetric uniform fake quantisation with a per-tensor max-abs scale; straight-through gradient."""
    qmax = float(2 ** (bits - 1) - 1)
    scale = jax.lax.stop_gradient(jnp.maximum(jnp.max(jnp.abs(x)), 1e-8)) / qmax
    xq = jnp.clip(jnp.round(x / scale), -qmax, qmax) * scale
    return x + jax.lax.stop_gradient(xq - x)


class QATDense(nn.Module):
    """nn.Dense with W-bit weights and A-bit inputs during training and inference (QAT baseline)."""
    features: int

    @nn.compact
    def __call__(self, x):
        k = self.param("kernel", nn.initializers.lecun_normal(), (x.shape[-1], self.features))
        bias = self.param("bias", nn.initializers.zeros, (self.features,))
        return _fake_quant(x, QAT_ABITS) @ _fake_quant(k, QAT_WBITS) + bias


SB = os.environ.get("QIFICON_SB", "0") == "1"                  # SpikingBrain spike coding of ICON-linear
SB_K = float(os.environ.get("QIFICON_SB_K", "3.0"))


class SBDense(nn.Module):
    """nn.Dense whose input is spike-coded as in SpikingBrain (Pan et al. 2025, W8ASpike/quant_linear.py,
    dynamic_spikes): V_th = mean_token(|x|) / k, integer count round(x / V_th) (signed), the layer sees
    count * V_th; straight-through gradient. The spike counts are sown for the operation count."""
    features: int

    @nn.compact
    def __call__(self, x):
        vth = jax.lax.stop_gradient(jnp.clip(jnp.mean(jnp.abs(x), -1, keepdims=True) / SB_K, 1e-5, 1e4))
        n = jnp.round(x / vth)
        na = jnp.abs(jax.lax.stop_gradient(n))
        self.sow("sparsity", "sb_spikes", jnp.sum(na) * float(self.features))          # unary: |n| spikes
        bits = sum(jnp.floor(na / 2.0 ** j) % 2.0 for j in range(16))                   # bitwise coding: popcount
        self.sow("sparsity", "sb_bits", jnp.sum(bits) * float(self.features))
        self.sow("sparsity", "sb_rescale", jnp.asarray(float(x.shape[0] * self.features), x.dtype))  # (n W) * V_th
        xs = x + jax.lax.stop_gradient(n * vth - x)
        return nn.Dense(self.features, name="dense")(xs)


def _dense(features, name):
    if SB:
        return SBDense(features, name=name)
    return QATDense(features, name=name) if QAT else nn.Dense(features, name=name)


class LinearAttnTransformer(nn.Module):
    """ICON's post-LN transformer with softmax attention replaced by the QIFICON
    run-level, place-kernel, row-normalised linear attention (elu+1 features)."""

    n_layers: int
    n_heads: int
    head_dim: int
    model_dim: int
    widening_factor: int

    @nn.compact
    def __call__(self, x, layout, pos, key_valid):
        n = x.shape[0]
        H, dh = self.n_heads, self.head_dim
        P = pos_centers()
        for i in range(self.n_layers):
            q = nn.elu(_dense(H * dh, f"q_{i}")(x)).reshape(n, H, dh) + 1.0
            k = nn.elu(_dense(H * dh, f"k_{i}")(x)).reshape(n, H, dh) + 1.0
            v = _dense(H * dh, f"v_{i}")(x).reshape(n, H, dh)
            if P > 0:
                phi_q, phi_k = PlaceKernel(H, P, name=f"place_{i}")(pos, x.dtype)
                q = jnp.concatenate([q, phi_q], -1)
                k = jnp.concatenate([k, phi_k], -1)
            o = icon_run_linear_attention(q, k, v, layout, key_valid)
            x = nn.LayerNorm(name=f"ln_attn_{i}")(_dense(self.model_dim, f"o_{i}")(o.reshape(n, H * dh)) + x)
            h = nn.gelu(_dense(self.model_dim * self.widening_factor, f"up_{i}")(x))
            x = nn.LayerNorm(name=f"ln_mlp_{i}")(_dense(self.model_dim, f"down_{i}")(h) + x)
        return x


class ICONLinear_LM(nn.Module):
    """ICON prompt model (non-spiking) with the QIFICON linear attention."""

    config: dict
    basic_mask: jnp.ndarray
    index_pos: jnp.ndarray
    out_mask: jnp.ndarray

    def setup(self):
        self.pre_projection = nn.Dense(self.config["transformer"]["model_dim"], name="pre_projection")
        self.func_pos_embedding = nn.Embed(
            self.config["demo_max_num"] * 3, self.config["transformer"]["model_dim"],
            name="func_pos_embedding",
        )
        if MODEL == "theta":                       # v17: exact spikegd theta-neuron transformer
            import qificon_ext.theta_net as theta_net
            theta_net.PLACE_KERNEL = PlaceKernel
            self.transformer = theta_net.ThetaTransformer(**self.config["transformer"], name="transformer")
        else:
            self.transformer = LinearAttnTransformer(**self.config["transformer"], name="transformer")
        self.post_projection = nn.Dense(self.config["out_dim"], name="post_projection")

    def basic_forward(self, data, mode, index_pos):
        demo_num_local = len(data.demo_cond_k)
        cb, kvb, kb = mu.build_bool_sequence(demo_num_local, mode=mode, shot_num_min=0)
        sequence = mu.build_data_sequence(data, cb, kvb, kb)
        token_mask = mu.build_data_mask(data, cb, kvb, kb)
        pos = sequence[:, 0]
        layout = static_run_layout(index_pos)
        if layout is None:
            raise ValueError("ICONLinear_LM needs a static run layout")
        sequence = self.pre_projection(sequence) + self.func_pos_embedding(jnp.asarray(index_pos))
        sequence = self.transformer(sequence, layout, pos, token_mask.astype(sequence.dtype))
        return self.post_projection(sequence)

    def __call__(self, data):
        return self.basic_forward(data, "train", self.index_pos)[self.out_mask]

    def predict(self, data):
        data_shape = tree.tree_map(lambda x: x.shape, data)
        index_pos = test_index_pos_np(data_shape)      # static even under jit
        sequence = self.basic_forward(data, "test", index_pos)
        return sequence[-data.quest_qoi_mask.shape[-1]:, :]


# =============================================================================
# 7. Training utilities
# =============================================================================

def build_train_target(batch_data: Data, batch_label: jnp.ndarray) -> jnp.ndarray:
    demo_qoi_v = jnp.asarray(batch_data.demo_qoi_v)
    quest_qoi_v = jnp.asarray(batch_label)
    if quest_qoi_v.ndim == 3:
        quest_qoi_v = quest_qoi_v[:, None, :, :]
    target = jnp.concatenate([demo_qoi_v, quest_qoi_v], axis=1)
    bs, n, t, d = target.shape
    return target.reshape(bs, n * t, d)


def make_lr_schedule():
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=max(num_steps, warmup_steps + 1),
        end_value=learning_rate * 0.05,
    )



if __name__ == "__main__":
    # =============================================================================
    # 8. Build offline pools, model, optimizer
    # =============================================================================

    if cont_groups() and MODEL != "v12_rate":
        raise RuntimeError(f"QIFICON_CONT_GROUPS={sorted(cont_groups())} is a diagnostic switch; unset it to train.")
    print(f"QIFICON_MODEL={MODEL}  IS_SNN={IS_SNN}  HAS_STATS={HAS_STATS}  DITHER={DITHER}  "
          f"PROBLEM={PROBLEM}  FIXED_OP={FIXED_OP}  PTBN={use_ptbn()}  NODIV={nodiv_attn()}  POST_NORM={post_norm()}  D_IN={d_in()}  B_INIT_HID={B_INIT_HID}")
    key = jax.random.PRNGKey(seed)
    key_init, key_train_pool, key_val_pool, key_loop = jax.random.split(key, 4)
    if MODEL_SEED != 0:   # seed 0 keeps the original keys exactly; data keys never change
        key_init, key_loop = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(1000), MODEL_SEED))
    print(f"MODEL_SEED={MODEL_SEED} (data seed fixed at {seed})")

    def make_pool(key_, n_ops, n_pairs):
        """Offline pool for the selected PDE family (Burgers keeps its original generator)."""
        if PROBLEM == "burgers":
            if not FIXED_OP:
                return generate_burgers_pool_in_chunks(key_, num_operators=n_ops, pairs_per_operator=n_pairs)
            import qificon.problems as _pb
            parts = []
            for ci in range(0, n_ops, generation_chunk_ops):
                n = min(generation_chunk_ops, n_ops - ci)
                parts.append(jax.device_get(generate_burgers_raw_data(
                    jax.random.fold_in(key_, ci), num_operators=n, pairs_per_operator=n_pairs, n_grid=n_grid,
                    n_modes=n_modes, c_range=(0.02, 0.02), T_final=T_final, fourier_decay=fourier_decay,
                    bias_scale=bias_scale, initial_amp=initial_amp, n_solver_steps=n_solver_steps)))
            return concat_raw_burgers(parts)
        import qificon.problems as _pb
        return _pb.generate_pool(PROBLEM, key_, n_ops, n_pairs, fixed=FIXED_OP, chunk=generation_chunk_ops)

    print(f"Generating offline training pool (problem={PROBLEM}, fixed_operator={FIXED_OP})...")
    import qificon.problems as _pbm

    def _fixed_prompts(Xq, Yq, Xd, Yd, xg, rng):
        """One prompt per query function: 5 demos drawn from (Xd, Yd), question = (Xq[i], Yq[i])."""
        n = Xq.shape[0]
        idx = np.stack([rng.choice(Xd.shape[0], demo_num, replace=False) for _ in range(n)])
        cv = np.concatenate([Xd[idx], Xq[:, None]], 1)[..., None].astype(np.float32)
        qv = np.concatenate([Yd[idx], Yq[:, None]], 1)[..., None].astype(np.float32)
        xk = np.broadcast_to(xg[None, None, :, None], cv.shape).astype(np.float32)
        z = np.zeros((n, demo_num + 1, n_modes), np.float32)
        return _pbm.Raw(cond_k=jnp.asarray(xk), cond_v=jnp.asarray(cv), qoi_k=jnp.asarray(xk), qoi_v=jnp.asarray(qv),
                        c=jnp.zeros((n,), jnp.float32), coeff_sin=z, coeff_cos=z, bias=np.zeros((n, demo_num + 1), np.float32))

    if FIXED_OP and DATA_NPZ:
        # Fixed-operator track: exactly the exported arrays every baseline trains on.
        _npz = np.load(DATA_NPZ)
        _xg = _npz["x"].astype(np.float32)
        _Xtr, _Ytr = _npz["Xtr"].astype(np.float32), _npz["Ytr"].astype(np.float32)
        _n = _Xtr.shape[0] // pairs_per_operator
        _sh = lambda a: jnp.asarray(a[: _n * pairs_per_operator].reshape(_n, pairs_per_operator, -1, 1))
        _xk = jnp.broadcast_to(jnp.asarray(_xg)[None, None, :, None], (_n, pairs_per_operator, _xg.shape[0], 1))
        _z = jnp.zeros((_n, pairs_per_operator, n_modes), jnp.float32)
        raw_train_pool = _pbm.Raw(cond_k=_xk, cond_v=_sh(_Xtr), qoi_k=_xk, qoi_v=_sh(_Ytr), c=jnp.zeros((_n,)),
                                  coeff_sin=_z, coeff_cos=_z, bias=jnp.zeros((_n, pairs_per_operator)))
        _rng_p = np.random.default_rng(0)
        fixed_val_raw = _fixed_prompts(_npz["Xva"], _npz["Yva"], _Xtr, _Ytr, _xg, _rng_p)
        fixed_test_raw = _fixed_prompts(_npz["Xte"], _npz["Yte"], _Xtr, _Ytr, _xg, _rng_p)
        num_train_operators = _n
        print(f"fixed-operator data from {DATA_NPZ}: train {_Xtr.shape}, val {_npz['Xva'].shape}, test {_npz['Xte'].shape}")
    else:
        raw_train_pool = make_pool(key_train_pool, num_train_operators, pairs_per_operator)
    raw_train_pool = tree.tree_map(jax.device_put, raw_train_pool)
    print(
        f"Offline train pool: {num_train_operators} operators x "
        f"{pairs_per_operator} pairs/operator = "
        f"{num_train_operators * pairs_per_operator} function pairs."
    )

    print("Generating fixed validation pool...")
    raw_val_pool = fixed_val_raw if (FIXED_OP and DATA_NPZ) else make_pool(key_val_pool, num_val_operators, num_pairs)
    val_data, val_label = build_icon_data(raw_val_pool, demo_num=demo_num)
    val_data = tree.tree_map(jax.device_put, val_data)
    val_label = jax.device_put(val_label)

    sample_data = tree.tree_map(lambda x: x[0], val_data)
    sample_shape = tree.tree_map(lambda x: x.shape, sample_data)
    basic_mask, index_pos, out_mask = build_matrices_from_data_shape(
        sample_shape, mode="train", shot_num_min=0
    )

    # Frozen ICON (same class as job 6496423) — used only for comparison, never trained here.
    icon_model = ICON_LM(
        model_config,
        basic_mask=basic_mask,
        index_pos=index_pos,
        out_mask=out_mask,
    )

    qificon_model = QIFICON_LM(
        model_config,
        basic_mask=basic_mask,
        index_pos=index_pos,
        out_mask=out_mask,
    )
    # Same parameters, but every synaptic layer is driven by D binary spike planes.
    qificon_model_binary = QIFICON_LM(
        model_config,
        basic_mask=basic_mask,
        index_pos=index_pos,
        out_mask=out_mask,
        binary_unroll=True,
    )
    if MODEL in ("icon_linear", "theta"):
        qificon_model = ICONLinear_LM(model_config, basic_mask=basic_mask, index_pos=index_pos, out_mask=out_mask)
    elif MODEL == "icon_ema":
        qificon_model = ICON_LM(model_config, basic_mask=basic_mask, index_pos=index_pos, out_mask=out_mask)
    params = dict(qificon_model.init({"params": key_init}, sample_data))

    # Count ICON params from a CPU/GPU init of the original class (same config).
    icon_params_template = icon_model.init({"params": jax.random.fold_in(key_init, 1)}, sample_data)
    n_icon = count_params(icon_params_template)
    n_qifi = count_params(params["params"])
    param_report = {
        "icon_n_params": n_icon,
        "qificon_n_params": n_qifi,
        "rel_diff": (n_qifi - n_icon) / max(n_icon, 1),
        "match_within_5pct": abs(n_qifi - n_icon) / max(n_icon, 1) <= 0.05,
        "model_config": model_config,
        "qif_notes": {
            "version": "QIFICON v11: v10 + input-quantiser operating point, D_o, D_place, sparse EMA",
            "b_init_in": B_INIT_IN,
            "ln_init_in": LN_INIT_IN,
            "d_o": d_o(),
            "d_place": d_place(),
            "ema_every": EMA_EVERY,
            "fast_attn": fast_attn(),
            "place_spike": place_spike(),
            "half_phase": half_phase(),
            "signed_on_off": signed_neurons(),
            "pos_place_centers": pos_centers(),
            "analog_o": analog_o(),
            "ema_decay": EMA_DECAY,
            "neuron": (
                "excitable QIF tau dV/dt = V(V-1) + 1/4 - b + u, reset -inf, spike +inf; "
                "exact count n = floor(D*sqrt(relu(u-b))) over T_w = D*pi*tau; b = softplus(b_raw) learnable"
            ),
            "surrogate": "backward through D*(sqrt(softplus(beta(u-b))/beta + eps) - sqrt(eps)) (pseudo-drive)",
            "synapses": "Q,K,V,O,MLP-up,MLP-down consume spike counts only; binary_unroll feeds D 0/1 planes",
            "residual": "membrane shortcut (pre-norm), final LayerNorm before readout",
            "mixer": "row-normalised linear attention on spike counts, exact ICON block mask, O(N d^2)",
            "analog_boundary": "pre_projection (Burgers values) and post_projection (membrane readout) only",
            "spike_window_D": ssa_time_steps(),
            "rate_lambda": RATE_LAMBDA,
            "rate_target": RATE_TARGET,
            "no_icon_distill": True,
            "v1_snapshot": "qificon_v1/ job 6587728 T-averaged SSA",
        },
    }
    print("===== PARAM COUNT =====")
    print(json.dumps(param_report, indent=2, default=str))
    if not param_report["match_within_5pct"]:
        print("WARNING: QIFICON param count differs from ICON by more than 5%.")
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(ckpt_dir, "param_count.json"), "w") as f:
        json.dump(param_report, f, indent=2, default=str)

    # -------------------------------------------------------------------------
    # Exactness check 1: block-linear attention == dense masked attention
    # on the real ICON masks (train and test mode), with sparse spike counts.
    # -------------------------------------------------------------------------
    def _check_block_attention(mode: str) -> float:
        bm, ip, _ = build_matrices_from_data_shape(sample_shape, mode=mode, shot_num_min=0)
        n_tok = int(np.asarray(ip).shape[0])
        H = model_config["transformer"]["n_heads"]
        dh = model_config["transformer"]["head_dim"]
        D = ssa_time_steps()
        ks = jax.random.split(jax.random.PRNGKey(7), 6)

        def sparse_counts(k1, k2):
            on = jax.random.bernoulli(k1, 0.2, (n_tok, H, dh))
            return on * jax.random.randint(k2, (n_tok, H, dh), 1, D + 1).astype(jnp.float32)

        qr = sparse_counts(ks[0], ks[1])
        kr = sparse_counts(ks[2], ks[3])
        vr = sparse_counts(ks[4], ks[5])
        ip = jnp.asarray(ip)
        with jax.default_matmul_precision("float32"):
            fast = icon_block_linear_attention(
                qr, kr, vr, ip // 3, ip % 3, model_config["demo_max_num"]
            )
            ref = dense_masked_linear_attention(qr, kr, vr, jnp.asarray(bm))
            lay = static_run_layout(ip)
            run = icon_run_linear_attention(qr, kr, vr, lay) if lay is not None else fast
        err = float(jnp.max(jnp.abs(fast - ref)) / (jnp.max(jnp.abs(ref)) + 1e-12))
        err_run = float(jnp.max(jnp.abs(run - ref)) / (jnp.max(jnp.abs(ref)) + 1e-12))
        print(f"  block-linear vs dense masked attention ({mode}, N={n_tok}): rel max err = {err:.3e}")
        print(f"  run-level vs dense masked attention ({mode}, N={n_tok}, layout={'yes' if lay else 'fallback'}): "
              f"rel max err = {err_run:.3e}")
        return max(err, err_run)

    def _check_nodiv_attention(mode: str) -> float:
        bm, ip, _ = build_matrices_from_data_shape(sample_shape, mode=mode, shot_num_min=0)
        lay = static_run_layout(ip)
        n_tok = int(np.asarray(ip).shape[0])
        H = model_config["transformer"]["n_heads"]
        ks = jax.random.split(jax.random.PRNGKey(8), 3)
        qr = jax.random.randint(ks[0], (n_tok, H, 40), 0, 5).astype(jnp.float32)
        kr = jax.random.randint(ks[1], (n_tok, H, 40), 0, 5).astype(jnp.float32)
        vr = jax.random.randint(ks[2], (n_tok, H, 16), -4, 5).astype(jnp.float32)
        with jax.default_matmul_precision("float32"):
            run = icon_run_linear_attention_nodiv(qr, kr, vr, lay)
            ref = dense_masked_linear_attention_nodiv(qr, kr, vr, jnp.asarray(bm))
        nv_ok = bool(np.allclose(run_visible_counts(lay), np.repeat(np.asarray(bm).sum(-1)[::lay[0]], 1)))
        err = float(jnp.max(jnp.abs(run - ref)) / (jnp.max(jnp.abs(ref)) + 1e-12))
        print(f"  division-free run-level vs dense ({mode}, N={n_tok}): rel max err = {err:.3e}, "
              f"N_vis matches mask row sums: {nv_ok}")
        return err if nv_ok else 1.0

    print("===== EXACTNESS CHECKS =====")
    for _mode in ("train", "test"):
        if _check_block_attention(_mode) > 1e-4:
            raise RuntimeError(f"Block-linear attention does not match the ICON mask ({_mode}).")
        if _check_nodiv_attention(_mode) > 1e-4:
            raise RuntimeError(f"Division-free attention does not match its dense reference ({_mode}).")

    # -------------------------------------------------------------------------
    # Exactness check 2: binary spike-plane inference == integer-count inference.
    # Run in float64: in float32, summation order alone can move a membrane value
    # across a spike boundary by 1 ULP, and attention spreads that one flipped
    # spike to every later token. In float64 the two paths agree bit-for-bit
    # in spike counts, which is the statement that the network is spike-driven.
    # -------------------------------------------------------------------------
    def _x64_context():
        ctx = getattr(jax, "enable_x64", None)
        if ctx is not None:
            return ctx(True)
        from jax.experimental import enable_x64 as ctx_old  # older JAX
        return ctx_old()

    def _to64(t):
        return tree.tree_map(
            lambda a: jnp.asarray(a, jnp.float64)
            if jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating) else a,
            t,
        )

    def _check_binary_unroll(p, tag: str) -> float:
        with _x64_context():
            p64 = _to64(p)
            d64 = _to64(sample_data)
            y_cnt, s_cnt = qificon_model.apply(p64, d64, method=QIFICON_LM.predict_with_stats)
            y_bin, s_bin = qificon_model_binary.apply(p64, d64, method=QIFICON_LM.predict_with_stats)
            rel = float(jnp.linalg.norm(y_bin - y_cnt) / (jnp.linalg.norm(y_cnt) + 1e-30))
            dspk = float(jnp.sum(jnp.abs(
                s_bin["n_net_spikes_per_layer"] - s_cnt["n_net_spikes_per_layer"]
            )))
        print(
            f"  binary-spike vs count inference ({tag}, float64): "
            f"rel L2 gap = {rel:.3e}, spike-count mismatch = {dspk:.0f}"
        )
        if rel > 1e-9 or dspk > 0:
            print("WARNING: binary-plane inference is not bit-exact with count inference.")
        return rel

    if IS_SNN:
        _check_binary_unroll(params, "init")

    def _loihi_gate(p):
        """v15: checks that the model only uses Loihi 2 primitives in the forms we claim."""
        from qificon_ext.backbone import quant_weight_pow2 as _qw
        from flax.traverse_util import flatten_dict as _fl
        rep = {}
        with _x64_context():
            rng = np.random.default_rng(0)
            u = jnp.asarray(rng.normal(0, 1.5, 200000))
            b = jnp.asarray(np.abs(rng.normal(0.2, 0.2, 200000)))
            for D in (4, 8, 16):
                rep[f"ladder_mismatch_D{D}"] = int(jnp.sum(qif_count_ladder(u, b, D) != qif_exact_count(u, b, D)))
        bad = 0
        for k, w in _fl(p["params"]).items():
            if k[-1] == "kernel" and weight_bits() > 0:
                wq = np.asarray(_qw(jnp.asarray(w)))
                e = np.ceil(np.log2(np.max(np.abs(w)) / (2 ** (weight_bits() - 1) - 1) + 1e-30))
                m = wq / 2.0 ** e
                bad += int(np.sum(np.abs(m - np.round(m)) > 1e-6) + np.sum(np.abs(m) > 2 ** (weight_bits() - 1) - 1))
        rep["weights_off_grid"] = bad
        rep["graded"] = graded_spikes()
        rep["w_bits"] = weight_bits()
        rep["fixed_point"] = fixed_point()
        rep["final_ptbn"] = final_norm_ptbn()
        print("LOIHI_GATE", json.dumps(rep), flush=True)
        if any(v for k, v in rep.items() if k.startswith("ladder_mismatch")) or bad:
            raise SystemExit("LOIHI_GATE failed")

    if IS_SNN and (weight_bits() > 0 or graded_spikes()):
        _loihi_gate(params)

    from flax.traverse_util import flatten_dict as _flat, unflatten_dict as _unflat
    from qificon_ext.backbone import BN_MOMENTUM as _BN_MOM

    def _is_stat(k):
        return k[-1] in ("mean", "meansq")

    def zero_stats(v):
        """Running BN statistics set to 0 (so one update reveals the batch statistics)."""
        if "batch_stats" not in v:
            return v
        fl = _flat(v["batch_stats"])
        return {**v, "batch_stats": _unflat({k: (jnp.zeros_like(a) if _is_stat(k) else a) for k, a in fl.items()})}

    def stats_from_update(new_bs):
        """With the running statistics at 0, new = (1 - momentum) * batch statistic."""
        return {k: a / (1.0 - _BN_MOM) for k, a in _flat(new_bs).items() if _is_stat(k)}

    def set_stats(v, stat_flat):
        fl = _flat(v["batch_stats"])
        fl.update(stat_flat)
        return {**v, "batch_stats": _unflat(fl)}

    def with_ptbn_mix_init(v, mix):
        if not (HAS_STATS and use_ptbn()):
            return v
        bs = dict(v["batch_stats"]); bb = dict(bs["qif_backbone"])
        bb["ptbn_mix"] = jnp.asarray(mix, jnp.float32); bs["qif_backbone"] = bb
        return {**v, "batch_stats": bs}

    def _check_recal_consistency(p, tag: str) -> float:
        """Eval forward with running stats := this prompt's batch stats == train forward on it."""
        worst = 0.0
        with _x64_context():   # float64: avoids 1-ulp spike flips at thresholds (see binary check)
            d64 = _to64(sample_data)
            for mix in (0.5, 0.0):
                pv = _to64(with_ptbn_mix_init(p, mix))
                (y_train, _), upd = qificon_model.apply(
                    zero_stats(pv), d64, False, method="call_with_rate", mutable=["batch_stats"]
                )
                y_eval = qificon_model.apply(set_stats(pv, stats_from_update(upd["batch_stats"])), d64)
                rel = float(jnp.linalg.norm(y_train - y_eval) / (jnp.linalg.norm(y_eval) + 1e-30))
                worst = max(worst, rel)
                print(f"  recalibrated eval vs train-mode forward ({tag}, float64, theta_p={mix}): rel L2 = {rel:.3e}")
        return worst

    if HAS_STATS and use_ptbn():
        if _check_recal_consistency(params, "init") > 1e-4:
            raise RuntimeError("BN recalibration does not reproduce the train-mode forward.")
    print("EXACTNESS_OK")

    # Architecture / gradient connectivity probe (catches the v1 dead mixer).
    from flax.traverse_util import flatten_dict

    def _leaf_norm(tree, substr):
        tot = 0.0
        n = 0
        flat = flatten_dict(tree["params"] if "params" in tree else tree)
        for k, v in flat.items():
            name = "/".join(str(p) for p in k)
            if substr in name:
                tot += float(jnp.linalg.norm(v.reshape(-1)))
                n += 1
        return tot, n

    def _conn_loss(p):
        y = qificon_model.apply(p, sample_data)
        return jnp.mean(y ** 2)

    if not HAS_STATS:
        print("CONNECTIVITY_OK (skipped: control model without the QIFICON backbone)")

    if HAS_STATS:
        y0 = qificon_model.apply(params, sample_data)
        g0 = jax.grad(_conn_loss)(params)
        pred0, stats0 = qificon_model.apply(
            params, sample_data, method=QIFICON_LM.predict_with_stats
        )
        mixer_q, nq = _leaf_norm(g0, "qif_q")
        mixer_k, nk = _leaf_norm(g0, "qif_k")
        mixer_v, nv = _leaf_norm(g0, "qif_v")
        mixer_o, no = _leaf_norm(g0, "qif_o")
        mlp_up, nu = _leaf_norm(g0, "qif_up")
        thr, nt = _leaf_norm(g0, "b_raw")
        conn = {
            "train_out_shape": list(np.asarray(y0).shape),
            "predict_out_shape": list(np.asarray(pred0).shape),
            "y0_finite": bool(np.isfinite(np.asarray(y0)).all()),
            "grad_qif_q": mixer_q,
            "grad_qif_k": mixer_k,
            "grad_qif_v": mixer_v,
            "grad_qif_o": mixer_o,
            "grad_mlp_up": mlp_up,
            "grad_thresholds": thr,
            "n_events": float(np.asarray(stats0["n_events_total"])),
            "n_net_spikes": float(np.asarray(stats0["n_net_spikes_total"])),
            "mean_rate": float(np.asarray(stats0["mean_rate"])),
            "mean_rate_per_layer": [float(r) for r in np.asarray(stats0["mean_rate_per_layer"])],
            "x_end_finite_frac": float(np.asarray(stats0["x_end_finite_frac"])),
        }
        print("===== CONNECTIVITY =====")
        print(json.dumps(conn, indent=2))
        dead = [
            name
            for name, val, cnt in (
                ("qif_q", mixer_q, nq),
                ("qif_k", mixer_k, nk),
                ("qif_v", mixer_v, nv),
                ("qif_o", mixer_o, no),
                ("qif_up", mlp_up, nu),
                ("b_raw", thr, nt),
            )
            if cnt == 0 or (not np.isfinite(val)) or val == 0.0
        ]
        if dead:
            raise RuntimeError(f"QIFICON subgraph has dead gradients: {dead}")
        if not conn["y0_finite"]:
            raise RuntimeError("QIFICON forward produced non-finite outputs.")
        print("CONNECTIVITY_OK")


    def forward_one(p, data_one):
        return qificon_model.apply(p, data_one)


    def forward_rate_one(p, data_one, key_one, dither, pure_bn=False):
        """Training forward (inside vmap over axis 'batch'). Returns (pred, rate), new batch_stats."""
        if not HAS_STATS:
            return (qificon_model.apply(p, data_one), jnp.asarray(0.0)), {}
        rngs = {"dither": key_one} if dither else {}
        (pred, rate), upd = qificon_model.apply(
            p, data_one, pure_bn, "batch", method="call_with_rate", mutable=["batch_stats"], rngs=rngs
        )
        return (pred, rate), upd["batch_stats"]


    @jax.jit
    def _batch_stats_flat(v, bd):
        """Pooled batch statistics of every BN layer for one training batch (no random phase)."""
        v0 = zero_stats(v)
        _, nb = jax.vmap(lambda d: forward_rate_one(v0, d, None, False), axis_name="batch")(bd)
        return stats_from_update(tree.tree_map(lambda a: jnp.mean(a, axis=0), nb))


    def bn_recalibrate(v, n_batches, seed=4242):
        """Precise BN: running statistics := average of batch statistics over n training batches."""
        if not (HAS_STATS and use_ptbn()) or n_batches <= 0:
            return v
        acc = None
        kr = jax.random.PRNGKey(seed)
        for _ in range(n_batches):
            kr, kb = jax.random.split(kr)
            bd_r, _ = sample_offline_prompt_batch(raw_train_pool, kb)
            st = _batch_stats_flat(v, bd_r)
            acc = st if acc is None else {k: acc[k] + st[k] for k in acc}
        return set_stats(v, {k: a / n_batches for k, a in acc.items()})


    def predict_one(p, data_one):
        return qificon_model.apply(p, data_one, method="predict")


    forward_batch = jax.vmap(forward_one, in_axes=(None, 0))
    predict_batch = jax.vmap(predict_one, in_axes=(None, 0))


    def with_ptbn_mix(v, mix):
        """Set the PTBN blend factor theta_p (stored in batch_stats) in the variables."""
        if not (HAS_STATS and use_ptbn()):
            return v
        bs = dict(v["batch_stats"])
        bb = dict(bs["qif_backbone"])
        bb["ptbn_mix"] = jnp.asarray(mix, jnp.float32)
        bs["qif_backbone"] = bb
        return {**v, "batch_stats": bs}


    def ptbn_mix_at(step):
        frac = max(PTBN_FRAC * num_steps, 1.0)
        return float(max(0.0, 1.0 - step / frac))

    lr_schedule = make_lr_schedule()
    tx = optax.chain(
        optax.clip_by_global_norm(clip_norm),
        optax.adamw(learning_rate=lr_schedule, weight_decay=weight_decay),
    )
    opt_state = tx.init(params["params"])
    ema_params = params["params"]                   # EMA of trainable weights; BN stats use the latest


    @jax.jit
    def ema_update(ema, new):
        dk = EMA_DECAY ** EMA_EVERY
        return tree.tree_map(lambda e, p: dk * e + (1.0 - dk) * p, ema, new)


    def _train_step(variables, opt_state, batch_data, batch_label, key, dither, pure_bn=False):
        target = build_train_target(batch_data, batch_label)
        p_train = variables["params"]
        others = {k: v for k, v in variables.items() if k != "params"}
        keys = jax.random.split(key, target.shape[0])

        def loss_fn(p):
            v = {"params": p, **others}
            (pred, rate), new_bs = jax.vmap(
                lambda d, k: forward_rate_one(v, d, k, dither, pure_bn), in_axes=(0, 0),
                axis_name="batch",
            )(batch_data, keys)
            mse = jnp.mean((pred - target) ** 2)
            mean_rate = jnp.mean(rate)
            reg = RATE_LAMBDA * jax.nn.relu(mean_rate - RATE_TARGET)
            return mse + reg, (mse, mean_rate, new_bs)

        (_, (loss, rate, new_bs)), grads = jax.value_and_grad(loss_fn, has_aux=True)(p_train)
        gnorm = optax.global_norm(grads)
        updates, opt_state_new = tx.update(grads, opt_state, p_train)
        p_new = optax.apply_updates(p_train, updates)
        v_new = {"params": p_new, **others}
        if "batch_stats" in others:
            # per-prompt E[x], E[x^2] updates averaged over the batch = statistics pooled over all tokens
            v_new["batch_stats"] = tree.tree_map(lambda a: jnp.mean(a, axis=0), new_bs)
        return v_new, opt_state_new, loss, gnorm, rate


    train_step = jax.jit(_train_step, static_argnames=("dither", "pure_bn"))


    @jax.jit
    def eval_sums(params, data, label):
        pred = predict_batch(params, data)
        target = label[:, 0]
        diff = pred - target
        sse = jnp.sum(diff ** 2)
        target_sum = jnp.sum(target)
        target_sq_sum = jnp.sum(target ** 2)
        count = target.size
        return sse, target_sum, target_sq_sum, count


    def eval_metrics_batched(params, data, label, batch_size_eval=1):
        n = label.shape[0]
        total_sse = 0.0
        total_sum = 0.0
        total_sq_sum = 0.0
        total_count = 0

        for i in range(0, n, batch_size_eval):
            j = min(i + batch_size_eval, n)
            data_b = tree.tree_map(lambda x: x[i:j], data)
            label_b = label[i:j]
            sse, tsum, tsq, cnt = eval_sums(params, data_b, label_b)
            sse, tsum, tsq = jax.device_get((sse, tsum, tsq))
            total_sse += float(sse)
            total_sum += float(tsum)
            total_sq_sum += float(tsq)
            total_count += int(cnt)

        mse = total_sse / max(total_count, 1)
        rmse = float(np.sqrt(mse))
        mean = total_sum / max(total_count, 1)
        var = total_sq_sum / max(total_count, 1) - mean ** 2
        nmse = mse / (var + 1e-12)
        rel_l2 = float(np.sqrt(total_sse / (total_sq_sum + 1e-12)))
        return mse, rmse, nmse, rel_l2


    def save_params(params, step):
        path = os.path.join(ckpt_dir, f"params_step_{step:06d}.msgpack")
        with open(path, "wb") as f:
            f.write(serialization.to_bytes(params))
        return path


    # =============================================================================
    # 9. Training loop
    # =============================================================================

    Loss = []
    RawValRelL2 = []
    ValMSE = []
    ValRelL2 = []

    print("Configuration:")
    print(f"  fast_attn={fast_attn()} place_spike={place_spike()} d_o={d_o()} d_place={d_place()} "
          f"b_init_in={B_INIT_IN} ln_init_in={LN_INIT_IN} ema_every={EMA_EVERY}")
    print(f"  model=QIFICON v10 (exact-QIF backbone, D={ssa_time_steps()}, half_phase={half_phase()}, "
          f"signed={signed_neurons()}, pos_P={pos_centers()}, analog_o={analog_o()}, ema={EMA_DECAY})")
    print(f"  ICON params={n_icon}  QIFICON params={n_qifi}  rel_diff={param_report['rel_diff']:.4f}")
    print(f"  PDE: u_t + u u_x = c u_xx, periodic")
    print(f"  c_range={c_range}, T_final={T_final}")
    print(f"  n_grid={n_grid}, n_modes={n_modes}, n_solver_steps={n_solver_steps}")
    print(f"  offline operators={num_train_operators}, pairs/operator={pairs_per_operator}")
    print(f"  batch_size={batch_size}, num_steps={num_steps}")
    print(f"  rate regulariser: lambda={RATE_LAMBDA}, target={RATE_TARGET}")
    print("Start training...\n")

    step_times_ms = []
    t_loop0 = time.perf_counter()

    for step in range(num_steps + 1):
        key_loop, key_batch = jax.random.split(key_loop)

        batch_data, batch_label = sample_offline_prompt_batch(raw_train_pool, key_batch)
        params = with_ptbn_mix(params, ptbn_mix_at(step))
        use_dither = bool(DITHER and step < DITHER_STOP * num_steps)
        key_loop, key_phase = jax.random.split(key_loop)
        t_step0 = time.perf_counter()
        params, opt_state, train_loss, train_gnorm, train_rate = train_step(
            params, opt_state, batch_data, batch_label, key_phase, dither=use_dither,
            pure_bn=bool(HAS_STATS and use_ptbn() and ptbn_mix_at(step) == 0.0),
        )
        jax.block_until_ready(train_loss)
        t_step1 = time.perf_counter()
        if step > 0:
            step_times_ms.append((t_step1 - t_step0) * 1000.0)
        # EMA is outside the timed train_step (it is not part of the gradient step).
        if EMA_DECAY > 0.0 and step % EMA_EVERY == 0:
            ema_params = ema_update(ema_params, params["params"])

        if step % print_every == 0 or step == num_steps:
            val_mse, val_rmse, val_nmse, val_rel_l2 = eval_metrics_batched(
                params, val_data, val_label, val_eval_batch_size
            )
            lr_now = float(lr_schedule(step))
            recent = step_times_ms[-print_every:] if step_times_ms else [0.0]
            if HAS_STATS:
                _, rate_stats = qificon_model.apply(
                    params, sample_data, method=QIFICON_LM.predict_with_stats
                )
                mean_rate = float(np.asarray(rate_stats["mean_rate"]))
                sops_now = float(np.asarray(rate_stats["synaptic_sops_total"]))
            else:
                mean_rate, sops_now = 0.0, 0.0
            print(
                f"step={step:06d}  "
                f"lr={lr_now:.3e}  "
                f"train_mse={float(train_loss):.6e}  "
                f"val_mse={val_mse:.6e}  "
                f"val_rmse={val_rmse:.6e}  "
                f"val_nmse={val_nmse:.6e}  "
                f"val_rel_l2={val_rel_l2:.6e}  "
                f"grad_norm={float(train_gnorm):.3e}  "
                f"train_rate={float(train_rate):.4f}  "
                f"mean_rate={mean_rate:.4f}  "
                f"sops={sops_now:.3e}  "
                f"ptbn_mix={ptbn_mix_at(step):.3f}  dither={int(use_dither)}  "
                f"step_ms={float(np.mean(recent)):.1f}"
            )
            RawValRelL2.append(float(val_rel_l2))
            if EMA_DECAY > 0.0 and step > 0:
                ema_vars = bn_recalibrate({**params, "params": ema_params}, RECAL_EVAL)
                e_mse, _, _, e_rel = eval_metrics_batched(
                    ema_vars, val_data, val_label, val_eval_batch_size
                )
                print(f"           ema_val_mse={e_mse:.6e}  ema_val_rel_l2={e_rel:.6e}  (BN recal {RECAL_EVAL})")
                val_mse, val_rel_l2 = e_mse, e_rel
            Loss.append(float(train_loss))
            ValMSE.append(float(val_mse))
            ValRelL2.append(float(val_rel_l2))
            if not np.isfinite(float(train_loss)) or not np.isfinite(val_mse):
                raise RuntimeError(f"Non-finite loss at step {step}; aborting.")

        if save_every is not None and save_every > 0 and step > 0 and step % save_every == 0:
            path = save_params(params, step)
            print(f"Saved checkpoint to {path}")

    raw_path = os.path.join(ckpt_dir, f"raw_params_step_{num_steps:06d}.msgpack")
    with open(raw_path, "wb") as f:
        f.write(serialization.to_bytes(params))
    if EMA_DECAY > 0.0:
        r_mse0, _, _, r_rel0 = eval_metrics_batched(params, val_data, val_label, val_eval_batch_size)
        raw_vars = bn_recalibrate(params, RECAL_FINAL)
        ema_vars = bn_recalibrate({**params, "params": ema_params}, RECAL_FINAL)
        r_mse, _, _, r_rel = eval_metrics_batched(raw_vars, val_data, val_label, val_eval_batch_size)
        e_mse, _, _, e_rel = eval_metrics_batched(ema_vars, val_data, val_label, val_eval_batch_size)
        print(f"FINAL raw (running BN stats)  val_mse={r_mse0:.6e}  val_rel_l2={r_rel0:.6e}")
        print(f"FINAL raw  val_mse={r_mse:.6e}  val_rel_l2={r_rel:.6e}  (BN recal {RECAL_FINAL})")
        print(f"FINAL ema  val_mse={e_mse:.6e}  val_rel_l2={e_rel:.6e}  (BN recal {RECAL_FINAL})")
        if HAS_STATS:
            _, _st = qificon_model.apply(raw_vars, sample_data, method=QIFICON_LM.predict_with_stats)
            rate_end = float(np.asarray(_st["mean_rate"]))
            best_raw = float(np.min(RawValRelL2)) if RawValRelL2 else float("inf")
            print(f"DEGRADE_CHECK final raw {r_rel:.4e} vs best raw {best_raw:.4e} (ratio {r_rel / best_raw:.2f}), "
                  f"final rate {rate_end:.3f}")
            if DEGRADE_GATE and (r_rel > 1.3 * best_raw or rate_end > 0.28):
                print("DEGRADE_GATE_FAILED")
                sys.exit(3)
            if DEGRADE_GATE:
                print("DEGRADE_GATE_OK")
        print("Using EMA parameters (BN recalibrated) for all post-training evaluation (pre-registered choice).")
        params = ema_vars
    final_path = save_params(params, num_steps)
    print(f"Final checkpoint saved to {final_path} (raw weights: {raw_path})")
    train_wall_s = time.perf_counter() - t_loop0
    qifi_step_ms = float(np.mean(step_times_ms[10:])) if len(step_times_ms) > 10 else float(np.mean(step_times_ms) if step_times_ms else 0.0)
    qifi_step_std_ms = float(np.std(step_times_ms[10:])) if len(step_times_ms) > 10 else 0.0
    print(f"QIFICON train wall={train_wall_s:.1f}s  mean_step_ms={qifi_step_ms:.2f} ± {qifi_step_std_ms:.2f}")

    if IS_SNN:
        print("Binary-spike inference check on trained parameters:")
        _check_binary_unroll(params, "trained")
        if use_ptbn():
            mix_end = float(np.asarray(params["batch_stats"]["qif_backbone"]["ptbn_mix"]))
            print(f"PURITY: ptbn_mix at inference = {mix_end:.3f} (0 = pure BN, folds into the QIF neurons)")
            _check_recal_consistency(params, "trained")



    if BENCH_MODE:
        # Comparison-study report: val metrics, jitted inference, spike statistics/energy, then stop
        # (the section below is Burgers-specific and loads the Burgers ICON checkpoint).
        # held-out test prompts (never used during development or model selection)
        if FIXED_OP and DATA_NPZ:
            raw_test_pool = fixed_test_raw
        else:
            raw_test_pool = make_pool(jax.random.PRNGKey(TEST_KEY), N_TEST_OPS, num_pairs)
        test_data, test_label = build_icon_data(raw_test_pool, demo_num=demo_num)

        _pj_batch = jax.jit(predict_batch)

        def _predict_all(vars_, data_, label_):
            outs = []
            for i in range(0, label_.shape[0], 16):
                outs.append(np.asarray(_pj_batch(vars_, tree.tree_map(lambda a: a[i:i + 16], data_))))
            return np.concatenate(outs, 0)[..., 0], np.asarray(label_[:, 0])[..., 0]

        def _rel(pr, y):
            return (float(np.sqrt(np.sum((pr - y) ** 2) / np.sum(y ** 2))),
                    float(np.mean(np.linalg.norm(pr - y, axis=-1) / (np.linalg.norm(y, axis=-1) + 1e-12))))

        out_dir = BENCH_OUT or ckpt_dir
        os.makedirs(out_dir, exist_ok=True)
        res_ = {}
        for tag, vv in (("raw", raw_vars), ("ema", params)):
            for split, (dd, ll) in (("val", (val_data, val_label)), ("test", (test_data, test_label))):
                pr, yy = _predict_all(vv, dd, ll)
                np.savez(os.path.join(out_dir, f"pred_{split}_{tag}.npz"), pred=pr, true=yy)
                res_[f"{split}_rel_l2_{tag}"], res_[f"{split}_rel_l2_mean_{tag}"] = _rel(pr, yy)
        print("SPLIT_METRICS", json.dumps(res_))
        f_mse, _, _, f_rel = eval_metrics_batched(params, val_data, val_label, val_eval_batch_size)
        data_one = tree.tree_map(lambda a: a[0], val_data)
        pj = jax.jit(predict_one)
        jax.block_until_ready(pj(params, data_one))
        t0 = time.perf_counter()
        for _ in range(50):
            jax.block_until_ready(pj(params, data_one))
        infer_ms = (time.perf_counter() - t0) * 1000.0 / 50
        rep_ = {"problem": PROBLEM, "fixed_operator": FIXED_OP, "model": MODEL, "seed": MODEL_SEED,
                "num_steps": num_steps, "functions_seen": num_steps * batch_size * num_pairs, **res_,
                "val_rel_l2": f_rel, "val_mse": f_mse, "train_step_ms": qifi_step_ms,
                "train_wall_s": train_wall_s, "infer_jit_ms": infer_ms, "n_params": n_qifi,
                "val_curve_rel_l2": ValRelL2, "val_curve_raw_rel_l2": RawValRelL2, "print_every": print_every}
        if HAS_STATS:
            _, st1 = qificon_model.apply(params, data_one, method=QIFICON_LM.predict_with_stats)
            stf = {k: float(np.asarray(v)) for k, v in st1.items() if np.asarray(v).ndim == 0}
            test_shape = tree.tree_map(lambda a: a.shape, data_one)
            _, tip, _ = build_matrices_from_data_shape(test_shape, mode="test", shot_num_min=0)
            sl = int(np.asarray(tip).shape[0])
            ops = qificon_op_estimate(stf, seq_len=sl, n_layers=model_config["transformer"]["n_layers"],
                                      model_dim=model_config["transformer"]["model_dim"],
                                      widening=model_config["transformer"]["widening_factor"],
                                      in_dim=2, out_dim=1)
            rep_.update(mean_spike_rate=stf.get("mean_rate"), energy_j=ops["theoretical_energy_j"],
                        energy_ratio_vs_icon=ops["energy_ratio_vs_icon"], energy_breakdown_j=ops["energy_breakdown_j"])
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(rep_, f, indent=2, default=float)
        print("BENCH_METRICS", json.dumps({k: v for k, v in rep_.items() if not k.startswith("val_curve")}, default=float))
        print("QIFICON_JOB_OK")
        sys.exit(0)

    # =============================================================================
    # 10. Clean diagnostics and plotting
    # =============================================================================

    # All figures from this section are saved to the same folder.
    fig_dir = os.environ.get("QIFICON_FIG_DIR", "qificon_burgers_train_true_spectrum_figs")
    os.makedirs(fig_dir, exist_ok=True)
    COMPARE_FIG_DIR = os.environ.get("QIFICON_COMPARE_FIG_DIR", "burgers_icon_vs_qificon_figs")

    # Light post-train only: curves, prediction, ICON-vs-QIFICON comparison.
    # Jacobian / Fourier-spectrum / singular-value diagnostics are never run.


    def set_clean_plot_style():
        plt.rcParams.update({
            "font.size": 12,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "lines.linewidth": 2.0,
            "axes.linewidth": 1.0,
            "grid.alpha": 0.35,
            "figure.dpi": 120,
        })


    set_clean_plot_style()


    def save_current_figure(filename: str):
        path = os.path.join(fig_dir, filename)
        plt.savefig(path, dpi=220, bbox_inches="tight")
        return path


    # -----------------------------------------------------------------------------
    # Prompt generation at prescribed viscosity and/or prescribed query state
    # -----------------------------------------------------------------------------

    def make_burgers_prompts_at_c(
        key: jax.Array,
        c_value: float,
        num_prompts: int,
        pairs_per_prompt: int = num_pairs,
        fixed_query_u0: jnp.ndarray | None = None,
    ) -> tuple[RawBurgers, Data, jnp.ndarray]:
        """
        Generate prompts with prescribed hidden viscosity c.

        If fixed_query_u0 is provided, the query initial condition in every prompt is
        replaced by this same function. The demo pairs are still random and encode
        the chosen viscosity through the context.
        """
        raw = generate_burgers_raw_data(
            key,
            num_operators=num_prompts,
            pairs_per_operator=pairs_per_prompt,
            n_grid=n_grid,
            n_modes=n_modes,
            c_range=(float(c_value), float(c_value) + 1e-8),
            T_final=T_final,
            fourier_decay=fourier_decay,
            bias_scale=bias_scale,
            initial_amp=initial_amp,
            n_solver_steps=n_solver_steps,
        )

        if fixed_query_u0 is not None:
            if normalize_each_function:
                raise NotImplementedError(
                    "fixed_query_u0 replacement assumes normalize_each_function=False."
                )
            uq = jnp.asarray(fixed_query_u0).reshape(n_grid)
            uq_batch = jnp.broadcast_to(uq[None, :], (num_prompts, n_grid))
            c_batch = raw.c
            uT_batch = solve_burgers_batch_jit(
                uq_batch,
                c_batch,
                T_final,
                nsteps=n_solver_steps,
            )
            raw = raw._replace(
                cond_v=raw.cond_v.at[:, demo_num, :, 0].set(uq_batch),
                qoi_v=raw.qoi_v.at[:, demo_num, :, 0].set(uT_batch),
            )

        data, label = build_icon_data(raw, demo_num=demo_num)
        return raw, data, label


    # -----------------------------------------------------------------------------
    # Fourier bases and spectra
    # -----------------------------------------------------------------------------

    def fourier_basis(n: int, kmax: int):
        x = jnp.arange(n, dtype=jnp.float32) / n
        cols = [jnp.ones_like(x)]
        k_mode = 1
        while len(cols) < kmax:
            cols.append(jnp.sqrt(2.0) * jnp.cos(2.0 * jnp.pi * k_mode * x))
            if len(cols) < kmax:
                cols.append(jnp.sqrt(2.0) * jnp.sin(2.0 * jnp.pi * k_mode * x))
            k_mode += 1
        B = jnp.stack(cols[:kmax], axis=1)
        Q, _ = jnp.linalg.qr(B)
        return Q[:, :kmax]


    def fourier_cos_sin_bases(n: int, max_mode: int):
        """Euclidean-orthonormal real cosine/sine bases, no constant mode."""
        x = jnp.arange(n, dtype=jnp.float32) / n
        C, S = [], []
        for k_mode in range(1, max_mode + 1):
            c_col = jnp.sqrt(2.0) * jnp.cos(2.0 * jnp.pi * k_mode * x)
            s_col = jnp.sqrt(2.0) * jnp.sin(2.0 * jnp.pi * k_mode * x)
            C.append(c_col / (jnp.linalg.norm(c_col) + 1e-12))
            S.append(s_col / (jnp.linalg.norm(s_col) + 1e-12))
        return jnp.stack(C, axis=1), jnp.stack(S, axis=1)


    def effective_rank(s, eps=1e-12):
        return (jnp.sum(s) ** 2) / (jnp.sum(s ** 2) + eps)


    def icon_query_map(params, data_one):
        def f_query(u_flat):
            data_new = data_one._replace(
                quest_cond_v=u_flat.reshape(data_one.quest_cond_v.shape)
            )
            return predict_one(params, data_new).reshape(-1)
        return f_query


    def true_burgers_map_u0(u0_flat: jnp.ndarray, c_value: float | jnp.ndarray) -> jnp.ndarray:
        """True Burgers solution map u0 -> u(T) at fixed viscosity c."""
        u0 = u0_flat.reshape(1, n_grid)
        c_arr = jnp.asarray(c_value, dtype=jnp.float32).reshape(1)
        uT = solve_burgers_batch_jit(u0, c_arr, T_final, nsteps=n_solver_steps)
        return uT.reshape(-1)


    def mode_gain_icon_cos_sin(params, data_one, max_mode=40):
        """Return [k, cos_gain, sin_gain] for ICON Jacobian."""
        u0_flat = data_one.quest_cond_v.reshape(-1)
        f_query = icon_query_map(params, data_one)
        n = u0_flat.shape[0]
        x = jnp.arange(n, dtype=jnp.float32) / n
        rows = []
        for k_mode in range(1, max_mode + 1):
            phi_cos = jnp.sqrt(2.0) * jnp.cos(2.0 * jnp.pi * k_mode * x)
            phi_sin = jnp.sqrt(2.0) * jnp.sin(2.0 * jnp.pi * k_mode * x)
            _, y_cos = jax.jvp(f_query, (u0_flat,), (phi_cos,))
            _, y_sin = jax.jvp(f_query, (u0_flat,), (phi_sin,))
            rows.append([
                k_mode,
                jnp.linalg.norm(y_cos) / (jnp.linalg.norm(phi_cos) + 1e-12),
                jnp.linalg.norm(y_sin) / (jnp.linalg.norm(phi_sin) + 1e-12),
            ])
        return jnp.asarray(rows)


    def mode_gain_true_cos_sin(u0_flat, c_value, max_mode=40):
        """Return [k, cos_gain, sin_gain] for the true Burgers tangent map."""
        u0_flat = jnp.asarray(u0_flat).reshape(-1)
        f_true = lambda u: true_burgers_map_u0(u, c_value)
        n = u0_flat.shape[0]
        x = jnp.arange(n, dtype=jnp.float32) / n
        rows = []
        for k_mode in range(1, max_mode + 1):
            phi_cos = jnp.sqrt(2.0) * jnp.cos(2.0 * jnp.pi * k_mode * x)
            phi_sin = jnp.sqrt(2.0) * jnp.sin(2.0 * jnp.pi * k_mode * x)
            _, y_cos = jax.jvp(f_true, (u0_flat,), (phi_cos,))
            _, y_sin = jax.jvp(f_true, (u0_flat,), (phi_sin,))
            rows.append([
                k_mode,
                jnp.linalg.norm(y_cos) / (jnp.linalg.norm(phi_cos) + 1e-12),
                jnp.linalg.norm(y_sin) / (jnp.linalg.norm(phi_sin) + 1e-12),
            ])
        return jnp.asarray(rows)


    def jacobian_spectrum_icon(params, data_one, basis_size=41):
        u0_flat = data_one.quest_cond_v.reshape(-1)
        J = jax.jacrev(icon_query_map(params, data_one))(u0_flat)
        n_out, n_in = J.shape
        J_l2 = jnp.sqrt((1.0 / n_out) / (1.0 / n_in)) * J
        Phi = fourier_basis(n_in, min(basis_size, n_in))
        Psi = fourier_basis(n_out, min(basis_size, n_out))
        A = Psi.T @ J_l2 @ Phi
        return {
            "J": J,
            "J_l2": J_l2,
            "A_fourier": A,
            "singular_values_basis": jnp.linalg.svd(A, compute_uv=False),
            "singular_values_full": jnp.linalg.svd(J_l2, compute_uv=False),
        }


    def jacobian_spectrum_true(u0_flat, c_value, basis_size=41):
        f_true = lambda u: true_burgers_map_u0(u, c_value)
        J = jax.jacrev(f_true)(jnp.asarray(u0_flat).reshape(-1))
        n_out, n_in = J.shape
        J_l2 = jnp.sqrt((1.0 / n_out) / (1.0 / n_in)) * J
        Phi = fourier_basis(n_in, min(basis_size, n_in))
        Psi = fourier_basis(n_out, min(basis_size, n_out))
        A = Psi.T @ J_l2 @ Phi
        return {
            "J": J,
            "J_l2": J_l2,
            "A_fourier": A,
            "singular_values_basis": jnp.linalg.svd(A, compute_uv=False),
            "singular_values_full": jnp.linalg.svd(J_l2, compute_uv=False),
        }


    def fourier_block_projection(J_l2: jnp.ndarray, max_mode: int = 16):
        n_out, n_in = J_l2.shape
        C_in, S_in = fourier_cos_sin_bases(n_in, max_mode)
        C_out, S_out = fourier_cos_sin_bases(n_out, max_mode)
        return {
            "cc": C_out.T @ J_l2 @ C_in,
            "cs": C_out.T @ J_l2 @ S_in,
            "sc": S_out.T @ J_l2 @ C_in,
            "ss": S_out.T @ J_l2 @ S_in,
        }


    def true_burgers_sensitivity_c(u0_flat, c_value):
        """d/dc G_c^T(u0), represented as an output function."""
        u0_flat = jnp.asarray(u0_flat).reshape(-1)
        f_c = lambda c_scalar: true_burgers_map_u0(u0_flat, c_scalar)
        return jax.jacfwd(f_c)(jnp.asarray(c_value, dtype=jnp.float32)).reshape(-1)


    def fourier_amplitudes_of_function(y, max_mode=40):
        y = jnp.asarray(y).reshape(-1)
        n = y.shape[0]
        x = jnp.arange(n, dtype=jnp.float32) / n
        rows = []
        for k_mode in range(1, max_mode + 1):
            phi_cos = jnp.sqrt(2.0) * jnp.cos(2.0 * jnp.pi * k_mode * x)
            phi_sin = jnp.sqrt(2.0) * jnp.sin(2.0 * jnp.pi * k_mode * x)
            cc = jnp.dot(y, phi_cos) / (jnp.dot(phi_cos, phi_cos) + 1e-12)
            ss = jnp.dot(y, phi_sin) / (jnp.dot(phi_sin, phi_sin) + 1e-12)
            rows.append([k_mode, jnp.abs(cc), jnp.abs(ss), cc, ss])
        return jnp.asarray(rows)


    # -----------------------------------------------------------------------------
    # Deterministic base states
    # -----------------------------------------------------------------------------

    def make_burgers_base_state(kind: str, n_grid: int = 100) -> jnp.ndarray:
        """Return shape [1, n_grid, 1]."""
        x = jnp.linspace(0.0, 1.0, n_grid, endpoint=False, dtype=jnp.float32)
        if kind == "smooth":
            u = jnp.sin(2.0 * jnp.pi * x)
        elif kind == "steep":
            u = jnp.tanh(jnp.sin(2.0 * jnp.pi * x) / 0.22)
        elif kind == "near_shock":
            u = jnp.tanh(jnp.sin(2.0 * jnp.pi * x) / 0.08)
        else:
            raise ValueError(f"Unknown base state kind: {kind}")
        u = u - jnp.mean(u)
        u = initial_amp * u / (jnp.max(jnp.abs(u)) + 1e-12)
        return u[None, :, None].astype(jnp.float32)


    def make_prompt_with_base_state(c_value: float, base_kind: str, key_seed: int):
        base_uq = make_burgers_base_state(base_kind, n_grid=n_grid)
        raw, data, label = make_burgers_prompts_at_c(
            jax.random.PRNGKey(key_seed),
            c_value=float(c_value),
            num_prompts=1,
            pairs_per_prompt=num_pairs,
            fixed_query_u0=base_uq.reshape(-1),
        )
        return tree.tree_map(lambda x: x[0], data), raw, label, base_uq


    # -----------------------------------------------------------------------------
    # Compute diagnostics first, plot afterwards
    # -----------------------------------------------------------------------------

    def evaluate_prediction(params, data, label):
        pred = predict_batch(params, data)
        target = label[:, 0]
        diff = pred - target
        return pred, target, jnp.mean(diff ** 2), jnp.linalg.norm(diff) / (jnp.linalg.norm(target) + 1e-12)


    def compute_context_spectrum_cos_sin(fixed_uq, c_values, num_contexts_per_c=5, max_mode=40, key_seed=2028):
        key0 = jax.random.PRNGKey(key_seed)
        icon_mean, icon_std, true_list = [], [], []
        for i, c_value in enumerate(c_values):
            key_i = jax.random.fold_in(key0, i)
            raw_i, data_i, _ = make_burgers_prompts_at_c(
                key_i,
                c_value=float(c_value),
                num_prompts=num_contexts_per_c,
                pairs_per_prompt=num_pairs,
                fixed_query_u0=fixed_uq,
            )
            gains_c = []
            for j in range(num_contexts_per_c):
                data_one = tree.tree_map(lambda x: x[j], data_i)
                gains_c.append(np.asarray(mode_gain_icon_cos_sin(params, data_one, max_mode=max_mode))[:, 1:3])
            gains_c = np.stack(gains_c, axis=0)  # [R, K, 2]
            icon_mean.append(gains_c.mean(axis=0))
            icon_std.append(gains_c.std(axis=0))
            true_list.append(np.asarray(mode_gain_true_cos_sin(jnp.asarray(fixed_uq).reshape(-1), float(c_value), max_mode=max_mode))[:, 1:3])
        return {
            "k": np.arange(1, max_mode + 1),
            "c_values": np.asarray(c_values, dtype=float),
            "icon_mean": np.stack(icon_mean, axis=0),
            "icon_std": np.stack(icon_std, axis=0),
            "true": np.stack(true_list, axis=0),
        }


    def compute_base_state_diagnostics(base_kinds, c_value=0.02, contexts_per_base=3, max_mode=40, key_seed=13579):
        out = {
            "base_kinds": tuple(base_kinds),
            "c_value": float(c_value),
            "k": np.arange(1, max_mode + 1),
            "prediction": {},
            "spectrum": {},
        }
        for bi, base_kind in enumerate(base_kinds):
            icon_runs = []
            data_for_prediction = None
            raw_for_prediction = None
            label_for_prediction = None
            for r in range(contexts_per_base):
                seed_i = key_seed + 1000 * bi + r
                data_one, raw, label, base_uq = make_prompt_with_base_state(c_value, base_kind, seed_i)
                g_icon = mode_gain_icon_cos_sin(params, data_one, max_mode=max_mode)
                icon_runs.append(np.asarray(g_icon)[:, 1:3])
                if r == 0:
                    data_for_prediction = data_one
                    raw_for_prediction = raw
                    label_for_prediction = label
            icon_runs = np.stack(icon_runs, axis=0)
            u0_flat = data_for_prediction.quest_cond_v.reshape(-1)
            g_true = mode_gain_true_cos_sin(u0_flat, c_value, max_mode=max_mode)
            pred = np.asarray(predict_one(params, data_for_prediction)).reshape(-1)
            true = np.asarray(label_for_prediction[0, 0]).reshape(-1)
            x = np.asarray(data_for_prediction.quest_qoi_k[0, :, 0])
            out["prediction"][base_kind] = {
                "x": x,
                "u0": np.asarray(data_for_prediction.quest_cond_v[0, :, 0]),
                "true": true,
                "pred": pred,
            }
            out["spectrum"][base_kind] = {
                "icon_mean": icon_runs.mean(axis=0),
                "icon_std": icon_runs.std(axis=0),
                "true": np.asarray(g_true)[:, 1:3],
            }
        return out


    def compute_base_state_viscosity_grid(base_kinds, c_values, contexts_per_case=2, max_mode=30, key_seed=97531):
        out = {
            "base_kinds": tuple(base_kinds),
            "c_values": np.asarray(c_values, dtype=float),
            "k": np.arange(1, max_mode + 1),
            "results": {},
        }
        for bi, base_kind in enumerate(base_kinds):
            for ci, c_value in enumerate(c_values):
                icon_runs = []
                data_ref = None
                for r in range(contexts_per_case):
                    seed_i = key_seed + 10000 * bi + 1000 * ci + r
                    data_one, _, _, _ = make_prompt_with_base_state(float(c_value), base_kind, seed_i)
                    icon_runs.append(np.asarray(mode_gain_icon_cos_sin(params, data_one, max_mode=max_mode))[:, 1:3])
                    if data_ref is None:
                        data_ref = data_one
                icon_runs = np.stack(icon_runs, axis=0)
                u0_flat = data_ref.quest_cond_v.reshape(-1)
                g_true = mode_gain_true_cos_sin(u0_flat, float(c_value), max_mode=max_mode)
                out["results"][(base_kind, float(c_value))] = {
                    "icon_mean": icon_runs.mean(axis=0),
                    "icon_std": icon_runs.std(axis=0),
                    "true": np.asarray(g_true)[:, 1:3],
                }
        return out


    def compute_final_diagnostics():
        """Compute all numerical arrays first; no plotting is done here."""
        results = {}

        # Training curves.
        results["training"] = {
            "Loss": np.asarray(Loss),
            "ValMSE": np.asarray(ValMSE),
            "ValRelL2": np.asarray(ValRelL2),
            "print_every": print_every,
        }

        # In-distribution test prompt and one reference query.
        raw_test, test_data, test_label = make_burgers_prompts_at_c(
            jax.random.PRNGKey(1234),
            c_value=0.02,
            num_prompts=8,
            pairs_per_prompt=num_pairs,
            fixed_query_u0=None,
        )
        pred, target, mse, rel_l2 = evaluate_prediction(params, test_data, test_label)
        data_one = tree.tree_map(lambda x: x[0], test_data)
        c0 = float(raw_test.c[0])
        fixed_uq = np.asarray(data_one.quest_cond_v[0, :, 0])
        x = np.asarray(data_one.quest_qoi_k[0, :, 0])

        results["prediction_example"] = {
            "x": x,
            "c0": c0,
            "u0": fixed_uq,
            "true": np.asarray(target[0]).reshape(-1),
            "pred": np.asarray(pred[0]).reshape(-1),
            "mse": float(mse),
            "rel_l2": float(rel_l2),
            "test_data": test_data,
            "test_label": test_label,
            "data_one": data_one,
            "raw_test": raw_test,
        }

        print("Jacobian/spectrum diagnostics disabled.")
        return results


    # -----------------------------------------------------------------------------
    # Plotting functions: all figures are made from precomputed results.
    # No plot titles are used.
    # -----------------------------------------------------------------------------

    def plot_training_curves(results):
        tr = results["training"]
        plt.figure(figsize=(6.2, 4.0))
        plt.semilogy(np.maximum(tr["Loss"], 1e-16), label="train MSE")
        plt.semilogy(np.maximum(tr["ValMSE"], 1e-16), label="validation MSE")
        plt.xlabel(f"printed index, every {tr['print_every']} steps")
        plt.ylabel("MSE")
        plt.grid(True, which="both")
        plt.legend(frameon=False)
        plt.tight_layout()
        save_current_figure("training_curves.png")
        plt.close()


    def plot_prediction_example_clean(results):
        r = results["prediction_example"]
        plt.figure(figsize=(6.2, 4.0))
        plt.plot(r["x"], r["true"], "k-", label="true")
        plt.plot(r["x"], r["pred"], "r--", label="QIFICON")
        plt.xlabel("x")
        plt.ylabel("u(T,x)")
        plt.grid(True)
        plt.legend(frameon=False)
        plt.tight_layout()
        save_current_figure("prediction_example.png")
        plt.close()


    def plot_query_gain_cos_sin(results):
        r = results["query_gain"]
        k = r["k"]
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8), sharey=True)
        labels = ["cosine perturbation", "sine perturbation"]
        for j, ax in enumerate(axes):
            ax.plot(k, r["true"][:, j], "k-o", label="true tangent")
            ax.plot(k, r["icon"][:, j], "r--s", label="QIFICON Jacobian")
            ax.axvline(n_modes, linestyle="--", color="0.4", label=r"training bandwidth")
            ax.set_xlabel("Fourier mode k")
            ax.set_ylabel("Jacobian gain")
            ax.grid(True)
            ax.text(0.05, 0.92, labels[j], transform=ax.transAxes, ha="left", va="top")
        axes[0].legend(frameon=False)
        plt.tight_layout()
        save_current_figure("true_vs_icon_query_gain_cos_sin.png")
        plt.close()


    def plot_singular_values_clean(results):
        r = results["singular_values"]
        s_true = r["true"] / (r["true"][0] + 1e-12)
        s_icon = r["icon"] / (r["icon"][0] + 1e-12)
        plt.figure(figsize=(6.2, 4.0))
        plt.semilogy(s_true, "k-o", label="true tangent")
        plt.semilogy(s_icon, "r--s", label="QIFICON Jacobian")
        plt.xlabel("index")
        plt.ylabel("normalized singular value")
        plt.grid(True, which="both")
        plt.legend(frameon=False)
        plt.tight_layout()
        save_current_figure("true_vs_icon_singular_values.png")
        plt.close()


    def plot_c_sensitivity_clean(results):
        amps = results["c_sensitivity"]["amps"]
        k = amps[:, 0]
        plt.figure(figsize=(6.2, 4.0))
        plt.semilogy(k, amps[:, 1], "o-", label="cos coefficient")
        plt.semilogy(k, amps[:, 2], "s--", label="sin coefficient")
        plt.xlabel("Fourier mode k")
        plt.ylabel(r"amplitude of $\partial_c G_c^T(u_0)$")
        plt.grid(True, which="both")
        plt.legend(frameon=False)
        plt.tight_layout()
        save_current_figure("true_c_sensitivity_spectrum_cos_sin.png")
        plt.close()


    def plot_fourier_blocks_clean(results):
        block_names = [
            ("cc", "cos input", "cos output"),
            ("cs", "sin input", "cos output"),
            ("sc", "cos input", "sin output"),
            ("ss", "sin input", "sin output"),
        ]
        for key in ["true", "icon", "error"]:
            blocks = results["fourier_blocks"][key]
            vmax = max(float(np.max(np.abs(blocks[b]))) for b, _, _ in block_names) + 1e-12
            fig, axes = plt.subplots(2, 2, figsize=(8.0, 7.0), constrained_layout=True)
            for ax, (b, xlabel, ylabel) in zip(axes.ravel(), block_names):
                im = ax.imshow(blocks[b], origin="lower", aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
                ax.set_xticks(np.arange(blocks[b].shape[1]))
                ax.set_yticks(np.arange(blocks[b].shape[0]))
                ax.set_xticklabels(np.arange(1, blocks[b].shape[1] + 1))
                ax.set_yticklabels(np.arange(1, blocks[b].shape[0] + 1))
                fig.colorbar(im, ax=ax, shrink=0.8)
            save_current_figure(f"split_fourier_blocks_{key}.png")
            plt.close()


    def plot_context_spectrum_clean(results):
        r = results["context"]
        k = r["k"]
        c_values = r["c_values"]
        for source, arr, filename_prefix in [
            ("QIFICON", r["icon_mean"], "context_spectrum_icon"),
            ("true", r["true"], "context_spectrum_true"),
        ]:
            fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8), sharey=True)
            for j, ax in enumerate(axes):
                for i, c_value in enumerate(c_values):
                    ax.plot(k, arr[i, :, j], "o-", label=f"c={c_value:g}")
                ax.axvline(n_modes, linestyle="--", color="0.3")
                ax.set_xlabel("Fourier mode k")
                ax.set_ylabel(f"{source} Jacobian gain")
                ax.grid(True)
                ax.text(0.05, 0.92, "cos" if j == 0 else "sin", transform=ax.transAxes, ha="left", va="top")
            axes[-1].legend(frameon=False, ncol=2)
            plt.tight_layout()
            save_current_figure(f"{filename_prefix}_cos_sin_ood.png")
            plt.close()

        # Relative error over c, computed from cos and sin gains together, not pair gain.
        rel_errors = np.linalg.norm(r["icon_mean"] - r["true"], axis=(1, 2)) / (
            np.linalg.norm(r["true"], axis=(1, 2)) + 1e-12
        )
        plt.figure(figsize=(6.2, 4.0))
        plt.semilogy(c_values, rel_errors, "o-")
        plt.axvspan(c_range[0], c_range[1], alpha=0.18, label="training range")
        plt.xlabel("hidden viscosity c")
        plt.ylabel("relative spectral error")
        plt.grid(True, which="both")
        plt.legend(frameon=False)
        plt.tight_layout()
        save_current_figure("context_spectrum_error_vs_c_cos_sin.png")
        plt.close()
        return rel_errors


    def plot_base_state_predictions(results):
        r = results["base"]
        base_kinds = r["base_kinds"]
        fig, axes = plt.subplots(len(base_kinds), 2, figsize=(9.2, 3.0 * len(base_kinds)), sharex=True)
        if len(base_kinds) == 1:
            axes = axes[None, :]
        for i, kind in enumerate(base_kinds):
            rr = r["prediction"][kind]
            axes[i, 0].plot(rr["x"], rr["u0"], "k-")
            axes[i, 0].set_ylabel(kind.replace("_", " "))
            axes[i, 0].grid(True)
            axes[i, 1].plot(rr["x"], rr["true"], "k-", label="true")
            axes[i, 1].plot(rr["x"], rr["pred"], "r--", label="QIFICON")
            axes[i, 1].grid(True)
        axes[-1, 0].set_xlabel("x")
        axes[-1, 1].set_xlabel("x")
        axes[0, 0].text(0.05, 0.90, r"$u_0$", transform=axes[0, 0].transAxes)
        axes[0, 1].text(0.05, 0.90, r"$u(T)$", transform=axes[0, 1].transAxes)
        axes[0, 1].legend(frameon=False)
        plt.tight_layout()
        save_current_figure("burgers_base_state_predictions.png")
        plt.close()


    def plot_base_state_spectra_clean(results):
        r = results["base"]
        k = r["k"]
        base_kinds = r["base_kinds"]
        fig, axes = plt.subplots(len(base_kinds), 2, figsize=(10.0, 3.0 * len(base_kinds)), sharex=True, sharey=True)
        if len(base_kinds) == 1:
            axes = axes[None, :]
        for i, kind in enumerate(base_kinds):
            spec = r["spectrum"][kind]
            for j in range(2):
                ax = axes[i, j]
                ax.plot(k, spec["true"][:, j], "k-o", label="true tangent")
                ax.plot(k, spec["icon_mean"][:, j], "r--s", label="QIFICON Jacobian")
                ax.fill_between(
                    k,
                    spec["icon_mean"][:, j] - spec["icon_std"][:, j],
                    spec["icon_mean"][:, j] + spec["icon_std"][:, j],
                    alpha=0.18,
                )
                ax.axvline(n_modes, linestyle="--", color="0.3")
                ax.grid(True)
                ax.set_ylabel(kind.replace("_", " ") if j == 0 else "")
                ax.text(0.05, 0.90, "cos" if j == 0 else "sin", transform=ax.transAxes, ha="left", va="top")
        axes[-1, 0].set_xlabel("Fourier mode k")
        axes[-1, 1].set_xlabel("Fourier mode k")
        axes[0, 0].legend(frameon=False)
        plt.tight_layout()
        save_current_figure("burgers_true_vs_icon_base_state_spectra_cos_sin.png")
        plt.close()


    def plot_base_state_viscosity_grid_clean(results):
        r = results["base_grid"]
        k = r["k"]
        base_kinds = r["base_kinds"]
        c_values = r["c_values"]
        fig, axes = plt.subplots(len(base_kinds), 2, figsize=(10.0, 3.0 * len(base_kinds)), sharex=True, sharey=True)
        if len(base_kinds) == 1:
            axes = axes[None, :]
        for i, kind in enumerate(base_kinds):
            for j in range(2):
                ax = axes[i, j]
                for c_value in c_values:
                    spec = r["results"][(kind, float(c_value))]
                    ax.plot(k, spec["true"][:, j], "-", label=f"true c={c_value:g}")
                    ax.plot(k, spec["icon_mean"][:, j], "--", label=f"QIFICON c={c_value:g}")
                ax.axvline(n_modes, linestyle="--", color="0.3")
                ax.grid(True)
                ax.set_ylabel(kind.replace("_", " ") if j == 0 else "")
                ax.text(0.05, 0.90, "cos" if j == 0 else "sin", transform=ax.transAxes, ha="left", va="top")
        axes[-1, 0].set_xlabel("Fourier mode k")
        axes[-1, 1].set_xlabel("Fourier mode k")
        axes[0, 1].legend(frameon=False, ncol=2, fontsize=8)
        plt.tight_layout()
        save_current_figure("burgers_true_vs_icon_base_state_viscosity_grid_cos_sin.png")
        plt.close()


    def plot_all_figures(results):
        plot_training_curves(results)
        plot_prediction_example_clean(results)


    def _durable_copy():
        """Copy run artifacts to the user's durable account (scratch is ephemeral)."""
        if os.environ.get("QIFICON_SKIP_DURABLE", "0") == "1":
            print("Skipping durable copy (QIFICON_SKIP_DURABLE=1).")
            return
        dest_run = os.environ.get("QIFICON_DURABLE_DEST")
        if not dest_run:
            # Default used to dump into durable/run/; that would clobber v1-era names.
            print("QIFICON_DURABLE_DEST unset; skip generic durable/run copy.")
            return
        scratch_run = os.getcwd()
        os.makedirs(dest_run, exist_ok=True)
        import shutil
        mapping = {
            os.path.basename(ckpt_dir.rstrip("/")): "ckpt",
            os.path.basename(fig_dir.rstrip("/")): "figs_train",
            os.path.basename(COMPARE_FIG_DIR.rstrip("/")): "figs_compare",
        }
        for src_name, dst_name in mapping.items():
            src = os.path.join(scratch_run, src_name)
            if os.path.isdir(src):
                dst = os.path.join(dest_run, dst_name)
                print(f"Copying {src} -> {dst}")
                shutil.copytree(src, dst, dirs_exist_ok=True)
        print("Durable copy done.")


    def _load_icon_params():
        path = ICON_CKPT_PATH
        if not os.path.isfile(path):
            alt = path
            if os.path.isfile(alt):
                path = alt
            else:
                print(f"ICON checkpoint not found at {ICON_CKPT_PATH}; skip comparison.")
                return None
        with open(path, "rb") as f:
            blob = f.read()
        loaded = serialization.from_bytes(icon_params_template, blob)
        print(f"Loaded frozen ICON checkpoint from {path}")
        return loaded


    def _time_icon_train_step(icon_p, n_rep: int = 30):
        """Time ICON's train_step exactly like QIFICON's (compiled, block_until_ready)."""
        icon_fwd = jax.vmap(lambda p, d: icon_model.apply(p, d), in_axes=(None, 0))
        tx_i = optax.chain(
            optax.clip_by_global_norm(clip_norm),
            optax.adamw(learning_rate=lr_schedule, weight_decay=weight_decay),
        )
        st = tx_i.init(icon_p)

        @jax.jit
        def icon_step(p, s, bd, bl):
            target = build_train_target(bd, bl)

            def lf(pp):
                return jnp.mean((icon_fwd(pp, bd) - target) ** 2)

            loss, g = jax.value_and_grad(lf)(p)
            u, s2 = tx_i.update(g, s, p)
            return optax.apply_updates(p, u), s2, loss

        kk = jax.random.PRNGKey(999)
        bd, bl = sample_offline_prompt_batch(raw_train_pool, kk)
        p, s, l = icon_step(icon_p, st, bd, bl)
        jax.block_until_ready(l)
        times = []
        for _ in range(n_rep):
            kk, kb = jax.random.split(kk)
            bd, bl = sample_offline_prompt_batch(raw_train_pool, kb)
            t0 = time.perf_counter()
            p, s, l = icon_step(p, s, bd, bl)
            jax.block_until_ready(l)
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.mean(times)), float(np.std(times))


    def _run_icon_qificon_comparison(final_results):
        import qificon.analysis as qc

        icon_params = _load_icon_params()
        if icon_params is None:
            return

        def icon_predict_one(p, data_one):
            return icon_model.apply(p, data_one, method=ICON_LM.predict)

        icon_predict_batch = jax.vmap(icon_predict_one, in_axes=(None, 0))

        pred_ex = final_results["prediction_example"]
        data_one = pred_ex["data_one"]
        test_data = pred_ex["test_data"]
        test_label = pred_ex["test_label"]
        x = np.asarray(pred_ex["x"])
        u0 = np.asarray(pred_ex["u0"])
        true_T = np.asarray(pred_ex["true"])
        qifi_T = np.asarray(pred_ex["pred"])
        icon_T = np.asarray(icon_predict_one(icon_params, data_one)).reshape(-1)
        c0 = float(pred_ex["c0"])

        # Batch samples for heatmaps
        icon_samples = np.asarray(icon_predict_batch(icon_params, test_data)).reshape(test_label.shape[0], -1)
        qifi_samples = np.asarray(predict_batch(params, test_data)).reshape(test_label.shape[0], -1)
        true_samples = np.asarray(test_label[:, 0]).reshape(test_label.shape[0], -1)

        if not HAS_STATS:
            _icon_jit = jax.jit(icon_predict_one)
            _m_jit = jax.jit(predict_one)
            ib = qc.benchmark_fn(lambda: _icon_jit(icon_params, data_one), n_warm=3, n_rep=50)
            mb = qc.benchmark_fn(lambda: _m_jit(params, data_one), n_warm=3, n_rep=50)
            rel8 = lambda a: float(np.linalg.norm(a - true_samples) / (np.linalg.norm(true_samples) + 1e-12))
            ctrl = {
                "model": MODEL,
                "rel_l2_icon_1prompt": float(np.linalg.norm(icon_T - true_T) / (np.linalg.norm(true_T) + 1e-12)),
                "rel_l2_model_1prompt": float(np.linalg.norm(qifi_T - true_T) / (np.linalg.norm(true_T) + 1e-12)),
                "rel_l2_icon_8prompts_c0.02": rel8(icon_samples),
                "rel_l2_model_8prompts_c0.02": rel8(qifi_samples),
                "infer_jit_ms_icon": ib["mean_ms"],
                "infer_jit_ms_model": mb["mean_ms"],
                "train_step_ms_model": qifi_step_ms,
                "n_params": n_qifi,
            }
            os.makedirs(COMPARE_FIG_DIR, exist_ok=True)
            with open(os.path.join(COMPARE_FIG_DIR, "control_metrics.json"), "w") as f:
                json.dump(ctrl, f, indent=2)
            print("CONTROL_METRICS", json.dumps(ctrl))
            return

        # True space-time trajectory of the query IC
        u0_j = jnp.asarray(u0).reshape(1, n_grid)
        c_j = jnp.asarray([c0], dtype=jnp.float32)
        n_save = 41
        u_traj, t_traj = qc.solve_trajectory(u0_j, c_j, T_final, n_solver_steps, n_save)
        u_true_xt = np.asarray(u_traj[:, 0, :])
        t_np = np.asarray(t_traj)

        # Sequence length for MAC/SOP estimates: the TEST-mode prompt that both
        # models actually run at inference (not the longer train-mode prompt).
        test_shape = tree.tree_map(lambda a: a.shape, data_one)
        _, test_index_pos, _ = build_matrices_from_data_shape(test_shape, mode="test", shot_num_min=0)
        seq_len = int(np.asarray(test_index_pos).shape[0])
        icon_macs = icon_transformer_macs(
            seq_len, model_config["transformer"]["n_layers"],
            model_config["transformer"]["model_dim"],
            model_config["transformer"]["widening_factor"],
        )
        # Measured spike statistics of one test-mode inference.
        qifi_pred_s, qifi_stats = qificon_model.apply(
            params, data_one, method=QIFICON_LM.predict_with_stats
        )
        stats_f = {
            k: float(np.asarray(v)) for k, v in qifi_stats.items() if np.asarray(v).ndim == 0
        }
        n_events = stats_f["n_events_total"]
        n_net_spikes = stats_f["n_net_spikes_total"]
        mean_rate = stats_f["mean_rate"]
        in_dim = int(data_one.demo_cond_k.shape[-1] + data_one.demo_cond_v.shape[-1])
        qifi_ops = qificon_op_estimate(
            stats_f,
            seq_len=seq_len,
            n_layers=model_config["transformer"]["n_layers"],
            model_dim=model_config["transformer"]["model_dim"],
            widening=model_config["transformer"]["widening_factor"],
            in_dim=in_dim,
            out_dim=model_config["out_dim"],
            n_heads=model_config["transformer"]["n_heads"],
            head_dim=model_config["transformer"]["head_dim"],
        )
        qifi_ops["measured_n_events_total"] = n_events
        qifi_ops["measured_n_net_spikes_total"] = n_net_spikes
        qifi_ops["measured_mean_rate"] = mean_rate
        qifi_ops["measured_mean_rate_per_layer"] = [
            float(r) for r in np.asarray(qifi_stats["mean_rate_per_layer"])
        ]
        print("===== ENERGY (test-mode inference, one prompt) =====")
        print(json.dumps({
            "seq_len": seq_len,
            "icon_energy_j": icon_macs["theoretical_energy_j"],
            "qificon_energy_j": qifi_ops["theoretical_energy_j"],
            "ratio_qificon_over_icon": qifi_ops["energy_ratio_vs_icon"],
            "breakdown_j": qifi_ops["energy_breakdown_j"],
            "mean_rate": mean_rate,
        }, indent=2))

        # Inference latency (single sample)
        def _icon_infer():
            return icon_predict_one(icon_params, data_one)

        def _qifi_infer():
            return predict_one(params, data_one)

        icon_infer_eager = qc.benchmark_fn(_icon_infer, n_warm=2, n_rep=8)
        qifi_infer_eager = qc.benchmark_fn(_qifi_infer, n_warm=2, n_rep=8)
        # Jitted inference is the fair device-latency comparison (eager mostly times Python dispatch).
        _icon_jit = jax.jit(icon_predict_one)
        _qifi_jit = jax.jit(predict_one)
        icon_infer = qc.benchmark_fn(lambda: _icon_jit(icon_params, data_one), n_warm=3, n_rep=50)
        qifi_infer = qc.benchmark_fn(lambda: _qifi_jit(params, data_one), n_warm=3, n_rep=50)
        icon_infer["mode"] = "jit"
        qifi_infer["mode"] = "jit"
        print(f"INFER jit: ICON {icon_infer['mean_ms']:.3f} ms  QIFICON {qifi_infer['mean_ms']:.3f} ms | "
              f"eager: ICON {icon_infer_eager['mean_ms']:.1f} ms  QIFICON {qifi_infer_eager['mean_ms']:.1f} ms")

        # ICON train-step time measured here, the same way as QIFICON's.
        try:
            icon_step_ms, icon_step_std_ms = _time_icon_train_step(icon_params)
            icon_src = "this job, timed ICON train_step after compile (same protocol as QIFICON)"
        except Exception as exc:  # fall back to the job-6496423 wall clock
            print(f"ICON step timing failed ({exc!r}); falling back to job wall clock.")
            icon_step_ms = (3.6 * 3600.0 * 1000.0) / 200000.0
            icon_step_std_ms = 0.0
            icon_src = "job 6496423 wall / 200000 steps (~3.6 h), includes eval + data"
        train_step_times = {
            "icon_ms": icon_step_ms,
            "icon_std_ms": icon_step_std_ms,
            "icon_source": icon_src,
            "qificon_ms": qifi_step_ms,
            "qificon_std_ms": qifi_step_std_ms,
            "qificon_source": "this job, timed train_step after compile",
        }

        extra = {
            "param_count": param_report,
            "qificon_train_wall_s": train_wall_s,
            "icon_ckpt": ICON_CKPT_PATH,
            "n_events_total": n_events,
            "n_net_spikes_total": n_net_spikes,
            "mean_rate": mean_rate,
            "qificon_energy_breakdown_j": qifi_ops["energy_breakdown_j"],
        }
        os.makedirs(COMPARE_FIG_DIR, exist_ok=True)
        qc.run_comparison(
            fig_dir=COMPARE_FIG_DIR,
            x=x,
            u0=u0,
            true_T=true_T,
            icon_T=icon_T,
            qifi_T=qifi_T,
            u_true_xt=u_true_xt,
            t=t_np,
            true_samples=true_samples,
            icon_samples=icon_samples,
            qifi_samples=qifi_samples,
            icon_bench={"infer": icon_infer, "infer_eager": icon_infer_eager},
            qifi_bench={"infer": qifi_infer, "infer_eager": qifi_infer_eager},
            icon_macs=icon_macs,
            qifi_ops=qifi_ops,
            train_step_times=train_step_times,
            extra_metrics=extra,
            c_value=c0,
        )


    print("\nWriting light diagnostics (no Jacobians)...")
    final_results = compute_final_diagnostics()

    print("Plotting training/prediction figures...")
    plot_all_figures(final_results)

    np.savez(
        os.path.join(fig_dir, "burgers_train_clean_diagnostics_results.npz"),
        training_Loss=final_results["training"]["Loss"],
        training_ValMSE=final_results["training"]["ValMSE"],
        prediction_x=final_results["prediction_example"]["x"],
        prediction_u0=final_results["prediction_example"]["u0"],
        prediction_true=final_results["prediction_example"]["true"],
        prediction_icon=final_results["prediction_example"]["pred"],
    )
    print(f"Saved final figures and arrays to {fig_dir}/")

    print("\nRunning ICON vs QIFICON comparison (frozen ICON ckpt)...")
    try:
        _run_icon_qificon_comparison(final_results)
    except Exception as exc:
        print(f"Comparison figures failed: {exc!r}")
        import traceback
        traceback.print_exc()

    _durable_copy()
    print("QIFICON_JOB_OK")