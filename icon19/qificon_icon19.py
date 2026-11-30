"""QIFICON in the ICON-19 pipeline of Yang et al. (ICON, PNAS 2023; ICON-LM, 2023).

QIFICONIcon19 is their decoder-only IconGPTModel (models_lm.py) with the softmax transformer replaced by QIFICON's
spike-driven backbone (qificon_ext.backbone.QIFThetaBackbone). Everything else is theirs: the token sequence
(build_data_sequence), the pair/role index and its learned embedding, the compact ICON mask (realised exactly by the
run-layout attention), the key mask for variable-length functions, the output selection and the training loss
(next-function prediction without captions, shot_num_min = 1).

QIFICONRunner has the interface of their Runner (iter, get_loss, get_pred, get_error, save, restore) and adds what
QIFICON's training needs: BatchNorm statistics pooled over the batch, the LN->BN blend theta_p, random start phases
for the first part of training, a weight average (EMA) and precise-BN recalibration of the running statistics.
"""
import os
import pickle

import jax
import jax.numpy as jnp
import jax.tree_util as tree
import numpy as np
import optax
from flax import linen as nn
from flax import traverse_util
from flax.core import freeze, unfreeze

import icon_code  # noqa: F401  (puts their icon-lm code on the path)
import models_utils as mu
from models_lm import build_matrices_from_data_shape

from qificon_ext.backbone import (
    BN_MOMENTUM, QDense, QIFThetaBackbone, analog_o, d_in, d_o, d_place, fast_attn, nodiv_attn, pos_centers,
    place_spike, post_norm, quant_fixed, signed_neurons, ssa_time_steps, use_remat,
)

TRANSFORMER_KEYS = ("n_layers", "n_heads", "head_dim", "model_dim", "widening_factor")


def index_pos_np(data_shape, config, mode, shot_num_min):
    """Pair/role index 3p + r of every token, as NumPy (static under jit), from their shape lists."""
    _, _, _, cl, kvl, kl = build_matrices_from_data_shape(
        data_shape, config, True, mode=mode, caption_len=0, shot_num_min=shot_num_min, return_shape_list=True)
    idx = []
    for i, (c, kv, k) in enumerate(zip(cl, kvl, kl)):
        idx += [3 * i] * int(c) + [3 * i + 1] * int(kv) + [3 * i + 2] * int(k)
    return np.asarray(idx, dtype=np.int32)


class QIFICONIcon19(nn.Module):
    config: dict
    index_train: np.ndarray          # [L_train] pair/role index of the training sequence (shot_num_min = 1)
    out_mask_train: np.ndarray       # [L_train] tokens whose outputs enter the loss

    def setup(self):
        tc = self.config["transformer"]
        self.pre_projection = QDense(tc["model_dim"], name="pre_projection")
        self.func_pos_embedding = nn.Embed(self.config["demo_max_num"] * 3, tc["model_dim"], name="func_pos_embedding")
        self.backbone = QIFThetaBackbone(
            **{k: tc[k] for k in TRANSFORMER_KEYS},
            n_pairs=self.config["demo_max_num"], d_max=ssa_time_steps(), remat=use_remat(), signed=signed_neurons(),
            analog_o=analog_o(), pos_p=pos_centers(), place_spike=place_spike(), fast_attn=fast_attn(), d_o=d_o(),
            d_place=d_place(), nodiv=nodiv_attn(), d_in=d_in(), post_norm=post_norm(), name="qif_backbone")
        self.post_projection = QDense(self.config["out_dim"], name="post_projection")

    def basic_forward(self, data, mode, shot_num_min, index_pos, train=False, pure_bn=False, return_stats=False):
        demo_num = len(data.demo_cond_k)
        bools = mu.build_bool_sequence(demo_num, mode=mode, shot_num_min=shot_num_min)
        sequence = mu.build_data_sequence(data, *bools)          # [L, k_dim + v_dim], keys (index, t, x)
        key_valid = mu.build_data_mask(data, *bools).astype(sequence.dtype)
        pos = sequence[:, 1:3]                                     # (t, x) of every token, for the place cells
        h = self.pre_projection(quant_fixed(sequence))
        h = quant_fixed(h + quant_fixed(self.func_pos_embedding(index_pos)))
        out = self.backbone(h, index_pos=index_pos, key_valid=key_valid, pos=pos, return_stats=return_stats,
                            train=train, pure_bn=pure_bn)
        h, stats = out if return_stats else (out, None)
        return self.post_projection(h), stats

    def __call__(self, data):
        return self.basic_forward(data, "train", 1, self.index_train)[0][self.out_mask_train]

    def call_with_rate(self, data, pure_bn=False, bn_axis=None):
        y, st = self.basic_forward(data, "train", 1, self.index_train, train=(bn_axis if bn_axis else True),
                                   pure_bn=pure_bn, return_stats=True)
        return y[self.out_mask_train], st["mean_rate"]

    def predict(self, data):
        ip = index_pos_np(tree.tree_map(lambda x: x.shape, data), self.config, "test", 0)
        return self.basic_forward(data, "test", 0, ip)[0][-data.quest_qoi_mask.shape[-1]:, :]

    def predict_with_stats(self, data):
        ip = index_pos_np(tree.tree_map(lambda x: x.shape, data), self.config, "test", 0)
        y, st = self.basic_forward(data, "test", 0, ip, return_stats=True)
        return y[-data.quest_qoi_mask.shape[-1]:, :], {k: st[k] for k in (
            "mean_rate", "synaptic_sops_total", "attn_acs_total", "analog_macs_total", "neuron_ops_total",
            "n_neurons_total")}


def gt_and_mask(data, label, shot_num_min=1):
    """Their _build_gt_and_mask (runner_jax.Runner_lm), for one prompt."""
    gt = jnp.concatenate([data.demo_qoi_v[shot_num_min:].reshape(-1, data.demo_qoi_v.shape[-1]), label[0]], axis=0)
    mask = jnp.concatenate([data.demo_qoi_mask[shot_num_min:].reshape(-1), data.quest_qoi_mask[0]], axis=0)
    return gt, mask


def _is_stat(path):
    return path[-1] in ("mean", "meansq")


class QIFICONRunner:
    """Their Runner interface on one device (data without a device axis: [batch, ...])."""

    def __init__(self, seed, data, model_config, optimizer, num_steps, ptbn_frac=0.8, dither_stop=0.8,
                 ema_decay=0.9995, ema_every=10, rate_lambda=1e-4, rate_target=0.1, dither=True):
        self.config = freeze(model_config)
        sample = tree.tree_map(lambda x: x[0], data)
        shape = tree.tree_map(lambda x: x.shape, sample)
        _, _, out_mask = build_matrices_from_data_shape(shape, self.config, True, mode="train", caption_len=0,
                                                        shot_num_min=1)
        self.model = QIFICONIcon19(self.config, index_pos_np(shape, self.config, "train", 1), np.asarray(out_mask))
        key = jax.random.PRNGKey(seed)
        key, k_init = jax.random.split(key)
        self.key = key
        v = unfreeze(self.model.init({"params": k_init}, sample))
        self.variables = {"params": v["params"], "batch_stats": v["batch_stats"]}
        self.ema = self.variables["params"]
        self.optimizer = optimizer
        self.opt_state = optimizer.init(self.variables["params"])
        self.num_steps, self.ptbn_frac, self.dither_stop = num_steps, ptbn_frac, dither_stop
        self.ema_decay, self.ema_every, self.dither = ema_decay, ema_every, dither
        self.rate_lambda, self.rate_target = rate_lambda, rate_target
        self.train_step = 0
        self.n_params = int(sum(x.size for x in tree.tree_leaves(self.variables["params"])))
        self._build()

    # ------------------------------------------------------------------ compiled functions
    def _build(self):
        model = self.model

        def fwd_rate(v, d, k, dither, pure_bn):
            rngs = {"dither": k} if dither else {}
            (pred, rate), upd = model.apply(v, d, pure_bn, "batch", method="call_with_rate",
                                            mutable=["batch_stats"], rngs=rngs)
            return (pred, rate), upd["batch_stats"]

        def loss_one(pred, d, lab):
            gt, mask = gt_and_mask(d, lab)
            return jnp.mean((pred - gt) ** 2, where=mask[:, None])

        def step(variables, opt_state, ema, data, label, key, dither, pure_bn, do_ema):
            others = {k: a for k, a in variables.items() if k != "params"}
            keys = jax.random.split(key, label.shape[0])

            def loss_fn(p):
                v = {"params": p, **others}
                (pred, rate), new_bs = jax.vmap(lambda d, k: fwd_rate(v, d, k, dither, pure_bn),
                                                axis_name="batch")(data, keys)
                mse = jnp.mean(jax.vmap(loss_one)(pred, data, label))
                r = jnp.mean(rate)
                return mse + self.rate_lambda * jax.nn.relu(r - self.rate_target), (mse, r, new_bs)

            (_, (mse, r, new_bs)), g = jax.value_and_grad(loss_fn, has_aux=True)(variables["params"])
            upd, opt_state = self.optimizer.update(g, opt_state, variables["params"])
            p = optax.apply_updates(variables["params"], upd)
            bs = tree.tree_map(lambda a: jnp.mean(a, axis=0), new_bs)
            if do_ema:
                dk = self.ema_decay ** self.ema_every
                ema = tree.tree_map(lambda e, q: dk * e + (1.0 - dk) * q, ema, p)
            return {"params": p, "batch_stats": bs}, opt_state, ema, mse, r, optax.global_norm(g)

        self._step = jax.jit(step, static_argnames=("dither", "pure_bn", "do_ema"))

        def loss_eval(v, data, label):            # per-prompt loss, running statistics (inference mode)
            pred = jax.vmap(lambda d: model.apply(v, d))(data)
            return jax.vmap(loss_one)(pred, data, label)

        self._loss = jax.jit(loss_eval)
        self._pred = jax.jit(jax.vmap(lambda v, d: model.apply(v, d, method="predict"), in_axes=(None, 0)))
        self._pred_stats = jax.jit(jax.vmap(lambda v, d: model.apply(v, d, method="predict_with_stats"),
                                            in_axes=(None, 0)))

        def batch_stats_flat(v, data):             # pooled batch statistics of every BN layer (no random phase)
            fl = traverse_util.flatten_dict(v["batch_stats"])
            v0 = {**v, "batch_stats": traverse_util.unflatten_dict(
                {k: (jnp.zeros_like(a) if _is_stat(k) else a) for k, a in fl.items()})}
            _, nb = jax.vmap(lambda d: fwd_rate(v0, d, None, False, False), axis_name="batch")(data)
            nb = traverse_util.flatten_dict(tree.tree_map(lambda a: jnp.mean(a, axis=0), nb))
            return {k: a / (1.0 - BN_MOMENTUM) for k, a in nb.items() if _is_stat(k)}

        self._bstats = jax.jit(batch_stats_flat)

    # ------------------------------------------------------------------ schedule
    def ptbn_mix_at(self, step):
        return float(max(0.0, 1.0 - step / max(self.ptbn_frac * self.num_steps, 1.0)))

    def _with_mix(self, v, mix):
        bs = unfreeze(v["batch_stats"])
        bs["qif_backbone"]["ptbn_mix"] = jnp.asarray(mix, jnp.float32)
        return {**v, "batch_stats": bs}

    # ------------------------------------------------------------------ their Runner interface
    def iter(self, data, label):
        mix = self.ptbn_mix_at(self.train_step)
        self.variables = self._with_mix(self.variables, mix)
        dither = bool(self.dither and self.train_step < self.dither_stop * self.num_steps)
        self.key, k = jax.random.split(self.key)
        self.variables, self.opt_state, self.ema, mse, rate, gnorm = self._step(
            self.variables, self.opt_state, self.ema, data, label, k, dither=dither, pure_bn=(mix == 0.0),
            do_ema=(self.ema_decay > 0 and self.train_step % self.ema_every == 0))
        self.train_step += 1
        return mse, rate, gnorm

    def get_loss(self, data, label, variables=None):
        return np.array(self._loss(variables or self.variables, data, label))

    def get_pred(self, data, variables=None):
        return np.array(self._pred(variables or self.variables, data))

    def get_pred_stats(self, data, variables=None):
        pred, st = self._pred_stats(variables or self.variables, data)
        return np.array(pred), {k: np.array(a) for k, a in st.items()}

    def get_error(self, data, label, variables=None, return_pred=False):
        """Their get_error: mean over question points of |pred - label| (2-norm over the value dimension)."""
        pred = self.get_pred(data, variables)
        err = np.linalg.norm(pred - label[:, 0], axis=-1)
        err = np.mean(err, where=data.quest_qoi_mask[:, 0], axis=-1)
        return (err, pred) if return_pred else err

    # ------------------------------------------------------------------ inference variables
    def recalibrated(self, params, batches):
        """Precise BN: running statistics := mean of the pooled batch statistics over training batches."""
        v = {"params": params, "batch_stats": self.variables["batch_stats"]}
        acc, n = None, 0
        for data, _ in batches:
            st = self._bstats(v, data)
            acc = st if acc is None else {k: acc[k] + st[k] for k in acc}
            n += 1
        fl = traverse_util.flatten_dict(unfreeze(v["batch_stats"]))
        fl.update({k: a / n for k, a in acc.items()})
        return {"params": params, "batch_stats": traverse_util.unflatten_dict(fl)}

    # ------------------------------------------------------------------ checkpoints
    def state(self):
        return jax.device_get({"step": self.train_step, "variables": self.variables, "opt_state": self.opt_state,
                               "ema": self.ema, "key": self.key})

    def save(self, path):
        with open(path + ".tmp", "wb") as f:          # atomic: a job killed mid-write keeps the previous file
            pickle.dump(self.state(), f)
        os.replace(path + ".tmp", path)

    def restore(self, path):
        with open(path, "rb") as f:
            s = pickle.load(f)
        self.train_step, self.variables, self.opt_state = s["step"], s["variables"], s["opt_state"]
        self.ema, self.key = s["ema"], s["key"]
        return s["step"]


# ----------------------------------------------------------------------------- ICON-linear (ANN control)
class PlaceKernel2(nn.Module):
    """Continuous place features for one or more coordinates (ICON-linear's kernel, as in qificon_ext.train.PlaceKernel,
    with one learned shift per head and coordinate)."""
    n_heads: int
    pos_p: int

    @nn.compact
    def __call__(self, pos, dtype):
        from qificon_ext.backbone import POS_GAIN_INIT, POS_SIGMA_MAX, POS_SIGMA_MIN, place_features
        H, P = self.n_heads, self.pos_p
        C = pos.shape[1] if pos.ndim == 2 else 1
        centers = (jnp.arange(P, dtype=dtype) + 0.5) / P
        log_sig0 = jnp.linspace(np.log(POS_SIGMA_MIN), np.log(POS_SIGMA_MAX), H)
        sigma = jnp.exp(self.param("pos_log_sigma", lambda _k, _s: log_sig0.astype(jnp.float32), (H,))).astype(dtype)
        shift = self.param("pos_shift", nn.initializers.zeros, (H,) if C == 1 else (H, C))
        log_gain = self.param("pos_log_gain", nn.initializers.constant(np.log(POS_GAIN_INIT)), (H,))
        peak = P * sigma * np.sqrt(np.pi) * C
        amp = jnp.sqrt(jnp.exp(log_gain).astype(dtype) / peak)[None, :, None]
        return (amp * place_features(pos, centers, sigma, shift.astype(dtype)),
                amp * place_features(pos, centers, sigma, jnp.zeros_like(shift, dtype=dtype)))


class ICONLinearIcon19(nn.Module):
    """ICON-linear in the ICON-19 pipeline: ICON's post-LN transformer (GELU MLP) with row-normalised linear attention
    (elu+1 features) plus continuous place features, under the same mask; an ANN control (no spikes)."""
    config: dict
    index_train: np.ndarray
    out_mask_train: np.ndarray

    def setup(self):
        import qificon_ext.train as ext
        ext.PlaceKernel = PlaceKernel2                     # two-coordinate place kernel inside LinearAttnTransformer
        tc = self.config["transformer"]
        self.pre_projection = nn.Dense(tc["model_dim"], name="pre_projection")
        self.func_pos_embedding = nn.Embed(self.config["demo_max_num"] * 3, tc["model_dim"], name="func_pos_embedding")
        self.transformer = ext.LinearAttnTransformer(**{k: tc[k] for k in TRANSFORMER_KEYS}, name="transformer")
        self.post_projection = nn.Dense(self.config["out_dim"], name="post_projection")

    def basic_forward(self, data, mode, shot_num_min, index_pos):
        from qificon_ext.backbone import static_run_layout
        bools = mu.build_bool_sequence(len(data.demo_cond_k), mode=mode, shot_num_min=shot_num_min)
        seq = mu.build_data_sequence(data, *bools)
        key_valid = mu.build_data_mask(data, *bools).astype(seq.dtype)
        pos = seq[:, 1:3]
        h = self.pre_projection(seq) + self.func_pos_embedding(jnp.asarray(index_pos))
        h = self.transformer(h, static_run_layout(index_pos), pos, key_valid)
        return self.post_projection(h)

    def __call__(self, data):
        return self.basic_forward(data, "train", 1, self.index_train)[self.out_mask_train]

    def predict(self, data):
        ip = index_pos_np(tree.tree_map(lambda x: x.shape, data), self.config, "test", 0)
        return self.basic_forward(data, "test", 0, ip)[-data.quest_qoi_mask.shape[-1]:, :]


class ICONLinearRunner(QIFICONRunner):
    """QIFICONRunner's interface for an ANN without batch statistics, random phases or rate penalty."""

    def __init__(self, seed, data, model_config, optimizer, num_steps, ema_decay=0.9995, ema_every=10, **_):
        self.config = freeze(model_config)
        sample = tree.tree_map(lambda x: x[0], data)
        shape = tree.tree_map(lambda x: x.shape, sample)
        _, _, out_mask = build_matrices_from_data_shape(shape, self.config, True, mode="train", caption_len=0,
                                                        shot_num_min=1)
        self.model = ICONLinearIcon19(self.config, index_pos_np(shape, self.config, "train", 1), np.asarray(out_mask))
        key, k_init = jax.random.split(jax.random.PRNGKey(seed))
        self.key = key
        self.variables = {"params": unfreeze(self.model.init({"params": k_init}, sample))["params"]}
        self.ema = self.variables["params"]
        self.optimizer, self.opt_state = optimizer, optimizer.init(self.variables["params"])
        self.num_steps, self.ema_decay, self.ema_every = num_steps, ema_decay, ema_every
        self.train_step = 0
        self.n_params = int(sum(x.size for x in tree.tree_leaves(self.variables["params"])))
        model = self.model

        def loss_one(pred, d, lab):
            gt, mask = gt_and_mask(d, lab)
            return jnp.mean((pred - gt) ** 2, where=mask[:, None])

        def step(variables, opt_state, ema, data, label, do_ema):
            def loss_fn(p):
                pred = jax.vmap(lambda d: model.apply({"params": p}, d))(data)
                return jnp.mean(jax.vmap(loss_one)(pred, data, label))
            mse, g = jax.value_and_grad(loss_fn)(variables["params"])
            upd, opt_state = self.optimizer.update(g, opt_state, variables["params"])
            p = optax.apply_updates(variables["params"], upd)
            if do_ema:
                dk = self.ema_decay ** self.ema_every
                ema = tree.tree_map(lambda e, q: dk * e + (1.0 - dk) * q, ema, p)
            return {"params": p}, opt_state, ema, mse, optax.global_norm(g)

        self._lstep = jax.jit(step, static_argnames=("do_ema",))
        self._loss = jax.jit(lambda v, d, l: jax.vmap(loss_one)(jax.vmap(lambda x: model.apply(v, x))(d), d, l))
        self._pred = jax.jit(jax.vmap(lambda v, d: model.apply(v, d, method="predict"), in_axes=(None, 0)))

    def ptbn_mix_at(self, step):
        return 0.0

    def iter(self, data, label):
        self.variables, self.opt_state, self.ema, mse, gnorm = self._lstep(
            self.variables, self.opt_state, self.ema, data, label,
            do_ema=(self.ema_decay > 0 and self.train_step % self.ema_every == 0))
        self.train_step += 1
        return mse, np.nan, gnorm

    def get_pred_stats(self, data, variables=None):
        pred = self.get_pred(data, variables)
        z = np.zeros(pred.shape[0])
        return pred, {k: z for k in ("mean_rate", "synaptic_sops_total", "attn_acs_total", "analog_macs_total",
                                     "neuron_ops_total", "n_neurons_total")}

    def recalibrated(self, params, batches):
        return {"params": params}
