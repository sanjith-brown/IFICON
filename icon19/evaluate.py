"""Evaluate a trained QIFICON on the ICON-19 test set with the protocol of Yang et al.'s icon-lm/analysis/analysis.py
(task 'ind', test_lm_precise_config.json, 1-5 demos, no captions, every test prompt once, in file order).

Writes, under <run_dir>/eval_<tag>/:
  result_dict.pkl   their format (keys (type, 'pred'|'error', demo_num, -1), (type, 'ground_truth'|'mask'|...)),
                    so their plot_icon_lm/plot_utils.get_error_from_dict scores it; plus QIFICON's spike statistics
                    under (type, 'rate'|'sops'|'attn_acs'|'analog_macs'|'neuron_ops', demo_num, -1)
  metrics.json      per type and demo number: error and relative error (their calculate_error), spike statistics
  per_type.csv      the same as a table

usage: python evaluate.py --run_dir runs/icon19/qificon_lm --variables final_raw.pkl --data_dir runs/icon19/data
"""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import csv  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import icon_code  # noqa: E402
import tensorflow as tf  # noqa: E402

tf.config.set_visible_devices([], device_type="GPU")
import jax  # noqa: E402
import numpy as np  # noqa: E402
from absl import app, flags  # noqa: E402

import utils  # noqa: E402  (theirs)

sys.path.insert(0, os.path.join(icon_code.ICON_LM, "plot_icon_lm"))
from plot_utils import calculate_error  # noqa: E402  (theirs: relative error = mean|e| / mean|u| over a type)

_HERE = os.path.dirname(os.path.abspath(__file__))
FLAGS = flags.FLAGS
flags.DEFINE_string("run_dir", None, "training run folder")
flags.DEFINE_string("variables", "final_raw.pkl", "variables file in run_dir")
flags.DEFINE_string("tag", None, "output name (default: variables file stem)")
flags.DEFINE_string("data_dir", None, "folder with the test tfrecords")
flags.DEFINE_list("test_data_globs", ["test*"], "test file globs")
flags.DEFINE_string("test_config_filename", "test_lm_precise_config.json", "their analysis config")
flags.DEFINE_list("test_demo_num_list", [1, 2, 3, 4, 5], "demo numbers (their analysis.py default)")
flags.DEFINE_integer("batch_size", 100, "evaluation batch size")
flags.DEFINE_integer("seed", 1, "seed (their analysis.py: DataProvider seed = seed + 10)")
flags.DEFINE_integer("ann_ptq_bits", 0, "ANN only: post-training quantisation of every Dense layer, weights per output "
                     "channel and inputs per tensor (dynamic, symmetric) to this many bits; 0 = off")
flags.DEFINE_enum("ann_ptq_act", "tensor", ["tensor", "token", "none"], "activation scale: one per tensor, one per "
                  "token (row), or activations left in float (weights only)")
flags.DEFINE_boolean("ann_ptq_boundary", True, "also quantise the input embedding and output projection (IFICON keeps "
                     "them analog)")
flags.DEFINE_list("ann_ptq_only", [], "quantise only these layer groups (q,k,v,o,up,down,pre_projection,"
                  "post_projection); others stay float. Empty: all groups")
flags.DEFINE_list("ann_ptq_bits_by", [], "per-group bit widths, e.g. down=16,o=16 (others: --ann_ptq_bits)")
flags.DEFINE_float("ann_ptq_smooth", 0.0, "SmoothQuant migration strength alpha (0 = off): per input channel "
                   "s = max|x|^a / max|w|^(1-a), x/s and w*s quantised (scales from the prompt itself)")
flags.DEFINE_integer("ann_ptq_calib", 0, "static scales: calibrate the SmoothQuant scales (and, with --ann_ptq_act "
                     "tensor, the activation scale of every layer) once on this many training prompts (5 demos) and keep "
                     "them fixed at test time; 0 = dynamic scales from each prompt")
flags.DEFINE_float("ann_ptq_calib_q", 1.0, "fixed activation scale = largest per-prompt q-quantile of |x| over the "
                   "calibration prompts (1.0 = max; e.g. 0.9999 clips rare outliers)")
flags.DEFINE_list("calib_data_globs", ["train*"], "file globs of the calibration prompts (in --data_dir)")
flags.DEFINE_boolean("wrong_demos", False, "give each question the demos of another operator of the same type "
                     "(rolled by half the type's prompts in the batch): does the model use its demos?")
flags.DEFINE_integer("bootstrap", 2000, "bootstrap resamples of the test prompts per type (confidence intervals)")

STATS = (("rate", "mean_rate"), ("sops", "synaptic_sops_total"), ("attn_acs", "attn_acs_total"),
         ("analog_macs", "analog_macs_total"), ("neuron_ops", "neuron_ops_total"))


def type_key(eqn):
    """Their get_key for task 'ind': the first four underscore-separated parts of the equation name."""
    eqn = eqn.numpy().decode("utf-8") if hasattr(eqn, "numpy") else (eqn.decode() if isinstance(eqn, bytes) else eqn)
    return "_".join(eqn.split("_")[:4])


def fake_quant(x, bits, axis=None, absmax=None):
    """Symmetric uniform quantisation to signed `bits` (scale = max|x| over `axis`, or the fixed `absmax`), returned
    dequantised. Values beyond a fixed `absmax` are clipped."""
    import jax.numpy as jnp
    q = 2 ** (bits - 1) - 1
    m = jnp.max(jnp.abs(x), axis=axis, keepdims=axis is not None) if absmax is None else jnp.asarray(absmax)
    s = jnp.where(m > 0, m / q, 1.0)
    return jnp.clip(jnp.round(x / s), -q, q) * s


def ptq_interceptor(bits, act="tensor", boundary=True, only=(), bits_by=None, smooth=0.0, calib=None, record=None,
                    calib_q=1.0):
    """flax method interceptor: W{bits}A{bits} for every nn.Dense call (kernel per output channel, input per tensor).
    calib: {layer path: {"sx": per-input-channel max|x|, "amax": max|x/s|}} fixed scales from calibration prompts.
    record: (dict, pass) to collect those statistics eagerly (pass 1: sx; pass 2: amax with the pass-1 scales)."""
    import flax.linen as nn
    import numpy as onp

    def icpt(next_fun, args, kwargs, context):
        mod = context.module
        if not isinstance(mod, nn.Dense) or context.method_name != "__call__":
            return next_fun(*args, **kwargs)
        if not boundary and mod.name in ("pre_projection", "post_projection"):
            return next_fun(*args, **kwargs)
        group = mod.name if mod.name.endswith("projection") else mod.name.split("_")[0]
        if only and group not in only:
            return next_fun(*args, **kwargs)
        b = int((bits_by or {}).get(group, bits))
        x, w = args[0], mod.variables["params"]["kernel"]
        key = "/".join(mod.scope.path)
        import jax.numpy as jnp
        ax = tuple(range(x.ndim - 1))
        if record is not None and record[1] == 1:
            st = record[0].setdefault(key, {})
            m = onp.max(onp.abs(onp.asarray(x)), axis=ax)
            st["sx"] = m if "sx" not in st else onp.maximum(st["sx"], m)
        sx = jnp.max(jnp.abs(x), axis=ax) if calib is None else jnp.asarray(calib[key]["sx"])
        if smooth > 0:
            sw = jnp.max(jnp.abs(w), axis=1)
            sc = jnp.where((sx > 0) & (sw > 0), sx ** smooth / jnp.maximum(sw, 1e-8) ** (1 - smooth), 1.0)
            x, w = x / sc, w * sc[:, None]
        if record is not None and record[1] == 2:
            st = record[0][key]
            ax_ = onp.abs(onp.asarray(x)).ravel()
            qv = float(onp.max(ax_)) if calib_q >= 1.0 else float(onp.quantile(ax_, calib_q))
            st["amax"] = max(st.get("amax", 0.0), qv)
        if record is not None:
            return next_fun(*args, **kwargs)
        if calib is not None and act == "tensor":
            x = fake_quant(x, b, absmax=calib[key]["amax"])
        else:
            x = x if act == "none" else fake_quant(x, b, axis=-1 if act == "token" else None)
        k = fake_quant(w, b, axis=0)
        y = x @ k
        if mod.use_bias:
            y = y + mod.variables["params"]["bias"]
        return y
    return icpt


def roll_demos(data, keys):
    """Within each problem type of the batch, give prompt i the demos of prompt i + n/2 (another operator)."""
    keys = np.asarray(keys)
    idx = np.arange(len(keys))
    for k in np.unique(keys):
        g = idx[keys == k]
        idx[g] = np.roll(g, len(g) // 2)
    return data._replace(**{f: np.asarray(getattr(data, f))[idx] for f in data._fields if f.startswith("demo_")})


def add(d, k, v):
    d.setdefault(k, []).append(v)


def main(_):
    from dataloader import DataProvider, split_data
    from qificon_icon19 import ICONLinearRunner, QIFICONRunner
    from icon_lm_ref import ICONLMRunner

    run_dir = os.path.abspath(FLAGS.run_dir)
    meta = json.load(open(os.path.join(run_dir, "run_config.json")))
    tag = FLAGS.tag or os.path.splitext(FLAGS.variables)[0]
    out = os.path.join(run_dir, f"eval_{tag}")
    os.makedirs(out, exist_ok=True)
    cfg = utils.load_json(os.path.join(icon_code.CONFIG_DATA, FLAGS.test_config_filename))
    cfg["load_list"] = []
    files = [f"{FLAGS.data_dir}/{g}" for g in FLAGS.test_data_globs]
    test = DataProvider(seed=FLAGS.seed + 10, config=cfg, file_names=files, batch_size=FLAGS.batch_size,
                        shuffle_buffer_size=10, deterministic=True, drop_remainder=False, shuffle_dataset=False,
                        num_epochs=1, real_time=True, name="analysis", num_devices=0)
    eqn, cap, data, label = test.get_next_data(caption_max_len=0)
    Runner = {"icon_lm": ICONLMRunner, "icon_linear": ICONLinearRunner}.get(meta.get("model"), QIFICONRunner)
    runner = Runner(FLAGS.seed, data, meta["model_config"], utils.get_scheduled_adamw(1e-4, 0, 1, 2, 1, 0), 1)
    with open(os.path.join(run_dir, FLAGS.variables), "rb") as f:
        v = pickle.load(f)
    v = v.get("variables", v)
    if Runner is ICONLMRunner:
        runner.set_params(v["params"])
        v = None                                    # their runner holds its parameters
    else:
        v = jax.device_put({k: v[k] for k in ("params", "batch_stats") if k in v})
    if FLAGS.ann_ptq_bits:
        import flax.linen as nn
        assert Runner is ICONLinearRunner, "--ann_ptq_bits is for the ANN control"
        pargs = (FLAGS.ann_ptq_bits, FLAGS.ann_ptq_act, FLAGS.ann_ptq_boundary, tuple(FLAGS.ann_ptq_only),
                 dict(kv.split("=") for kv in FLAGS.ann_ptq_bits_by), FLAGS.ann_ptq_smooth)
        calib = None
        if FLAGS.ann_ptq_calib:
            # fixed scales: max statistics over N training prompts with 5 demos, collected eagerly in two passes
            ccfg = dict(cfg)
            cal = DataProvider(seed=FLAGS.seed + 20, config=ccfg,
                               file_names=[f"{FLAGS.data_dir}/{g}" for g in FLAGS.calib_data_globs],
                               batch_size=FLAGS.ann_ptq_calib, shuffle_buffer_size=1000, deterministic=True,
                               drop_remainder=False, shuffle_dataset=True, num_epochs=1, real_time=True,
                               name="calib", num_devices=0)
            _, ccap, cdata, _ = cal.get_next_data(caption_max_len=0)
            cdn = [dn for n, _, _, dn in split_data(ccap, cdata, [5])][0]
            stats = {}
            for ps in (1, 2):
                icpt_r = ptq_interceptor(*pargs, calib=stats if ps == 2 else None, record=(stats, ps),
                                         calib_q=FLAGS.ann_ptq_calib_q)
                for i in range(FLAGS.ann_ptq_calib):
                    di = jax.tree_util.tree_map(lambda a: np.asarray(a)[i], cdn)
                    with nn.intercept_methods(icpt_r):
                        runner.model.apply(v, di, method="predict")
            calib = stats
            with open(os.path.join(out, "calib_scales.pkl"), "wb") as f:
                pickle.dump(calib, f)
            print(f"calibrated {len(calib)} layers on {FLAGS.ann_ptq_calib} training prompts", flush=True)
        model, icpt = runner.model, ptq_interceptor(*pargs, calib=calib)

        def pred_q(vv, d):
            with nn.intercept_methods(icpt):
                return model.apply(vv, d, method="predict")
        runner._pred = jax.jit(jax.vmap(pred_q, in_axes=(None, 0)))
    demos = [int(i) for i in FLAGS.test_demo_num_list]
    rd, n_items, t0 = {}, 0, time.time()
    while True:
        for i in range(label.shape[0]):
            k = type_key(eqn[i])
            add(rd, (k, "ground_truth"), label[i, 0])
            add(rd, (k, "mask"), data.quest_qoi_mask[i, 0])
            add(rd, (k, "cond_k"), data.quest_cond_k[i, 0])
            add(rd, (k, "cond_v"), data.quest_cond_v[i, 0])
            add(rd, (k, "cond_mask"), data.quest_cond_mask[i, 0])
            add(rd, (k, "qoi_k"), data.quest_qoi_k[i, 0])
            add(rd, (k, "equation"), eqn[i].numpy() if hasattr(eqn[i], "numpy") else eqn[i])
        if FLAGS.wrong_demos:
            data = roll_demos(data, [type_key(e) for e in eqn])
        for n, _, _, dn in split_data(cap, data, demos):
            pred, st = runner.get_pred_stats(dn, v)
            err = np.mean(np.linalg.norm(pred - label[:, 0], axis=-1), where=dn.quest_qoi_mask[:, 0], axis=-1)
            for i in range(label.shape[0]):
                k = type_key(eqn[i])
                add(rd, (k, "error", n, -1), err[i])
                add(rd, (k, "pred", n, -1), pred[i])
                for name, src in STATS:
                    add(rd, (k, name, n, -1), st[src][i])
        n_items += label.shape[0]
        try:
            eqn, cap, data, label = test.get_next_data(caption_max_len=0)
        except StopIteration:
            break
    rd = {k: np.array(a) for k, a in rd.items()}
    with open(os.path.join(out, "result_dict.pkl"), "wb") as f:
        pickle.dump(rd, f)

    types = sorted({k[0] for k in rd})
    metrics = {"variables": FLAGS.variables, "n_params": meta["n_params"], "n_test_prompts": n_items,
               "test_config": FLAGS.test_config_filename, "eval_seconds": time.time() - t0, "per_type": {}}
    rows = []
    for t in types:
        metrics["per_type"][t] = {}
        for n in demos:
            e, rel = calculate_error(rd[(t, "pred", n, -1)], rd[(t, "ground_truth")], rd[(t, "mask")])
            m = {"n": int(len(rd[(t, "ground_truth")])), "error": float(e), "relative_error": float(rel)}
            m.update({name: float(np.mean(rd[(t, name, n, -1)])) for name, _ in STATS})
            metrics["per_type"][t][str(n)] = m
            rows.append([t, n] + [m[c] for c in ("n", "error", "relative_error", "rate", "sops", "attn_acs",
                                                  "analog_macs", "neuron_ops")])
    from bootstrap_ci import bootstrap
    metrics["bootstrap"] = bootstrap(rd, FLAGS.bootstrap)
    metrics["mean_over_types"] = {str(n): float(np.mean([metrics["per_type"][t][str(n)]["relative_error"]
                                                        for t in types])) for n in demos}
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    with open(os.path.join(out, "per_type.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["type", "demos", "n", "error", "relative_error", "rate", "sops", "attn_acs", "analog_macs",
                    "neuron_ops"])
        w.writerows(rows)
    print(f"{len(types)} types, {n_items} prompts; mean relative error over types:",
          {n: round(x, 4) for n, x in metrics["mean_over_types"].items()}, flush=True)
    print("EVAL_DONE", out, flush=True)


if __name__ == "__main__":
    flags.mark_flags_as_required(["run_dir", "data_dir"])
    app.run(main)
