"""Train QIFICON on the 19 ICON problem types (one model, all types mixed in every batch), in the pipeline of
Yang et al.'s icon-lm/run.py: their DataProvider, data configs, optimiser (get_scheduled_adamw), schedule, batch,
loss (next-function prediction, no captions) and logging cadence. Differences from run.py: the model
(QIFICONRunner), checkpoints with resume, a CSV log, and the final precise-BN recalibration QIFICON needs.

usage: python train.py --run_dir runs/icon19/qificon_lm --model_config_filename model_qificon_lm_config.json \
         --train_data_dirs runs/icon19/data --train_batch_size 24 --seed 1
"""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import icon_code  # noqa: E402,F401
import tensorflow as tf  # noqa: E402

tf.config.set_visible_devices([], device_type="GPU")
import jax  # noqa: E402
import jax.tree_util as tree  # noqa: E402
import numpy as np  # noqa: E402
from absl import app, flags  # noqa: E402

import utils  # noqa: E402  (theirs)

_HERE = os.path.dirname(os.path.abspath(__file__))
FLAGS = flags.FLAGS
flags.DEFINE_string("run_dir", None, "output folder: checkpoints, logs, final variables")
flags.DEFINE_integer("seed", 1, "random seed (their run.sh uses 1)")
flags.DEFINE_boolean("deterministic", False, "deterministic tf.data (run.sh: --nodeterministic)")
flags.DEFINE_list("train_data_dirs", [], "directories of training data")
flags.DEFINE_list("train_data_globs", ["train*"], "filename glob patterns of training data")
flags.DEFINE_list("test_data_globs", ["test*"], "filename glob patterns of test data")
flags.DEFINE_string("train_config_filename", "train_lm_config.json", "their data config (icon-lm/config_data)")
flags.DEFINE_string("test_config_filename", "test_lm_config.json", "their data config (icon-lm/config_data)")
flags.DEFINE_enum("model", "qificon", ["qificon", "icon_lm", "icon_linear"],
                  "qificon; their ICON-LM (ANN reference); or ICON-linear (ANN control with linear attention)")
flags.DEFINE_string("model_config_filename", "model_qificon_paper_config.json",
                    "model config: configs/ (qificon) or their icon-lm/config_model/ (icon_lm)")
flags.DEFINE_list("test_demo_num_list", [1, 3, 5], "demo numbers for the in-training test error")
flags.DEFINE_integer("train_batch_size", 24, "batch size (ICON-LM: 24, ICON: 32)")
flags.DEFINE_integer("train_shuffle_buffer_size", 1000, "shuffle buffer size")
flags.DEFINE_float("train_peak_lr", 1e-4, "peak learning rate")
flags.DEFINE_float("train_end_lr", 0.0, "final learning rate")
flags.DEFINE_integer("train_warmup_percent", 10, "warm-up percentage")
flags.DEFINE_integer("train_decay_percent", 100, "decay percentage")
flags.DEFINE_float("train_gnorm_clip", 1.0, "gradient global-norm clip")
flags.DEFINE_float("train_weight_decay", 1e-4, "weight decay")
flags.DEFINE_integer("epochs", 100, "epochs")
flags.DEFINE_integer("steps_per_epoch", 10000, "steps per epoch")
flags.DEFINE_integer("loss_freq", 1000, "steps between loss / test-error prints")
flags.DEFINE_integer("save_freq", 10000, "steps between checkpoints (latest.pkl, overwritten)")
flags.DEFINE_integer("keep_freq", 100000, "steps between kept checkpoints (ckpt/state_<step>.pkl)")
flags.DEFINE_integer("stop_after", 0, "stop this job after so many steps (0 = run to the end; for wall-time limits)")
flags.DEFINE_integer("recal_batches", 200, "training batches for the final precise-BN recalibration")
flags.DEFINE_float("ema_decay", float(os.environ.get("QIFICON_EMA", "0.9995")), "weight-average decay")
flags.DEFINE_integer("ema_every", int(os.environ.get("QIFICON_EMA_EVERY", "10")), "weight-average period")
flags.DEFINE_float("ptbn_frac", float(os.environ.get("QIFICON_PTBN_FRAC", "0.8")), "LN->BN blend over this fraction")
flags.DEFINE_float("dither_stop", float(os.environ.get("QIFICON_DITHER_STOP", "0.8")), "random-phase fraction")
flags.DEFINE_float("rate_lambda", float(os.environ.get("QIFICON_RATE_LAMBDA", "1e-4")), "rate penalty weight")
flags.DEFINE_float("rate_target", float(os.environ.get("QIFICON_RATE_TARGET", "0.10")), "rate penalty target")


def nocap(cfg):
    cfg = dict(cfg)
    cfg["load_list"] = []          # run.py with loss_mode nocap
    return cfg


def provider(DataProvider, seed, cfg, files, batch, deterministic, name):
    return DataProvider(seed=seed, config=cfg, file_names=files, batch_size=batch,
                        shuffle_buffer_size=FLAGS.train_shuffle_buffer_size, deterministic=deterministic,
                        real_time=True, name=name, num_devices=0)


def main(_):
    from dataloader import DataProvider, split_data   # theirs (after flags are parsed, as in run.py)
    from qificon_icon19 import ICONLinearRunner, QIFICONRunner
    from icon_lm_ref import ICONLMRunner

    utils.set_seed(FLAGS.seed)
    tf.random.set_seed(FLAGS.seed + 123456)
    run_dir = os.path.abspath(FLAGS.run_dir)
    ckpt_dir = os.path.join(run_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    total = FLAGS.epochs * FLAGS.steps_per_epoch
    warm = total * FLAGS.train_warmup_percent // 100
    decay = total * FLAGS.train_decay_percent // 100
    optimizer = utils.get_scheduled_adamw(FLAGS.train_peak_lr, FLAGS.train_end_lr, warm, decay,
                                          FLAGS.train_gnorm_clip, FLAGS.train_weight_decay)
    train_cfg = nocap(utils.load_json(os.path.join(icon_code.CONFIG_DATA, FLAGS.train_config_filename)))
    test_cfg = nocap(utils.load_json(os.path.join(icon_code.CONFIG_DATA, FLAGS.test_config_filename)))
    cfg_dir = icon_code.CONFIG_MODEL if FLAGS.model == "icon_lm" else os.path.join(_HERE, "configs")
    if FLAGS.model == "icon_lm" and os.path.exists(os.path.join(_HERE, "configs", FLAGS.model_config_filename)):
        cfg_dir = os.path.join(_HERE, "configs")             # local ICON-LM variants (e.g. head dimension 32)
    model_cfg = utils.load_json(os.path.join(cfg_dir, FLAGS.model_config_filename))
    train_files = [f"{d}/{g}" for d in FLAGS.train_data_dirs for g in FLAGS.train_data_globs]
    test_files = [f"{d}/{g}" for d in FLAGS.train_data_dirs for g in FLAGS.test_data_globs]

    latest = os.path.join(ckpt_dir, "latest.pkl")
    start = 0
    if os.path.exists(latest):
        with open(latest, "rb") as f:
            import pickle
            start = int(pickle.load(f)["step"])
    # On resume the training stream is re-seeded with the step (tf.data iterators cannot be checkpointed).
    train_data = provider(DataProvider, FLAGS.seed + 1 + start, train_cfg, train_files, FLAGS.train_batch_size,
                          FLAGS.deterministic, "train")
    test_train_cfg = provider(DataProvider, FLAGS.seed + 10, train_cfg, test_files, FLAGS.train_batch_size, True, "test")
    test_data = provider(DataProvider, FLAGS.seed + 10, test_cfg, test_files, FLAGS.train_batch_size, True, "test_full")

    _, _, data, label = train_data.get_next_data(caption_max_len=0)
    print("data shapes:", tree.tree_map(lambda x: x.shape, data), flush=True)
    Runner = {"qificon": QIFICONRunner, "icon_lm": ICONLMRunner, "icon_linear": ICONLinearRunner}[FLAGS.model]
    runner = Runner(FLAGS.seed, data, model_cfg, optimizer, total, ptbn_frac=FLAGS.ptbn_frac,
                           dither_stop=FLAGS.dither_stop, ema_decay=FLAGS.ema_decay, ema_every=FLAGS.ema_every,
                           rate_lambda=FLAGS.rate_lambda, rate_target=FLAGS.rate_target)
    if start:
        runner.restore(latest)
        print(f"resumed from {latest} at step {start}", flush=True)
    print(f"QIFICON parameters: {runner.n_params:,}", flush=True)
    meta = {"model": FLAGS.model, "n_params": runner.n_params, "model_config": model_cfg, "total_steps": total,
            "flags": {f.name: f.value for f in FLAGS.get_key_flags_for_module(sys.modules[__name__])},
        "qificon_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("QIFICON_")},
        "jax": jax.__version__, "device": str(jax.devices()[0]), "icon_commit": icon_code.ICON_COMMIT}
    with open(os.path.join(run_dir, "run_config.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)

    log_path = os.path.join(run_dir, "train_log.csv")
    new_log = not os.path.exists(log_path)
    logf = open(log_path, "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["step", "train_mse", "train_loss_eval", "test_loss_eval"] +
                     [f"test_err_demo{n}" for n in FLAGS.test_demo_num_list] +
                     ["rate", "gnorm", "ptbn_mix", "lr", "step_ms", "wall_s"])
    demo_list = [int(i) for i in FLAGS.test_demo_num_list]
    import optax
    lr_fn = optax.warmup_cosine_decay_schedule(0.0, FLAGS.train_peak_lr, warm, decay, FLAGS.train_end_lr)  # = theirs
    t_wall, t_last, n_last = time.time(), time.perf_counter(), 0
    stop = total if FLAGS.stop_after <= 0 else min(total, start + FLAGS.stop_after)
    mse = rate = gnorm = np.nan
    while runner.train_step <= stop:
        s = runner.train_step
        if s % FLAGS.save_freq == 0 and s > start:
            runner.save(latest)
            if s % FLAGS.keep_freq == 0:
                runner.save(os.path.join(ckpt_dir, f"state_{s}.pkl"))
        if s % FLAGS.loss_freq == 0 or s == stop:
            jax.block_until_ready(runner.variables)
            step_ms = 1000 * (time.perf_counter() - t_last) / max(s - n_last, 1)
            row = [s, float(mse)]
            for ds in (train_data, test_train_cfg):
                _, _, d, lab = ds.get_next_data(caption_max_len=0)
                row.append(float(np.mean(runner.get_loss(d, lab))))
            _, cap, d, lab = test_data.get_next_data(caption_max_len=0)
            for n, _, _, dn in split_data(cap, d, demo_list):
                row.append(float(np.mean(runner.get_error(dn, lab))))
            row += [float(rate), float(gnorm), runner.ptbn_mix_at(s), float(lr_fn(s)),
                    step_ms, time.time() - t_wall]
            log.writerow(row)
            logf.flush()
            print(" ".join(f"{h}={v:.4g}" if isinstance(v, float) else f"{h}={v}"
                           for h, v in zip(["step", "mse", "train", "test"] + [f"err{n}" for n in demo_list] +
                                           ["rate", "gnorm", "mix", "lr", "ms/step", "wall"], row)), flush=True)
            ms = jax.devices()[0].memory_stats() or {}
            if s % (10 * FLAGS.loss_freq) == 0 or s == stop:
                print(f"gpu peak memory {ms.get('peak_bytes_in_use', 0) / 2**30:.1f} GiB", flush=True)
            if not np.isfinite(row[2]):
                raise FloatingPointError(f"non-finite loss at step {s}")
            t_last, n_last = time.perf_counter(), s
        if s == stop:
            break
        _, _, data, label = train_data.get_next_data(caption_max_len=0)
        mse, rate, gnorm = runner.iter(data, label)

    runner.save(latest)
    if runner.train_step < total:
        print(f"STOPPED_AT {runner.train_step} (resume by running again)", flush=True)
        return
    import pickle
    if FLAGS.model == "icon_lm":                     # ANN reference: final weights as trained (no BN, no average)
        with open(os.path.join(run_dir, "final_raw.pkl"), "wb") as f:
            pickle.dump({"params": runner.state()["params"]}, f)
        open(os.path.join(run_dir, "TRAIN_DONE"), "w").write(f"{total}\n")
        print("TRAIN_DONE", flush=True)
        return
    # final: precise-BN recalibration of the running statistics for the raw and the averaged weights
    rec = provider(DataProvider, FLAGS.seed + 4242, train_cfg, train_files, FLAGS.train_batch_size, True, "recal")
    batches = [rec.get_next_data(caption_max_len=0)[2:] for _ in range(FLAGS.recal_batches)]
    import pickle
    for tag, p in (("raw", runner.variables["params"]), ("ema", runner.ema)):
        v = jax.device_get(runner.recalibrated(p, batches))
        with open(os.path.join(run_dir, f"final_{tag}.pkl"), "wb") as f:
            pickle.dump(v, f)
    with open(os.path.join(run_dir, "TRAIN_DONE"), "w") as f:
        f.write(f"{total}\n")
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    flags.mark_flag_as_required("run_dir")
    app.run(main)
