"""ICON-LM reference: Yang et al.'s Runner_lm (runner_jax.py) and model (models_lm.py), unchanged, behind the interface
of QIFICONRunner, so that train.py and evaluate.py run the ANN reference through the same data, logging and test code.
Their runner works with a device axis; this wrapper adds it (one device)."""
import os
import pickle

import jax
import jax.tree_util as tree
import numpy as np

import icon_code  # noqa: F401
from runner_jax import Runner_lm

ATTN = os.environ.get("ICONLM_ATTN", "vanilla")      # "hyperbolic": HNO's hyperbolic-distance attention (hno_attention.py)
if ATTN == "hyperbolic":
    import transformer_flax
    from hno_attention import hyperbolic_attention
    transformer_flax.attn_fn_dict["hyperbolic"] = hyperbolic_attention


def _dev(x):
    return tree.tree_map(lambda a: a[None], x)


class ICONLMRunner:
    def __init__(self, seed, data, model_config, optimizer, *_, **__):
        cfg = dict(model_config)
        cfg["caption_len"] = 0                     # run.py with loss_mode nocap
        cfg["transformer"] = dict(cfg["transformer"], attention_fn=ATTN)
        self.r = Runner_lm(seed=seed, model="icon_lm", data=_dev(data), model_config=cfg, optimizer=optimizer,
                           trainable_mode="all", loss_mode=["nocap"], devices=jax.devices()[:1], print_model=False)
        self.n_params = int(sum(x.size for x in tree.tree_leaves(jax.tree_util.tree_map(lambda a: a[0], self.r.params))))
        self.optimizer = optimizer

    @property
    def train_step(self):
        return self.r.train_step

    @property
    def variables(self):
        return self.r.params

    def ptbn_mix_at(self, step):
        return 0.0

    def iter(self, data, label):
        self.r.iter(_dev(data), _dev(label))
        return np.nan, np.nan, np.nan

    def get_loss(self, data, label, variables=None):
        return self.r.get_loss(_dev(data), _dev(label))[0]

    def get_pred(self, data, variables=None):
        if variables is not None:
            self.set_params(variables)
        return self.r.get_pred(_dev(data), with_caption=False)[0]

    def get_pred_stats(self, data, variables=None):
        pred = self.get_pred(data, variables)
        z = np.zeros(pred.shape[0])
        return pred, {k: z for k in ("mean_rate", "synaptic_sops_total", "attn_acs_total", "analog_macs_total",
                                     "neuron_ops_total", "n_neurons_total")}

    def get_error(self, data, label, variables=None, return_pred=False):
        pred = self.get_pred(data, variables)
        err = np.mean(np.linalg.norm(pred - label[:, 0], axis=-1), where=data.quest_qoi_mask[:, 0], axis=-1)
        return (err, pred) if return_pred else err

    def set_params(self, params):
        self.r.params = jax.device_put_replicated(params, self.r.devices)

    def state(self):
        one = lambda t: jax.device_get(tree.tree_map(lambda a: a[0], t))  # noqa: E731
        return {"step": self.r.train_step, "params": one(self.r.params), "opt_state": one(self.r.opt_state)}

    def save(self, path):
        with open(path + ".tmp", "wb") as f:
            pickle.dump(self.state(), f)
        os.replace(path + ".tmp", path)

    def restore(self, path):
        with open(path, "rb") as f:
            s = pickle.load(f)
        self.set_params(s["params"])
        self.r.opt_state = jax.device_put_replicated(s["opt_state"], self.r.devices)
        self.r.train_step = s["step"]
        return s["step"]
