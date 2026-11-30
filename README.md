# IFICON: spike-driven in-context operator learning

Code to train and evaluate **IFICON**, the main model of the paper
*IFICON: Spike-driven in-context operator learning with graded spike-count neurons*
(S. Thirunavukkarasu, E. C. Cyr, G. E. Karniadakis; preprint submitted to Elsevier).

IFICON is a spike-driven in-context operator network:
- **Integer spike counts.** Every backbone synapse receives only integer spike counts from graded integrate-and-fire (IF) neurons.
- **Attention.** Division-free linear attention under ICON's prompt mask, with a spiking place-cell kernel, mask-block gains and own-pair heads.
- **Normalisation.** Folds into the neurons' thresholds.
- **One set of weights.** A single network (4,795,185 parameters) learns all 19 problem types of ICON (Yang et al.): ordinary and partial differential equations and mean-field control. It infers each operator from a few input–output demos.

This repository contains only what is needed to reproduce the paper's main configuration (IFICON with the IF count,
three seeds). Data, prompts, loss, optimiser, schedule and evaluation come from ICON's own code at a pinned commit; only
the model is ours.

## Results to expect
Mean relative error over the 19 problem types (9,500 test prompts), raw final weights, three seeds
(per seed in [`results/`](results/README.md)):

| | 1 demo | 2 | 3 | 4 | 5 demos |
|---|---|---|---|---|---|
| IFICON, mean ± sd | 0.1270 ± 0.0005 | 0.0857 ± 0.0017 | 0.0738 ± 0.0022 | 0.0695 ± 0.0028 | 0.0680 ± 0.0024 |

Seed 1 (0.0653 with five demos) is the run analysed in the paper.

## Contents
```
setup_icon.sh                 fetch ICON's code (commit b994edd) and generate its 19-type dataset; check it against data/SHA256SUMS
requirements.txt              package versions used for the paper
configs/ificon.env            the exact QIFICON_* switches of the paper's IFICON run (sourced by the scripts)
scripts/train.sh              train one seed (10^6 steps), then BN recalibration and evaluation
scripts/evaluate.sh           ICON's analysis protocol for the raw and averaged final weights
scripts/train.sbatch          example Slurm job
icon19/train.py               training loop (ICON's DataProvider, optimiser, schedule, batch, loss)
icon19/evaluate.py            evaluation (every test prompt once, 1-5 demos, relative error per type, bootstrap intervals)
icon19/qificon_icon19.py      the IFICON model on ICON's token sequence and mask; runner with EMA and precise-BN recalibration
icon19/configs/model_qificon_paper_config.json   architecture: 6 layers, 8 heads of 32, width 256, MLP 1024
icon19/icon_code.py           puts ICON's icon-lm/ code on the import path
icon19/icon_lm_ref.py         ICON-LM behind the same interface (imported by train.py and evaluate.py)
icon19/bootstrap_ci.py        95% bootstrap intervals over test prompts
icon19/compat/sitecustomize.py  lets ICON's JAX-0.4.13 code import on JAX 0.4.30 (no change in behaviour)
src/qificon_ext/backbone.py   count neurons (IF/QIF/LIF), PTBN, spike-driven synapses, linear attention, place cells
src/qificon_ext/train.py      model switches read from the QIFICON_* environment
src/qificon/icon_utils.py     prompt and mask utilities
results/ificon_seed{1,2,3}/   the paper's run settings and per-type metrics for each seed
```
The packages are named `qificon` / `qificon_ext` for historical reasons: the code started from a QIF-neuron model. The
neuron is selected by `QIFICON_NEURON=if` in `configs/ificon.env`. Without that line the same files train IFICON-QIF,
the paper's QIF comparison.

## Reproduce
```bash
pip install -r requirements.txt            # Python 3.10, CUDA 12
bash setup_icon.sh                         # ICON code into vendor/, dataset into data/ (about 21 GB, a few hours)

bash scripts/train.sh runs/ificon_seed1 1  # about 21.5 h on one NVIDIA L40S; rerun the same command to resume
bash scripts/train.sh runs/ificon_seed2 2
bash scripts/train.sh runs/ificon_seed3 3
```
- **What `train.sh` does:** trains with ICON's recipe and the paper's settings: batch 24, 10^6 steps, peak learning rate 2e-4, AdamW with 10% warm-up and cosine decay. During training the network uses an LN→BN blend and random spike phases over the first 80% of steps, and keeps an EMA of the weights. After training it recalibrates BatchNorm on 200 batches and evaluates.
- **Results:** `runs/<name>/eval_final_raw/metrics.json` holds the paper's numbers.
- **Seed:** sets the initial weights, the spike phases and the batch stream; the data are fixed. GPU arithmetic and the tf.data pipeline are not deterministic, so a rerun of the same seed does not repeat the training trajectory bit for bit.
- **Evaluate an existing run:** `bash scripts/evaluate.sh runs/ificon_seed1`.
- **Other locations:** if ICON's code or the data live elsewhere, set `ICON_CODE` and `DATA` before running the scripts.
- **Short check run:** `EXTRA_ARGS="--stop_after 2000" bash scripts/train.sh runs/check 1` runs 2,000 steps. At step 0, seed 1 must log the paper run's test loss 0.5809 and 1-demo test error 0.5958 (the training-batch loss varies, because the batch stream is not deterministic).

## Credits
The data generation, prompt construction, masks, optimiser and analysis protocol are from ICON
(L. Yang, S. Liu, T. Meng, S. J. Osher, PNAS 2023; L. Yang, S. Liu, S. J. Osher, ICON-LM), fetched unmodified from
<https://github.com/LiuYangMage/in-context-operator-networks> at commit `b994edd`.

## License
MIT (see [LICENSE](LICENSE)). ICON's code, fetched by `setup_icon.sh`, keeps its own license.
