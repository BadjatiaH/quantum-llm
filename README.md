# quantum-llm

A research codebase for one question: **do small quantum circuits make frozen
language models learn better from little data, and if so, why?**

It puts a parameterised quantum circuit inside an open-source LLM in two ways,
trains only the small trainable part around it, and compares it, under one fair
protocol, with classical models chosen to rule out every non-quantum explanation.
Everything runs in exact simulation (PennyLane, or a built-in PyTorch simulator on the
GPU) and fits a 4 GB laptop GPU such as an RTX 2050.

- **Classification arm:** a frozen MiniLM encoder embeds a sentence; a *head*
  (compress → circuit → linear) predicts SST-2 sentiment.
- **Generative arm:** a frozen SmolLM2-135M; an *adapter* after its last block runs the
  circuit on every token's hidden state, and the model keeps generating text.

Nothing here claims a speed-up. At 8 qubits the circuit is exactly simulable; the
question is whether its *inductive bias* helps, and whether a classical model with
the same function class does just as well.

---

## Contents

1. [Research questions](#research-questions)
2. [How the model works](#how-the-model-works)
3. [Quickstart](#quickstart)
4. [Running the study](#running-the-study)
5. [How the comparison is kept fair](#how-the-comparison-is-kept-fair)
6. [Models](#models)
7. [Reading the results](#reading-the-results)
8. [Circuits and simulators](#circuits-and-simulators)
9. [Configuration reference](#configuration-reference)
10. [Code map](#code-map)
11. [Limitations and open issues](#limitations-and-open-issues)

---

## Research questions

**RQ1: does a quantum head beat a classical model that can represent exactly the same
functions, on text, with little data?**
A circuit that encodes each input with K rotations outputs a Fourier series in those
inputs. `fourier_head` fits *every* term of that series with free coefficients, so it
can represent anything the circuit can. To our knowledge, industry results compare
quantum heads with logistic regression and SVCs (IonQ), and this control has not been
run for LLM heads on text. Either outcome is reportable: beating the surrogate is an
inductive-bias result; a null result puts industry claims in context.

**RQ2: if the quantum head wins at low data, is that just regularisation or having few
parameters?**
Caro et al. (2022) bound a circuit's generalisation gap by roughly
√(T log T / N) for T trainable gates, and our circuit has 32 parameters (28 of which the
outputs depend on, see below) against `fourier_head`'s 52 k. So the same function class is
given the same advantages classically: L2, a spectral penalty toward simple low-frequency
terms, a low-rank head, and a factorised model with the circuit's parameter budget
(`fourier_cp_head@fourier_rank=match`: 32 parameters; plain `fourier_cp_head` tunes its
rank). If the quantum gain disappears against these, it was regularisation, not "quantum".

Not every circuit weight counts. A Z rotation in the last layer, followed only by gates that
commute with Z (CZ, or CNOTs) and the ⟨Z⟩ readout, cannot change any output: it never
receives a gradient. Every library circuit has some: the default QuFeX has 4 of its 32
(28 effective); QB-Net, strongly-entangling and re-uploading circuits have one per qubit
(40 of 48 at 8 qubits, 2 layers). Reports show both counts. The Caro scale and the
parameter-matched models (`mlp_matched_head`, `fourier_rank: match`) use the effective count.

Both questions are asked for both arms: stages 1–5 (classification) and 6–8 (generative).

## How the model works

```
                      ┌──────────────── trainable ────────────────┐
text ─► frozen LLM ─► h ─► compress ─► angles ─► MIXER ─► 8 outputs ─► output layer
         (MiniLM or      D → D/4 → 8    tanh·π    │
          SmolLM2)                                 ├─ quantum: 8-qubit circuit, ⟨Z_i⟩ per qubit
                                                   └─ or a classical stand-in (Fourier, MLP, …)
```

Every compared model shares the frozen LLM, the compressor and the output layer;
**only the mixer changes**. At a seed they also start from the same compressor and
output-layer weights, and train on the same batches in the same order. That is what lets
a comparison isolate the circuit.

The compressor ends with a LayerNorm over the 8 pre-angles (`angle_norm: layer`, the
default). It keeps them in tanh's working range, but it also fixes their mean and variance,
so the angles have 6 free directions, not 8 (4 qubits: 2; 2 qubits: only signs; 1 qubit:
none, with a warning). The circuit and its surrogates see the same angles, so RQ1 and RQ2
are unaffected. A comparison across widths is not: 4 qubits keep 2 of 4 directions, 8 keep
6 of 8. Stage 3 therefore also runs `angle_norm=none` (no LayerNorm) for the circuit and
its surrogate, to show whether the constraint matters.

| | classification arm | generative arm |
|---|---|---|
| frozen backbone | `all-MiniLM-L6-v2` (22 M, encoder) | `SmolLM2-135M` (decoder) |
| where the circuit sits | head on the mean-pooled sentence embedding | residual adapter after the last block, via a forward hook (any HF architecture) |
| circuit runs | once per sentence | once per token (B·T per step) |
| output layer | Linear(8 → classes) | expand 8 → D/4 → D, gate · (…) + hidden state |
| task / data | SST-2 sentiment, 16–1024 labelled training examples (mostly phrases; see Limitations) | WikiText-2 language modelling, 8–512 blocks of 128 tokens |
| score | accuracy | held-out loss (nats/token; perplexity = e^loss) |
| script | `train_classifier.py` | `train_lm.py` |
| closest prior work | IonQ, arXiv:2504.08732 | HyQuT, arXiv:2511.10653 |

LM adapters start with gate = 0, so at step 0 the model is *exactly* the base model
(tested), and generation works throughout. Backbones stay frozen and in eval mode;
classification embeddings are computed once and cached, so a sweep only trains heads.

## Quickstart

For the GPU, install a CUDA build of PyTorch first; pick your OS, pip and a CUDA version
your driver supports at https://pytorch.org/get-started/locally/. On Windows a plain
`pip install torch` (which `requirements.txt` would otherwise do) is CPU-only, and
everything then runs on the CPU. Each run and sweep prints the device it uses
(`device: cuda:0 (NVIDIA GeForce RTX 2050)`).

```bash
pip install -r requirements.txt
pytest -q                                                    # offline, ~2 min, no downloads
python train_classifier.py --config configs/smoke_test.yaml  # offline: tiny random backbone
python train_lm.py --config configs/smoke_lm.yaml            # offline: tiny random GPT-2
```

Single real runs (download models and data from Hugging Face):

```bash
python train_classifier.py --config configs/sst2_quantum_head.yaml
python train_classifier.py --config configs/sst2_quantum_head.yaml --set model=fourier_head
python train_lm.py --config configs/smollm_quantum_adapter.yaml
python train_lm.py --config configs/smollm_quantum_adapter.yaml --set model=bottleneck_adapter_lm
```

Any config key can be overridden with `--set key=value` (dotted keys work:
`--set dataset.name=imdb`). Each run prints its progress and writes a JSON result plus
the trained weights to `output_dir`.

## Running the study

`scripts/run_poc.sh <stage>` runs everything. Sweeps are resumable (`--resume`):
interrupt and rerun the same stage to continue. A finished run is run again when its recorded
tuning trials are not the current grid's (the grid changed since, e.g. by the restarts of the
smallest controls) or its config is not the current one (each row stores a fingerprint, the
`config` column, of every key but output paths, caching, batch sizes and `torch_device`), so a
CSV never mixes protocols; `--keep-stale` keeps such runs, e.g.
`SWEEP_ARGS=--keep-stale bash scripts/run_poc.sh 2`. `summarize.py` warns when the CSVs it
pools were run with different configs.

| stage | what it does | needs | writes |
|---|---|---|---|
| 0 | one run of each model at the largest size, then prints how long stages 2, 3, 5, 6 and 7 will take on this machine | – | `results/timing*.csv` |
| 1 | pilot: 1 seed, 2 sizes, no tuning; checks the whole pipeline | – | `results/pilot.md` |
| 2 | **RQ1**: every model × 6 sizes × 10 seeds, tuned | – | `results/main.md`, `.png` |
| 3 | mechanism: depth, circuit type, entanglement, width, init, angle normalisation (reported with stage 2's models once stage 2 has run) | – | `results/mechanism.md` |
| 4 | diagnostics on stage-2 runs + trainability scan | 2 | `results/diagnostics.json`, `results/grad_scan.*` |
| 5 | **RQ2**: regularised / parameter-matched surrogates | 2 | `results/rq2.md`, `results/rq2_gengap.png` |
| 6 | **LM-RQ1**: adapters in SmolLM2, 4 sizes × 5 seeds | – | `results/lm_main.md` |
| 7 | **LM-RQ2** | 6 | `results/lm_rq2.md`, `results/lm_rq2_gengap.png` |
| 8 | LM diagnostics: surrogate swapped into the LM | 6 | `results/lm_diagnostics.json` |

Suggested order: `0`, `1`, then `2 → 5 → 4`, then `6 → 7 → 8`; stage 3 any time.
Trim with environment variables (`SEEDS`, `NS`, `LM_SEEDS`, `LM_NS`; `CFG` / `LM_CFG` swap
the config, e.g. for another dataset; stages 4 and 8 then look for runs in that config's
`output_dir`, at its smallest, middle and largest sizes):

```bash
SEEDS="0 1 2" bash scripts/run_poc.sh 2
```

```bash
LM_SEEDS="0 1" LM_NS="8 128" bash scripts/run_poc.sh 6
```

An LM run costs roughly 100× a head run, which is why the LM stages use fewer seeds
and a smaller tuning grid. Check stage 0 before committing to a full sweep: it multiplies
each model's timed run by its number of runs and tuning trials, adding the time each run
spends loading the tokenizer, data and backbone (models it did not time, such as
`quantum_head@n_layers=4`, are given their base model's time and marked). Run nothing else
on the machine while stage 0 times the models. Stage 0 uses the same `NS`/`SEEDS`/`LM_*` variables, so run it with the values you
plan to use. The same estimate for any sweep, without running it:

```bash
python scripts/low_data_sweep.py --config configs/poc_sst2.yaml --tune lr=3e-4,1e-3,3e-3 \
  --models quantum_head fourier_head --n-train 16 64 256 --seeds 0 1 2 --out results/x.csv \
  --estimate results/timing.csv
```

On Windows, run the stages from Git Bash or WSL. The script runs `python` (or `python3`
when there is no `python`, as on a stock Ubuntu/WSL); `PYTHON=path/to/python` picks another
interpreter, e.g. the one of a venv that is not activated. Reports are written as UTF-8, and
consoles that cannot show Δ or ρ get a `?` instead of a crash. A CSV written by an
older version of the sweep is migrated to the current columns when you `--resume`.

The scripts behind the stages can be used directly:

| script | does |
|---|---|
| `scripts/low_data_sweep.py` | every model × `--n-train` × `--seeds` → one CSV row each; `--tune` / `--tune-model` grids chosen on validation (`--tune-model name:key=a,b` for every variant of a model, `name@key=v:key=a,b` for one variant); model variants as `name@key=value,…` (a key a variant sets is never tuned over); `--estimate timing.csv` prints the sweep's time without running it |
| `scripts/summarize.py` | CSV(s) → markdown report + plots (pass several CSVs to pool them) |
| `scripts/diagnose.py run` | analyses saved quantum runs (classification or LM, auto-detected; other runs are skipped) |
| `scripts/diagnose.py scan` | gradient variance vs qubits and layers (barren plateaus), no training; averaged over the effective parameters only |

## How the comparison is kept fair

- **Same training budget.** A fixed number of optimizer steps (`steps`) at every data
  size. Training by epochs would give n = 16 only 30 steps and n = 1024 1920, so
  small-n results would measure convergence speed, not learning from little data.
- **Same learning-rate rule.** `mixer_lr` applies to every mixer, quantum or classical;
  everything else uses `lr`. (Giving only the circuit a 10× rate can by itself look
  like a low-data quantum advantage.)
- **Same tuning.** `--tune` runs the same grid for every model and keeps, per model,
  size and seed, the setting with the best *validation* score. Regularisation strengths
  and ranks for the RQ2 models are tuned the same way (`--tune-model`).
- **Controls that can train.** The smallest classical controls, the 1-unit
  `mlp_matched_head` and the rank-1 `fourier_cp_head@fourier_rank=match`, fail to train
  from some initialisations (a dead hidden unit; a product of 8 factors that collapses to a
  constant): 6 and 5 of 48 in an offline check (synthetic task, 8 qubits, 500 steps),
  against 0 of 48 for `quantum_head`. Of the other heads checked (8 initialisations each:
  every stage-3 quantum variant, `mlp_head`, `compress_only_head`, rank-2 CP, rank-1
  low-rank) only rank-1 low-rank failed, once, and the study tunes its rank over 1–8. A
  control stuck at chance would hand the quantum head wins that say nothing about
  generalisation, so in the classification stages these two get three initialisations
  (`restart=0,1,2`), picked on validation like any hyperparameter; in the offline check,
  validation picked one that trained for each of the 11 failures. This favours the
  controls; the LM arm's controls trained from every initialisation and get none.
- **Selection never sees the test split.** Classification: 200 validation examples
  from SST-2 *train*, disjoint from the training subset; SST-2 *validation* (872,
  fixed across seeds) is the test set. LM: WikiText validation selects, WikiText test
  reports. Checkpoints are chosen on validation (early stopping; ties in accuracy go to
  the lower validation loss), and the reported score is the test score at that
  checkpoint (`sel_acc` / `sel_loss`).
- **Paired seeds.** A seed fixes the training subset and the order of its batches, so
  every model sees the same data in the same order at a given (size, seed); comparisons
  are per-seed differences. Subsets are nested
  across sizes: for a seed, the 16 examples are part of the 32, which are part of the 64.
  The validation set is drawn first, so for a seed it is the same at every size: along a
  learning curve only the training data changes.
- **Strongest opponent.** Headline tables compare against the *best* classical model at
  each size, picked on validation, with Holm correction over the table.

Caveat: 200 validation labels is more data than n = 16 itself, so this is an idealised
low-data setting. It is the same for every model, so it does not bias comparisons.

## Models

All names are registered in `models/__init__.py`. Each classification head
`xxx_head` has a generative twin `xxx_adapter_lm` with the same mixer, except
`linear_head`, whose LM counterpart is `bottleneck_adapter_lm`. A name fixes the
model's defining keys (`mixer`, `fourier_mode`, `adapter_type`, and `entangle` for the
`noent` models); a config that sets one of them differently gets a warning, since e.g.
`entangle: true` in a base config would quietly turn `quantum_noent_head` into `quantum_head`.

**The quantum models**

| name | mixer |
|---|---|
| `quantum_head` / `quantum_adapter_lm` | 8-qubit circuit (default QuFeX, 2 layers, 32 parameters, 28 effective) |
| `quantum_noent_head` / `quantum_noent_adapter_lm` | the same circuit with every two-qubit gate removed (product state) |

**Same-function-class surrogates (RQ1)**

| name | what it is |
|---|---|
| `fourier_head` | free coefficients on all (2K+1)^n = 6561 Fourier terms the circuit can produce |
| `fourier_sep_head` | per-qubit terms only, no cross-qubit products |

**Regularised / parameter-limited surrogates (RQ2)**, all in the same function class:

| name | constraint | tuned knob |
|---|---|---|
| `fourier_l2_head` | L2 penalty on the coefficients | `mixer_l2` |
| `fourier_spectral_head` | penalty ∝ (total frequency)² per term: favours simple functions | `fourier_spectral` |
| `fourier_lowrank_head` | coefficient matrix of rank r | `fourier_rank` |
| `fourier_cp_head` | CP-factorised; `fourier_rank: match` picks the rank closest to the circuit's effective parameters (rank 1 = 32 parameters for the default circuit) | `fourier_rank` |

**Practitioner baselines**

| name | what it is |
|---|---|
| `logreg_sk`, `svc_rbf_sk` | scikit-learn logistic regression / RBF-SVC on the full 384-d embedding, C chosen on validation (IonQ's comparisons) |
| `linear_head` | linear layer on the full embedding, trained like the heads |
| `bottleneck_adapter_lm` | standard (Houlsby) adapter D → D/4 → D, no squeeze to 8 numbers |

**Ablations**

| name | tests |
|---|---|
| `compress_only_head` | cos(angles), no mixer: is it the circuit or just the compression? |
| `mlp_head`, `mlp_matched_head` | small MLP (2n hidden units); hidden size matched to the circuit's effective parameters (1 unit for the default circuit, so the study gives it [three initialisations](#how-the-comparison-is-kept-fair)) |
| `linear_mixer_head` | cos(Linear(angles)) |

## Reading the results

`summarize.py` writes these sections, in this order:

| section | answers |
|---|---|
| Scores | mean ± std per model and size (LM: loss with perplexity, plus the base model); parameters as `total (circuit, effective)` |
| How to read the comparisons | the cell notation explained below |
| Headline | quantum − best classical model |
| RQ1 | quantum − `fourier_head` (the exact surrogate) of the *same function class*: same qubits, Fourier degree per input and angle normalisation (CSV columns `n_qubits`, `degree`, `angle_norm`); `–` when no such surrogate was run |
| RQ2 | quantum − best regularised / parameter-limited surrogate, matched the same way |
| Generalisation gap | train − test per model, with the Caro scale for quantum models (T = effective circuit parameters) and the correlation between (effective) parameter count and gap; `<out>_gengap.png` plots the gaps at the smallest and largest size, models sorted by parameter count |
| All pairwise | quantum − every other model |

Each cell is `Δ ± s.e., wins/seeds, p` (paired t-test, or the exact sign test when every
seed gives the same difference; Wilcoxon in brackets with ≥ 6 seeds; `p_holm` corrected
over the table). A cell with one shared seed shows Δ only. **Δ > 0 always means quantum
is better**: for the LM the score is −loss, so Δ is the reduction in held-out loss.

How to interpret the combinations:

| you see | it suggests |
|---|---|
| quantum > `linear_head` / `mlp_head` only | promising, not yet attributable to the circuit |
| quantum ≈ `compress_only_head` | the compressor does the work, not the circuit |
| quantum ≈ `fourier_head` ≈ `logreg_sk` | null result for RQ1 |
| quantum > `fourier_head`, ≈ best RQ2 surrogate | the advantage is regularisation / few parameters, reproducible classically |
| quantum > best RQ2 surrogate too | an inductive bias none of the classical constraints explain: check entanglement next |
| quantum > `quantum_noent_head` | entanglement contributes; confirm with `interaction_share` |
| quantum ≈ `quantum_noent_head` | a product circuit does as well: no evidence entanglement matters |
| the gap shrinks as n grows | consistent with a low-data regularisation story |
| gap correlates with parameter count, quantum gap tracks the Caro scale | parameter count explains generalisation |

**Diagnostics** (`diagnose.py run`, per trained quantum run):

| field | meaning |
|---|---|
| `interaction_share` | share of the circuit's output variance that per-qubit functions can't explain: are cross-qubit correlations *used*? |
| `meyer_wallach_trained` / `_random_weights` | entanglement of the trained states (0 = product state) vs random weights. High entanglement with ~0 interaction share means the readout can't see it |
| `angle_saturation_frac`, `output_std_per_qubit`, `qubit_contribution_share` | dead or saturated qubits waste capacity |
| `fourier_surrogate.oracle` | a least-squares fit in the circuit's exact Fourier basis, from random queries, put in the circuit's place: is the trained model classically reproducible at all? |
| `fourier_surrogate.data` | the same fit from the training points only: is it reproducible from the data you had? |
| `gain_retained` (LM) | share of the quantum adapter's loss reduction that the surrogate keeps |

## Circuits and simulators

`circuits/library.py` defines each circuit once; `get_circuit(config)` returns
`(qnode, weight_shapes)`.

| `circuit` | encoding | trainable layers | entangler |
|---|---|---|---|
| `qufex_circuit` (default) | H + RZ(x) | RX/RZ and RX/RY blocks (Jain & Kalev 2025) | CZ ring |
| `qbnet_circuit` | RY(x) | U3 (Xu, Zhao & Li 2025) | CNOT ladder |
| `strongly_entangling` | RY(x) | PennyLane `StronglyEntanglingLayers` | built in |
| `reupload_circuit` | RY(x) before every layer | Rot | CNOT ring + long-range CNOTs |

`entangle: false` removes every two-qubit gate. QuFeX and QB-Net are re-implemented
from short descriptions (the docstrings of an earlier segmentation project), not from
reference code; if you have the reference implementations, replace them in
`circuits/library.py` (same interface).

**Simulators** (`device`):

| `device` | notes |
|---|---|
| `torch` (study default) | built-in exact statevector simulator (`circuits/torch_sim.py`); runs the same circuit definitions on the GPU; matches PennyLane to 1e-10 including gradients; 6–18× faster than `default.qubit` on CPU (it plans each circuit once and fuses its gates) |
| `default.qubit` | PennyLane exact simulator (CPU); needed for finite `shots` |
| `lightning.qubit` | faster PennyLane C++ simulator (`pip install pennylane-lightning`); adjoint gradients by default |
| `ionq.simulator`, `ionq.qpu` | IonQ cloud (`pip install pennylane-ionq`, set `IONQ_API_KEY`); use `shots` |

`diff_method` defaults to backprop on exact `default.qubit`, adjoint on exact `lightning.*`,
and parameter-shift otherwise (finite shots, IonQ). Those last two cannot differentiate a
broadcast batch with respect to its inputs, which are trainable here (they come from the
compressor), so the batch is split into one circuit per sample: training with shots or
on IonQ works, at N circuit evaluations (times the shift count) per step.

```bash
python train_classifier.py --config configs/sst2_quantum_head.yaml \
  --set device=ionq.simulator shots=1000
```

Train in simulation and evaluate on hardware; the LM adapter needs B·T circuits per
step, so on hardware it is evaluation-only in practice.

Two circuit facts found while building this:

- **QuFeX with 1 layer has no usable entanglement.** The CZ ring sits right before the Z
  measurement and CZ commutes with Z, so outputs are identical with or without it
  (tested). Use ≥ 2 layers.
- **QuFeX starts almost dead.** H + RZ puts every qubit on the equator, so with
  `quantum_init_scale: 0.01` all ⟨Z⟩ ≈ 0 at init (output std ≈ 0.008, vs 0.46 for QB-Net),
  making results sensitive to learning rate and init. Stage 3 includes
  `quantum_head@quantum_init_scale=1.0` to measure this.

## Configuration reference

Configs are YAML (`configs/`). The study uses `poc_sst2.yaml` and `poc_lm.yaml`;
`sst2_quantum_head.yaml` and `smollm_quantum_adapter.yaml` are single runs with the same
protocol; `smoke_*.yaml` run offline.

| key | meaning |
|---|---|
| `model` | a registry name (see [Models](#models)); it also sets the keys that define it (`mixer`, `fourier_mode`, `adapter_type`, or `entangle: false` for the `_noent` models), and a config that overrides one of them is warned about |
| `seed` | fixes the training subset, the batch order and the initialisation |
| `backbone` / `random_backbone` | HF hub id, or a config dict for an offline random model; `tokenizer`: another tokenizer than the backbone's |
| `dataset.*`, `text_file`, `synthetic` | data source: an HF dataset (`dataset.name`, `subset`, `text_field`, `label_field`, `train_split`, `eval_split`, and for the LM `val_split`; e.g. another classification dataset), local text for the LM (cut 90/5/5), or offline synthetic data |
| `n_train` | training examples (classification) or 128-token blocks (LM; alias `max_train_blocks`), class-balanced / random per `seed`; `null` = all (minus the validation set) |
| `n_val`, `n_eval`, `max_eval_blocks` | validation size (selection) and test size (`null` = full split) |
| `pooling`, `max_length`, `dropout` | classification: sentence embedding (`mean`, `cls` or `last` token), tokenizer truncation length (64), dropout on the embedding before the head (0.1) |
| `block_size`, `max_train_eval_blocks`, `grad_clip` | LM: tokens per block (128), training blocks the train loss is measured on (64), gradient-norm clip (1.0) |
| `prompt`, `max_new_tokens` | LM: a greedy sample printed and saved after training (no effect on scores) |
| `circuit`, `n_qubits`, `n_layers`, `entangle` | circuit choice |
| `angle_norm` | `layer` (default): LayerNorm over the pre-angles (n − 2 free directions); `none`: all n (see [How the model works](#how-the-model-works)) |
| `device`, `shots`, `diff_method` | simulator / hardware |
| `quantum_init_scale` | std of the initial circuit weights |
| `restart` | `0` (default); `k > 0` initialises the trained part (head or adapters) from another random stream at the same seed, keeping the data, batch order and frozen backbone; tune over it (`restart=0,1,2`) to give a model several initialisations, chosen on validation |
| `steps`, `eval_every`, `batch_size` | training budget (classification single runs also accept `epochs`; the LM accepts `max_steps` for `steps`) |
| `lr`, `mixer_lr`, `weight_decay` | learning rates (non-mixer / mixer; `quantum_lr` is the old name of `mixer_lr`) and AdamW decay of non-mixer weights |
| `mixer_l2`, `fourier_spectral`, `fourier_rank`, `mixer_hidden` | regularisation and size of classical mixers |
| `fourier_degree`, `fourier_spectral_power` | Fourier mixers: highest frequency per input (default: the circuit's own) and the power p of the spectral penalty (default 2) |
| `sk_C_grid` / `sk_C` | scikit-learn baselines: the C values tried on validation (default 0.01 … 100), or the one C without a validation split |
| `adapter_layers`, `gate_init` | LM: how many final blocks get an adapter; initial gate (0 = identity) |
| `torch_dtype` | backbone precision, default `float32` (always passed explicitly: transformers ≥ 5 would otherwise load SmolLM2 in the bfloat16 it is stored in); `float16`/`bfloat16` halve backbone memory, adapters stay fp32 |
| `unfreeze_last_n` | also train the backbone's last k blocks (off in the study); they are saved with the run's weights |
| `output_dir`, `cache_embeddings`, `cache_dir`, `token_cache_dir`, `use_cache` | where runs, cached embeddings and (LM) tokenized corpora go; `use_cache: false` neither reads nor writes the caches |
| `eval_batch_size`, `encode_batch_size`, `verbose` | batch sizes for evaluation and for embedding the data; progress printing |
| `fallback_on_error` | LM: an adapter whose circuit raises an error passes its input through instead (off; for flaky remote backends) |
| `torch_device` | force a device (`cpu`, `cuda:1`); default: the GPU when PyTorch sees one |

## Code map

```
circuits/
  library.py         circuit definitions (gates only; entangle=False drops two-qubit gates)
  __init__.py        registry, get_circuit(), PennyLane devices, max Fourier frequency,
                     effective parameter counts
  torch_sim.py       built-in batched statevector simulator (device: torch)
models/
  backbone.py        load/freeze HF models, find transformer blocks, pooling
  quantum_layers.py  compressor, all mixers (quantum, Fourier, MLP, …), penalties, adapter blocks
  classifiers.py     frozen encoder + head (encode() is cached, head() is trained)
  adapters.py        frozen causal LM + adapters attached with forward hooks
  __init__.py        model registry, parameter counting, warnings for configs that redefine a model
data.py              SST-2 / WikiText loading, balanced low-data subsets, validation splits
utils.py             config loading (YAML, --set overrides), seeding, device, learning-rate groups
train_classifier.py  one classification run (also the scikit-learn baselines)
train_lm.py          one LM-adapter run
scripts/             low_data_sweep.py, summarize.py, diagnose.py, run_poc.sh
configs/             study, single-run and offline smoke configs
tests/               offline tests on tiny random backbones (simulator exactness, splits,
                     every model, sweep → summarize → diagnose for both arms)
```

Outputs: `runs/` (per-run JSON + weights; each tuning trial's JSON under `trials/`, whose
weights are deleted once the chosen trial is copied to the run's own name, unless
`--keep-trial-weights`),
`results/` (sweep CSVs, `*.trials.csv` with every tuning trial, reports, plots),
`cache/` (embeddings, tokenized corpora). All three are git-ignored.

## Limitations and open issues

- **Not yet run on real data.** Every stage has been run end to end through the real
  loading path (tokenizer, `from_pretrained`, `load_dataset`) with tiny stand-in models
  and SST-2 / WikiText-shaped local data, but not on MiniLM, SmolLM2 or the real datasets;
  the first real numbers come from running the stages.
- **SST-2 trains on phrases, evaluates on sentences.** GLUE's SST-2 train split holds the
  treebank's labelled phrases (67k examples from about 8.5k sentences, many only a few
  words long); validation is 872 full sentences. Every model sees the same subsets, so
  comparisons are fair, but a 16-example subset is mostly short phrases, and absolute
  accuracies are not comparable with papers that train on full sentences.
- **One dataset per arm.** A second classification dataset would show the result isn't
  specific to SST-2; a domain corpus (`text_file:`) gives the LM arm a stronger signal,
  since WikiText is close to SmolLM's pretraining data.
- **No noise model.** `shots` simulates sampling noise; gate noise (e.g. `default.mixed`
  with noise channels) is not wired into the circuits.
- **Constrained angles.** The default compressor's LayerNorm leaves the circuit n − 2 free
  input directions (6 of 8). Both sides of every RQ1/RQ2 comparison share it, but an
  absolute claim about what 8 qubits can do should cite stage 3's `angle_norm=none` rows.
- **Caro bound proxy.** T is taken as the number of effective circuit parameters, not
  trainable gates; it is not shown for the LM, where tokens are not independent samples.
- **Multiple comparisons.** Holm correction covers each headline table, not the whole
  report; treat the pairwise tables as exploratory.
- **Choosing the opponent on validation.** A model's validation score is the best of its
  tuning trials, so models with more trials (larger RQ2 grids, restarts) look slightly
  better on validation than they will on test, which can steer the "best classical" choice
  toward a model that is weaker on test. The pairwise tables compare against every
  classical model, so a headline win can be checked against each of them.
- **Simulability.** Up to ~30 qubits these circuits are exactly simulable, so any
  advantage here is about inductive bias and parameter efficiency, not speed.
