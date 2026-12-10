# quantum-llm

Hybrid quantum–classical fine-tuning of open-source LLMs with PennyLane + 🤗 Transformers.

The design ports the quantum-bottleneck pattern from our segmentation models
(`QuFeXBottleneck`, `QBNetBottleneck`) to transformer hidden states:

```
hidden [N, D] ─► compress D→D/4→n_qubits ─► tanh·π ─► circuit ─► ⟨Z⟩ ─► expand n_qubits→D/4→D ─► gate·(.) + hidden
```

In the U-Net, the circuit ran once per spatial location (B·H·W). Here it runs once
per sequence (classification head) or once per token (LM adapter, B·T).

## Two ways the circuit enters the LLM

| | Classification head | LM adapter |
|---|---|---|
| Backbone | frozen encoder (default `all-MiniLM-L6-v2`) | frozen decoder (default `SmolLM2-135M`) |
| Where | replaces the head on the pooled embedding | residual block after the last *k* transformer blocks (forward hooks, any HF architecture) |
| Circuits per forward pass | B | B·T·k |
| Script | `train_classifier.py` | `train_lm.py` |
| Closest prior work | IonQ, *Quantum LLM Fine-Tuning* (arXiv:2504.08732) | HyQuT (arXiv:2511.10653) |

LM adapters are **zero-gated**, so at step 0 the model is identical to the base
model (`tests/test_zero_gate_is_identity`), and generation keeps working throughout.

## Models (`models/__init__.py`)

| name | what changes | role |
|---|---|---|
| `linear_head` | Linear(D → classes) | standard baseline |
| `quantum_head` | compress → **circuit** → Linear | the hybrid |
| `quantum_noent_head` | same circuit, all two-qubit gates removed | is entanglement doing anything? |
| `fourier_head` | compress → **all** Fourier terms the circuit can produce → Linear | same function class, no quantum constraint |
| `fourier_sep_head` | compress → per-qubit Fourier terms only → Linear | same frequencies, no cross-qubit terms |
| `mlp_head` | compress → small MLP → Linear | generic classical stand-in |
| `mlp_matched_head` | MLP sized to the circuit's parameter count | parameter-matched stand-in |
| `linear_mixer_head` | compress → cos(Linear) → Linear | classical stand-in |
| `compress_only_head` | compress → cos → Linear | is it the circuit or the compression? |
| `logreg_sk`, `svc_rbf_sk` | scikit-learn on the full embedding, C chosen on validation | the baselines IonQ reports against |
| `fourier_l2_head` | `fourier_head` + L2 on its coefficients (`mixer_l2`) | RQ2: is the gain just regularisation? |
| `fourier_spectral_head` | `fourier_head` + penalty ∝ total frequency² (`fourier_spectral`) | RQ2: a simplicity bias toward low-order terms |
| `fourier_lowrank_head` | rank-r coefficient matrix (`fourier_rank`) | RQ2: low-rank head |
| `fourier_cp_head` | CP-factorised Fourier model, `fourier_rank: match` = same parameter count as the circuit (32) | RQ2: is it just having few parameters? |
| `*_adapter_lm` | the same mixers, per token inside the LM: `quantum_`, `quantum_noent_`, `mlp_`, `mlp_matched_`, `fourier_`, `fourier_sep_`, `compress_only_`, `fourier_l2_`, `fourier_spectral_`, `fourier_lowrank_`, `fourier_cp_adapter_lm` | each plays the same role as its `*_head` twin |
| `bottleneck_adapter_lm` | standard Houlsby adapter D → D/4 → D (no n_qubits squeeze), zero-gated | the adapter a practitioner would use (the LM's `logreg_sk`) |

Every quantum model swaps only the `mixer`, so a comparison isolates the circuit.
`count_parameters` reports quantum vs. classical trainable params; report both.

## Circuits (`circuits/`)

`get_circuit(config) -> (qnode, weight_shapes)` uses the same interface as the segmentation repo.

- `qufex_circuit`: H+RZ encoding, split RX/RZ + RX/RY trainable blocks, CZ ring (Jain & Kalev 2025)
- `qbnet_circuit`: RY encoding, U3 layers, open CNOT ladder (Xu, Zhao & Li 2025)
- `strongly_entangling`: PennyLane template
- `reupload_circuit`: data re-uploading every layer, plus long-range CNOTs (IonQ-style)

> QuFeX and QB-Net are re-implemented from the docstring summaries in the
> segmentation repo. If our `circuits.py` differs, paste those functions into
> `circuits/library.py`. The interface is identical.

Batching uses PennyLane parameter broadcasting, so B·T circuits run in one call.

## Quickstart

```bash
pip install -r requirements.txt
pytest -q                                            # offline, ~1 min
python train_classifier.py --config configs/smoke_test.yaml   # offline smoke run
python train_lm.py --config configs/smoke_lm.yaml             # offline LM-adapter smoke run

# Real runs (download from Hugging Face)
python train_classifier.py --config configs/sst2_quantum_head.yaml
python train_classifier.py --config configs/sst2_quantum_head.yaml --set circuit=qbnet_circuit n_qubits=4
python train_lm.py --config configs/smollm_quantum_adapter.yaml
python train_lm.py --config configs/smollm_quantum_adapter.yaml --set model=mlp_adapter_lm   # classical control
```

Override any config key with `--set key=value` (dotted keys work: `dataset.name=imdb`).

### The main experiment: low-data sweep

```bash
python scripts/low_data_sweep.py --config configs/sst2_quantum_head.yaml \
  --models linear_head mlp_head linear_mixer_head compress_only_head quantum_head \
  --n-train 16 32 64 128 256 1024 --seeds 0 1 2 3 4 --out results/sweep.csv
```

Embeddings are computed once and cached (`cache/embeddings`), so the sweep only
trains heads.

### Running on IonQ

```bash
pip install pennylane-ionq && export IONQ_API_KEY=...
python train_classifier.py --config configs/sst2_quantum_head.yaml \
  --set device=ionq.simulator shots=1000 diff_method=parameter-shift
```

Train in simulation, then load the weights and evaluate with `ionq.qpu` (inference
only). The LM adapter needs B·T circuits per step, so on hardware it is
evaluation-only in practice.

## Research questions

The repo is built to answer two open questions about quantum heads on frozen LLMs,
asked twice: for a classification head on a frozen encoder (stages 1–5) and for
per-token adapters inside a frozen generative LM (stages 6–8, see "The generative arm").

**RQ1: does a quantum head beat a classical model with exactly the same function class,
on text, with little data?** To our knowledge, industry results compare quantum heads with logistic
regression and SVCs (IonQ). Controls against an exact Fourier surrogate exist for images
only, and Multiverse explicitly ran no Fourier surrogate. Here every quantum head is
compared, paired by seed and with tuned hyperparameters, against:
`logreg_sk` / `svc_rbf_sk` (the industry baselines), `fourier_head` (free coefficients on
every Fourier term the circuit can produce, the exact-function-class surrogate),
`fourier_sep_head`, parameter-matched MLPs and the `compress_only_head` ablation. After
training, `diagnose.py` fits a Fourier surrogate to each *trained* circuit and drops it
into the head: does a classical model reproduce the trained quantum model, both from
oracle queries and from the training points alone? Either outcome is reportable: a
quantum − `fourier_head` gain would be a real inductive-bias result; a null result puts
the industry claims in context.

**RQ2: if a quantum head wins at low data, is that just regularisation or few
parameters?** Caro et al. (2022) bound a circuit's generalisation gap by about
sqrt(T log T / N) for T trainable gates, so a 32-parameter circuit *should* overfit
less than a 52k-coefficient `fourier_head`. To separate "quantum" from "small /
regularised", the same function class is given the same advantages classically:
L2 (`fourier_l2_head`), a spectral penalty favouring low-order terms
(`fourier_spectral_head`), a low-rank head (`fourier_lowrank_head`), and a CP-factorised
Fourier model with as many parameters as the circuit (`fourier_cp_head`). Each one's
strength or rank is tuned on validation. The summary reports the generalisation gap per model, the Caro
scale for each quantum model, the correlation between parameter count and gap, and
quantum − best regularised surrogate.

| outcome | reading |
|---|---|
| quantum > `fourier_head`, but ≈ best RQ2 surrogate | low-data advantage = regularisation / few parameters, reproducible classically (RQ2 answers RQ1's gain) |
| quantum > best RQ2 surrogate as well | an inductive bias that neither L2, spectral, low-rank nor parameter-matching explains: the interesting case; check `quantum_noent_head` and `interaction_share` next |
| quantum ≈ `fourier_head` ≈ `logreg_sk` | null result for RQ1: no gain beyond what classical heads already give |
| quantum < `logreg_sk` while quantum > `linear_head` | industry-style comparisons can depend on baseline tuning; report both |
| surrogate (data) reproduces the head (R² ≈ 1, agreement ≈ 1) | the trained quantum model is classically recoverable from the same samples |
| ρ(log params, gap) > 0 and the quantum gap tracks the Caro scale (T doubled with `n_layers=4`) | parameter count explains generalisation, consistent with Caro |

| stage | answers | output |
|---|---|---|
| 2 | RQ1 headline (10 seeds × 6 sizes, tuned) | `results/main.md` sections *Headline* and *RQ1* |
| 3 | which circuit features matter | `results/mechanism.md` |
| 4 | is the trained circuit classically reproducible / using entanglement | `results/diagnostics.json` (`fourier_surrogate`, `interaction_share`) |
| 5 | RQ2 (pooled with stage 2) | `results/rq2.md` sections *RQ2* and *Generalisation gap*, `results/rq2_gengap.png` |

Hypothesis tests are paired over seeds (same training subset); the headline/RQ tables
Holm-correct over every (quantum model × n) cell, and the opponent ("best classical",
"best regularised") is chosen on **validation** accuracy so the eval split is used for
nothing but the final number.

### The generative arm (stages 6–8)

Both questions are asked again for a **generative** model: per-token adapters after
the last block of a frozen **SmolLM2-135M**, trained on WikiText-2 language modelling
with little data (`configs/poc_lm.yaml`). Every token's hidden state goes through
compress → circuit → expand, gated back into the residual stream, and the model keeps
generating text (each run saves a sample). As far as we know, no one has run the same-function-class
Fourier control for quantum adapters in a generative LM (HyQuT, arXiv:2511.10653, compares
against classical adapters only).

| | classification heads (stages 1–5) | LM adapters (stages 6–8) |
|---|---|---|
| backbone | frozen MiniLM encoder | frozen SmolLM2-135M decoder |
| circuit runs | once per sentence | once per token (B·T per step) |
| data size `n` | labelled sentences, 16–1024 | 128-token blocks, 8–512 (1k–65k tokens), random per seed |
| selection / test split | 200 from SST-2 train / SST-2 validation | WikiText validation (32 blocks) / WikiText test (64 blocks) |
| score | accuracy | held-out loss (nats/token; ppl = exp), shown against the base model |
| practitioner baseline | `logreg_sk`, `svc_rbf_sk` | `bottleneck_adapter_lm` (standard adapter) |
| exact surrogate (RQ1) | `fourier_head` | `fourier_adapter_lm` |
| RQ2 surrogates | `fourier_{l2,spectral,lowrank,cp}_head` | `fourier_{l2,spectral,lowrank,cp}_adapter_lm` |
| surrogate swap (diagnostics) | accuracy / agreement with the surrogate | `gain_retained`: share of the adapter's loss reduction the surrogate keeps |

In the summaries the LM score is −loss, so Δ > 0 always means "quantum better" (lower
held-out loss) and the RQ1/RQ2/Holm/generalisation-gap machinery is shared. The Caro
scale is not shown for the LM: tokens are not independent samples.

| stage | answers | output |
|---|---|---|
| 6 | LM-RQ1 (5 seeds × 4 sizes, `mixer_lr` tuned) | `results/lm_main.md` |
| 7 | LM-RQ2 (pooled with stage 6) | `results/lm_rq2.md`, `results/lm_rq2_gengap.png` |
| 8 | surrogate swapped into the LM, entanglement use per token | `results/lm_diagnostics.json` |

Caveats specific to the LM arm. WikiText is close to SmolLM's pretraining data, so
gains over the base model will be small; `text_file:` (a domain corpus) gives a
stronger signal. One run is about 100× a head run, so the LM grid tunes only `mixer_lr`
(still the same grid for every model) and uses 5 seeds by default. Run stage 0 first
for timings on your GPU, and set `LM_SEEDS` / `LM_NS` to trim.

## Proof of concept: running the study

`scripts/run_poc.sh` runs the whole study in stages (config: `configs/poc_sst2.yaml`).
It fits a 4 GB laptop GPU such as an RTX 2050: MiniLM embeddings are computed once
and cached, and the heads, including the 8-qubit circuits, train on the GPU with
the built-in torch simulator (`device: torch`, `circuits/torch_sim.py`). That
simulator runs the same circuit definitions, matches PennyLane to 1e-10
(`tests/test_torch_sim_matches_pennylane`), and is about 2× faster even on CPU.

```bash
bash scripts/run_poc.sh 0   # timing: one run of each head at n=1024 (multiply out to plan)
bash scripts/run_poc.sh 1   # pilot, 1 seed, no tuning: checks everything works (minutes)
bash scripts/run_poc.sh 2   # RQ1: 10 seeds × 6 sizes, tuned (hours; resumable)
bash scripts/run_poc.sh 3   # mechanism: depth, circuit, entanglement, width, init variants
bash scripts/run_poc.sh 4   # diagnostics + Fourier surrogate of trained circuits + trainability
bash scripts/run_poc.sh 5   # RQ2: regularised / parameter-matched surrogates (after stage 2)
bash scripts/run_poc.sh 6   # LM-RQ1: SmolLM2 adapters vs exact surrogate + standard adapter
bash scripts/run_poc.sh 7   # LM-RQ2 (after stage 6)
bash scripts/run_poc.sh 8   # LM diagnostics: surrogate swapped into the LM
SEEDS="0 1 2" bash scripts/run_poc.sh 2   # quicker first pass
LM_SEEDS="0 1" LM_NS="8 128" bash scripts/run_poc.sh 6   # quick LM pass
```

#### Protocol (what keeps the comparison fair)

- **Same training budget.** `steps: 500` for every `n_train`. With epochs instead,
  a 16-example run gets 30 optimizer steps and a 1024-example run 1920, so small-n
  results mostly measure who converges fastest.
- **Same learning-rate rule.** `mixer_lr` applies to every mixer (circuit weights *or*
  the MLP/Fourier/linear stand-in), not only to the circuit. Before this change only
  the circuit got the 10× rate, which can look like a low-data "quantum advantage".
- **Selection on a held-out validation split.** `n_val: 200` examples are drawn from
  SST-2 *train*, disjoint from the training subset. Checkpoint (early stopping) and
  `--tune` grid choices use validation accuracy only; SST-2 *validation* (872, fixed
  across seeds) is the reported test set. The reported metric is `sel_acc`.
  Caveat: 200 validation labels is more data than n=16 itself, so this is an
  idealised low-data setting. It is the same for every model, so comparisons are fair.
- **Strongest baseline.** The summary's headline compares each quantum model with the
  *best* classical model at each `n_train`, paired by seed.

`scripts/summarize.py` reports mean ± std per model and data size, the headline
quantum − best-classical difference, and every pairwise quantum − classical
difference paired by seed (same training subset), with win counts and p-values,
plus a plot of accuracy vs. training-set size. `<out>.trials.csv` lists every tuning
trial, so you can see how sensitive each model is to its learning rate.

> **Known init issue (QuFeX).** The H+RZ encoding puts each qubit on the equator,
> so with `quantum_init_scale: 0.01` every ⟨Z⟩ ≈ 0 at init (output std ≈ 0.008, vs
> ≈ 0.46 for QB-Net). The head starts almost dead and relies on `mixer_lr` to escape,
> which makes its results sensitive to the LR and init. Stage 3 includes
> `quantum_head@quantum_init_scale=1.0` to measure this.

### Reading the results

| observation | what it suggests |
|---|---|
| `quantum_head` > `linear_head` / `mlp_head` only | promising, but not yet attributable to the circuit |
| `quantum_head` ≈ `compress_only_head` | the gain comes from the compressor and cos features, not the circuit |
| `quantum_head` > `quantum_noent_head` | entanglement contributes, so check `interaction_share` in diagnostics |
| `quantum_head` ≈ `quantum_noent_head` | a product circuit does just as well: no evidence that entanglement matters |
| `quantum_head` > `fourier_head` | the circuit expresses nothing extra, so the gain is an inductive bias or regularisation from its constrained parameters (strongest when data is scarce) |
| `quantum_head` ≈ `fourier_sep_head` | the circuit acts like independent single-qubit features |
| the gap shrinks as `n_train` grows | consistent with a low-data regularisation story |

### Diagnostics (`scripts/diagnose.py`)

- **interaction share**: the fraction of the trained circuit's output variance that a
  separable (per-qubit) Fourier model cannot explain. This is the direct measure of
  whether cross-qubit correlations are actually *used*.
- **Meyer–Wallach entanglement** of the trained states vs. random weights. High
  entanglement with ~0 interaction share means the readout cannot see the entanglement.
- **angle saturation**, **per-qubit output std** and **qubit contribution**: dead or
  saturated qubits waste capacity.
- **Fourier surrogate**: the trained circuit replaced by a least-squares fit in its exact
  Fourier basis, fitted on oracle queries (1.25× #features random angles) and on the
  training points only. R², eval accuracy and agreement with the quantum head's predictions.
  About 30 s at 8 qubits (6561 features); skipped above 20k features.
- **trainability scan**: gradient variance vs. qubits and layers (barren plateaus).

> Already found while building this: with QuFeX at **1 layer** the CZ ring sits
> directly before the Z measurement, and CZ commutes with Z, so the outputs are
> *identical* with or without entanglement (`tests/test_qufex_one_layer_...`).
> That holds for this re-implementation. Check whether it holds for the real
> QuFeX circuit and the Qu-Net 8(1) configuration.

## Things reviewers will ask about

- **Classical simulability.** Up to about 30 qubits the circuit can be simulated
  exactly, so the claim is about inductive bias and parameter efficiency, not speedup.
- **Baselines.** Always report `mlp_head`, `fourier_head` and
  `compress_only_head` alongside `quantum_head`, over several seeds, with mean ± std.
  Tune every model with the same grid (`--tune`), selected on validation only.
- **Compression does a lot of the work.** D → n_qubits is a big squeeze. The
  `compress_only` ablation measures that directly.
- **Noise and shots.** Add `shots=1000` (and a noisy device such as `default.mixed`)
  to show robustness before moving to hardware.
- **Trainability.** Deeper and wider circuits run into barren plateaus. Start with
  4–8 qubits and 1–2 layers, and use a separate `mixer_lr` (often about 10× the classical lr). It applies to every mixer, quantum or classical, so the comparison stays fair; `--tune` selects it per model on the validation split.

## Layout

```
circuits/        circuit registry + definitions; torch_sim.py (built-in GPU simulator)
models/          backbone loading, quantum layers/mixers, heads, adapter LM, registry
data.py          HF datasets, balanced low-data subsampling, synthetic offline data
train_classifier.py, train_lm.py   (same protocol: fixed steps, val selection, penalties)
scripts/         low_data_sweep.py, summarize.py, diagnose.py, run_poc.sh
configs/         YAML configs
tests/           offline tests with tiny random backbones
```
