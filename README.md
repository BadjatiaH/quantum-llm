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
| `quantum_adapter_lm`, `quantum_noent_adapter_lm`, `mlp_adapter_lm`, `fourier_sep_adapter_lm`, `compress_only_adapter_lm` | same idea, per token inside the LM | |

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
pytest -q                                            # offline, ~5 s
python train_classifier.py --config configs/smoke_test.yaml   # offline smoke run

# Real runs (download from Hugging Face)
python train_classifier.py --config configs/sst2_quantum_head.yaml
python train_classifier.py --config configs/sst2_quantum_head.yaml --set circuit=qbnet_circuit n_qubits=4
python train_lm.py --config configs/smollm_quantum_adapter.yaml
python train_lm.py --config configs/smollm_quantum_adapter.yaml --set mixer=mlp   # classical control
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

## Proof of concept: how big is the advantage, and why?

`scripts/run_poc.sh` runs the whole study in stages (config: `configs/poc_sst2.yaml`).
It fits a 4 GB laptop GPU such as an RTX 2050: MiniLM embeddings are computed once
and cached, and the heads, including the 8-qubit circuits, train on the GPU with
the built-in torch simulator (`device: torch`, `circuits/torch_sim.py`). That
simulator runs the same circuit definitions, matches PennyLane to 1e-10
(`tests/test_torch_sim_matches_pennylane`), and is about 2× faster even on CPU.

```bash
bash scripts/run_poc.sh 0   # timing: one run of each head at n=1024 (multiply out to plan)
bash scripts/run_poc.sh 1   # pilot, 1 seed, no tuning: checks everything works (minutes)
bash scripts/run_poc.sh 2   # main sweep, 5 seeds × 6 data sizes, tuned LRs (hours; resumable)
bash scripts/run_poc.sh 3   # mechanism: depth, circuit, entanglement, width, init variants
bash scripts/run_poc.sh 4   # diagnostics on saved runs + trainability scan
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
train_classifier.py, train_lm.py
scripts/         low_data_sweep.py, summarize.py, diagnose.py, run_poc.sh
configs/         YAML configs
tests/           offline tests with tiny random backbones
```
