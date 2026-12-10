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
| `mlp_head` | compress → small MLP → Linear | classical stand-in for the circuit |
| `linear_mixer_head` | compress → cos(Linear) → Linear | classical stand-in, closest in size |
| `compress_only_head` | compress → cos → Linear | ablation: is it the circuit or the compression? |
| `quantum_adapter_lm` / `mlp_adapter_lm` / `compress_only_adapter_lm` | same idea, per token inside the LM | |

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

## Things reviewers will ask about

- **Classical simulability.** Up to about 30 qubits the circuit can be simulated
  exactly, so the claim is about inductive bias and parameter efficiency, not speedup.
- **Baselines.** Always report `mlp_head`, `linear_mixer_head` and
  `compress_only_head` alongside `quantum_head`, over several seeds, with mean ± std.
  Also tune the baselines' learning rates as carefully as the quantum one's.
- **Compression does a lot of the work.** D → n_qubits is a big squeeze. The
  `compress_only` ablation measures that directly.
- **Noise and shots.** Add `shots=1000` (and a noisy device such as `default.mixed`)
  to show robustness before moving to hardware.
- **Trainability.** Deeper and wider circuits run into barren plateaus. Start with
  4–8 qubits and 1–2 layers, and use a separate `quantum_lr` (often about 10× the classical lr).

## Layout

```
circuits/        circuit registry + definitions
models/          backbone loading, quantum layers/mixers, heads, adapter LM, registry
data.py          HF datasets, balanced low-data subsampling, synthetic offline data
train_classifier.py, train_lm.py, scripts/low_data_sweep.py
configs/         YAML configs
tests/           offline tests with tiny random backbones
```
