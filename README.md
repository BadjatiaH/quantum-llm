# quantum-llm

**Do small quantum circuits help a frozen language model learn from very little data, and
if so, why?**

This repository is a complete experiment for that question. It puts a small (8-qubit)
quantum circuit inside two open-source language models, trains only a small part around the
circuit, and compares the result, under one fair protocol, with classical models designed
to rule out every non-quantum explanation. The circuits are simulated exactly, so no quantum
computer is needed: everything runs on an ordinary laptop GPU (it is sized for a 4 GB
RTX 2050) or, slowly, on a CPU.

- **Classification arm:** a frozen sentence encoder (MiniLM) turns a sentence into a vector,
  and a small *head* with the circuit inside predicts whether the sentence is positive or
  negative (the SST-2 dataset).
- **Generative arm:** a frozen language model (SmolLM2-135M) gets a small *adapter* with the
  circuit inside after its last layer. It still generates text; the score is how well it
  predicts held-out text (WikiText-2).

**Status:** the code, the tests and every stage of the pipeline run end to end, offline, on
small stand-in models. The study itself has not yet been run on the real models and
datasets: the first real numbers come from running the stages below.

Nothing here claims a speed-up. Circuits with 8 qubits are easy to simulate. The question is
whether a circuit's *way of representing functions* helps, and whether a classical model
that can represent exactly the same functions does just as well.

---

## Contents

1. [The idea in five minutes](#the-idea-in-five-minutes)
2. [Research questions](#research-questions)
3. [Install and first runs](#install-and-first-runs)
4. [Running the study](#running-the-study)
5. [Reading the results](#reading-the-results)
6. [What happens in one run](#what-happens-in-one-run)
7. [How the comparison is kept fair](#how-the-comparison-is-kept-fair)
8. [Models](#models)
9. [Circuits and simulators](#circuits-and-simulators)
10. [Configuration reference](#configuration-reference)
11. [Code map](#code-map)
12. [Glossary](#glossary)
13. [Limitations and open issues](#limitations-and-open-issues)
14. [Troubleshooting](#troubleshooting)

---

## The idea in five minutes

### What gets trained

Large language models are expensive to train. A cheap, common way to use one is to
*freeze* it (never change its weights) and train only a small add-on. Every model in this
study has the same shape:

```
                           ┌──────────────────────── trained ─────────────────────────┐
text ─► frozen LLM ─► h ─► compressor ─► 8 angles ─► MIXER ─► 8 numbers ─► output layer ─► prediction
        (MiniLM or                                     ├─ quantum: an 8-qubit circuit
         SmolLM2)                                      └─ classical: a Fourier model, an MLP, ...
```

The **compressor** squeezes the language model's hidden state *h* (384 numbers for MiniLM,
576 for SmolLM2) down to 8 numbers and scales them into rotation angles between −π and π.
The **mixer** maps those 8 angles to 8 outputs. The **output layer** turns them into the
prediction: a sentiment (classification), or a correction added back to the language
model's hidden state (generation).

**Only the mixer differs between the compared models.** The compressor and output layer
are identical, start from the same weights, and see the same training examples in the same
order. Any difference in results is therefore the mixer's doing.

### The quantum mixer

A *qubit* is the quantum analogue of a bit. The state of 8 qubits is a list of 2⁸ = 256
complex numbers, which a GPU simulates exactly. The default circuit:

1. **encodes** the input: each of the 8 angles rotates one qubit;
2. applies **trainable rotations** (32 parameters) and **entangling** two-qubit gates, which
   let the qubits influence each other;
3. **measures** every qubit: each output is an expectation value ⟨Z⟩, a number in [−1, 1].

The 32 rotation parameters are trained by gradient descent, together with the compressor
and output layer, exactly like any other neural-network layer.

### Why a classical model can do the same, and what is left to test

A circuit that encodes each input once can only output a *Fourier series* of degree 1 in
each input (Schuld, Sweke & Meyer 2021). Why:

- Qubit j is encoded by R(x_j) = e^{−i x_j G/2}, where G has eigenvalues ±1 (G = Z for an RZ
  gate). In G's eigenbasis, R(x_j) = diag(e^{−i x_j/2}, e^{+i x_j/2}).
- So the final state is |ψ(x)⟩ = Σ_s e^{−i s·x/2} |φ_s⟩, summed over s ∈ {±1}⁸, where the
  |φ_s⟩ depend on the trainable gates but not on x.
- Each output ⟨Z_i⟩ = ⟨ψ|Z_i|ψ⟩ pairs a term s′ of the bra with a term s of the ket, giving
  e^{i k·x} ⟨φ_{s′}|Z_i|φ_s⟩ with k = (s′ − s)/2 ∈ {−1, 0, 1}⁸: at most 3⁸ = 6,561
  frequencies, whose coefficients the trainable gates set.
- ⟨Z_i⟩ is real, so these are exactly the real combinations of products of 1, cos x_j and
  sin x_j over the 8 inputs. (An input encoded K times gives k_j ∈ {−K … K}: (2K+1)⁸ terms.)

`fourier_head` is a classical mixer with a free coefficient on each of those 6,561 products,
for each output: it can represent **every function the circuit can**, and more. So if the quantum head does
better, it is not because it can express something classical models cannot. It must be
because the circuit's restrictions (which functions are easy for it to reach, its
*inductive bias*) suit the task, or because it has very few parameters (32 against
`fourier_head`'s 52,496) and so overfits less on small data. The two research questions
below separate these explanations.

### Why so little data

With thousands of examples almost any reasonable head does well and the differences shrink.
Inductive bias and parameter count matter most when data is scarce, so that is where a
quantum head has its best chance, and where the study looks: 16 to 1,024 labelled examples
(classification) and 8 to 512 blocks of 128 tokens (generation).

## Research questions

**RQ1. Does a quantum head beat a classical model that can represent exactly the same
functions, on text, with little data?**
Published results for quantum heads on language models compare them with logistic
regression and support-vector machines (IonQ, arXiv:2504.08732). To our knowledge the
same-function-class control has not been run for language-model heads on text. Either
outcome is worth reporting: a win over the surrogate is evidence that the circuit's
inductive bias helps; a tie puts the published claims in context. The surrogate is
`fourier_head` for an entangling circuit, and `fourier_sep_head` (single-qubit terms only)
for a circuit whose outputs have no cross-qubit terms: one without two-qubit gates, or QuFeX
with 1 layer (see [Circuits](#circuits-and-simulators)).

**RQ2. If the quantum head wins at low data, is that just regularisation or having few
parameters?**
Caro et al. (2022) bound the generalisation gap (training score minus test score) of a
circuit with T trainable gates, trained on N examples, by about √(T log T / N): few
parameters, small gap. So the same Fourier function class is given those advantages
classically: an L2 penalty, a *spectral* penalty that favours low frequencies, a low-rank
model, and a factorised model with the circuit's own parameter budget
(`fourier_cp_head@fourier_rank=match`, 32 parameters). If the quantum gain disappears
against these, it was regularisation, not anything quantum.

Both questions are asked in both arms: stages 1–5 run the classification arm, stages 6–8
the generative arm.

## Install and first runs

Python 3.10 or newer (tested with Python 3.13, PyTorch 2.15, PennyLane 0.45,
transformers 5.27).

**GPU users, first:** install a CUDA build of PyTorch, choosing your OS and a CUDA version
your driver supports at https://pytorch.org/get-started/locally/. On Windows a plain
`pip install torch` (which `requirements.txt` would otherwise do) is CPU-only, and
everything then runs on the CPU. Every run prints the device it uses, e.g.
`device: cuda (NVIDIA GeForce RTX 2050)`.

```bash
pip install -r requirements.txt
```

Check the installation (offline, about 3 minutes, downloads nothing):

```bash
pytest -q
```

Two offline smoke runs with tiny random models and synthetic data. In the first, accuracy
should rise from chance (0.5) to roughly 0.7–0.85 within a minute (the exact number depends
on the seed and the device):

```bash
python train_classifier.py --config configs/smoke_test.yaml --set epochs=40
```

```bash
python train_lm.py --config configs/smoke_lm.yaml
```

One real run of each arm (the first run downloads the model and dataset from Hugging Face):

```bash
python train_classifier.py --config configs/sst2_quantum_head.yaml
```

```bash
python train_lm.py --config configs/smollm_quantum_adapter.yaml
```

The same runs with a classical model in the circuit's place:

```bash
python train_classifier.py --config configs/sst2_quantum_head.yaml --set model=fourier_head
```

```bash
python train_lm.py --config configs/smollm_quantum_adapter.yaml --set model=bottleneck_adapter_lm
```

`--set key=value` overrides any config key, and dotted keys reach into sections (another
classification dataset: `--set dataset.name=stanfordnlp/imdb dataset.text_field=text
dataset.eval_split=test`). A run prints its progress and, when the config has an
`output_dir`, saves `<model>_n<n_train>_s<seed>.json` (config, parameter counts, every
evaluation, the selected checkpoint's scores) and `.pt` (the trained weights only) there.

## Running the study

`scripts/run_poc.sh <stage>` runs one stage of the study. Results go to `results/`; saved
runs to `runs/`.

| stage | what it does | needs | writes |
|---|---|---|---|
| 0 | times one run of each classification model and of three generative ones, then estimates how long stages 2, 3, 5, 6 and 7 take on this machine | – | `results/timing.csv`, `timing_lm.csv` |
| 1 | pilot: 1 seed, 2 sizes, no tuning; checks the whole pipeline in minutes | – | `results/pilot.md` |
| 2 | **RQ1**, classification: every model × 6 sizes (16 … 1,024) × 10 seeds, tuned | – | `results/main.md` |
| 3 | mechanism: circuit depth and type, entanglement, width, initialisation, angle normalisation | – | `results/mechanism.md` |
| 4 | diagnostics of stage-2 runs, and a trainability scan | 2 | `results/diagnostics.json`, `grad_scan.csv` |
| 5 | **RQ2**, classification: regularised and parameter-matched surrogates | 2 | `results/rq2.md` |
| 6 | **RQ1**, generative: adapters in SmolLM2, 4 sizes (8 … 512 blocks) × 5 seeds | – | `results/lm_main.md` |
| 7 | **RQ2**, generative | 6 | `results/lm_rq2.md` |
| 8 | generative diagnostics: the Fourier surrogate swapped into the language model | 6 | `results/lm_diagnostics.json` |

Each report `results/X.md` comes with its data, `X.csv` (one row per run), and two figures:
`X.png` (score against training-set size) and `X_gengap.png` (generalisation gap).

Suggested order: `0`, `1`, then `2 → 5 → 4`, then `6 → 7 → 8`; stage 3 any time (once
stage 2 has run, its report also includes stage 2's models).

```bash
bash scripts/run_poc.sh 0
```

**Budget.** Stage 0 times one untuned run of every classification model at n = 1,024 and of
three generative models at 512 blocks (the other generative models are estimated from
similar ones), then prints, per stage, the number of runs, the tuning trials and the
expected time. Run nothing else on the machine while it times the models, and give it the
same `NS` / `SEEDS` / `LM_*` values you plan to use. A generative run costs about 100 times
a classification run, which is why the generative stages use fewer seeds and a smaller
tuning grid.

**Smaller runs.** Environment variables trim or redirect a stage: `SEEDS`, `NS`
(classification sizes), `LM_SEEDS`, `LM_NS`, `CFG` / `LM_CFG` (another config, e.g. another
dataset; stages 4 and 8 then look for runs in that config's `output_dir`), `SWEEP_ARGS`
(extra flags for the stage's sweep) and `PYTHON` (another interpreter):

```bash
SEEDS="0 1 2" bash scripts/run_poc.sh 2
```

```bash
LM_SEEDS="0 1" LM_NS="8 128" bash scripts/run_poc.sh 6
```

**Interrupting and resuming.** The sweeps of stages 2, 3, 5, 6 and 7 resume: stop one at any
time and run the same stage again to continue where it stopped (stages 0 and 1 are short and
start over). A finished run is redone, rather than reused, when it was produced under a
different protocol: when its recorded tuning trials are not the current grid's, or when its
config differs (each CSV row stores a fingerprint of the config's protocol keys: all but
output paths, caching, evaluation and embedding batch sizes, printing, `torch_device` and
the generative sample's prompt). A CSV therefore never mixes protocols.
`SWEEP_ARGS=--keep-stale` keeps such runs instead, and `summarize.py` warns when the CSVs it
combines were run with different configs.

**Windows.** Run the stages from Git Bash or WSL. The script uses `python` (or `python3`
where there is no `python`). Reports are written as UTF-8, and consoles that cannot show Δ
or ρ get a `?` instead of a crash.

The scripts behind the stages can be used on their own:

| script | does |
|---|---|
| `scripts/low_data_sweep.py` | every model × `--n-train` × `--seeds` → one CSV row each. `--tune key=a,b` tries a grid and keeps, per run, the setting with the best validation score; `--tune-model name:key=a,b` adds axes for one model (a bare name covers its variants too). A model can be a variant, `name@key=value,…`, whose own keys are never tuned over. `--estimate timing.csv` prints the time without running anything |
| `scripts/summarize.py` | sweep CSV(s) → markdown report and figures (several CSVs are combined) |
| `scripts/diagnose.py run` | analyses saved quantum runs (classification or generative, detected automatically) |
| `scripts/diagnose.py scan` | gradient variance against qubits and layers (barren plateaus), no training |

Each prints its options with `--help`. For example, the time of a sweep without running it:

```bash
python scripts/low_data_sweep.py --config configs/poc_sst2.yaml --tune lr=3e-4,1e-3,3e-3 \
  --models quantum_head fourier_head --n-train 16 64 256 --seeds 0 1 2 --out results/x.csv \
  --estimate results/timing.csv
```

## Reading the results

`summarize.py` writes these sections, in this order:

| section | answers |
|---|---|
| Scores | mean ± std over seeds, per model and training-set size (generative: loss and perplexity, plus the frozen base model); parameters as `total (circuit, effective)` |
| How to read the comparisons | the cell notation, below |
| Headline | quantum − the best classical model at each size |
| RQ1 | quantum − the exact Fourier surrogate of its function class; `–` when none was run |
| RQ2 | quantum − the best regularised or parameter-limited surrogate of its function class |
| Generalisation gap | train − test score per model, the Caro scale for quantum models, and whether parameter count predicts the gap (ρ); `<out>_gengap.png` plots it |
| All pairwise | quantum − every other model |

A comparison cell reads like `+0.031 ± 0.012, 8/10, p=0.02 [0.03], p_holm=0.07 [fourier_head]`
(an example of the notation, not a result):

- `+0.031`: mean over seeds of (quantum score − opponent score), each seed paired with
  itself. **Δ > 0 always means quantum is better.** Generative scores are −loss, so there Δ
  is the reduction in held-out loss (nats per token).
- `± 0.012`: standard error of that mean.
- `8/10`: quantum was better at 8 of 10 seeds.
- `p=0.02`: paired t-test (the exact sign test when every seed gives the same difference),
  Wilcoxon signed-rank test in brackets when there are at least 6 seeds.
- `p_holm`: corrected for the number of comparisons in that table (Holm).
- `[fourier_head]`: the opponent, chosen per size on the *validation* score, never the test score.

How to interpret the combinations:

| you see | it suggests |
|---|---|
| quantum > `linear_head` / `mlp_head` only | promising, not yet attributable to the circuit |
| quantum ≈ `compress_only_head` | the compressor does the work, not the circuit |
| quantum ≈ `fourier_head` ≈ `logreg_sk` | a null result for RQ1 |
| quantum > `fourier_head`, ≈ best RQ2 surrogate | the advantage is regularisation or few parameters, reproducible classically |
| quantum > best RQ2 surrogate too | an inductive bias none of the classical constraints explain: check entanglement next |
| quantum > `quantum_noent_head` | entanglement contributes; confirm with `interaction_share` |
| quantum ≈ `quantum_noent_head` | a circuit without entanglement does as well: no evidence entanglement matters (check `meyer_wallach_trained`: a circuit that stayed nearly unentangled could not show it) |
| the gap shrinks as n grows | consistent with a low-data regularisation story |
| gap correlates with parameter count, quantum gap tracks the Caro scale | parameter count explains generalisation |

**Diagnostics** (`diagnose.py run`, per trained quantum run):

| field | meaning |
|---|---|
| `interaction_share` | share of the circuit's output variance that single-qubit functions cannot explain: are cross-qubit correlations *used*? |
| `meyer_wallach_trained` / `_random_weights` | entanglement of the trained circuit's final states (0 = none) against the same circuit with random weights. High entanglement with ~0 interaction share means the measurement cannot see it. Gates that commute with the readout (QuFeX's last CZ ring) change this number without changing any output, so `interaction_share` is the measure of entanglement that is *used* |
| `angle_saturation_frac`, `output_std_per_qubit`, `qubit_contribution_share` | dead or saturated qubits waste capacity |
| `fourier_surrogate.oracle` | a least-squares fit in the circuit's exact Fourier basis, from random queries to the trained circuit, put in its place: is the trained model classically reproducible at all? |
| `fourier_surrogate.data` | the same fit from the training examples only: is it reproducible from the data you had? |
| `gain_retained` (generative) | share of the quantum adapter's loss reduction the surrogate keeps |

## What happens in one run

`train_classifier.py` (and `train_lm.py`, which follows the same steps with text blocks):

1. **Data.** A validation set (200 examples) is drawn from the training split first, then a
   class-balanced training subset of `n_train` examples from the rest. For a given seed both
   are the same for every model, and the subsets are nested: the 16 examples are part of
   the 32, which are part of the 64. The test set (SST-2's validation split, 872 sentences)
   is fixed and used only for reporting.
2. **Frozen features.** The frozen encoder embeds every sentence once (mean of its token
   vectors); the embeddings are cached on disk, so a sweep only trains heads.
3. **Model.** The registry (`models/__init__.py`) builds the named model: the compressor,
   the mixer and the output layer, with the mixer initialised from its own random stream so
   that every model starts the shared layers from the same weights.
4. **Training.** A fixed number of optimizer steps (`steps: 500`, batch 16), whatever
   `n_train` is, in the same batch order for every model. The mixer gets its own learning
   rate, `mixer_lr`, whichever mixer it is.
5. **Checkpoint selection.** Every 25 steps the model is scored on the training, validation
   and test sets. The reported score (`sel_acc`) is the test score at the checkpoint with
   the best validation accuracy (ties: lower validation loss, then the earlier checkpoint).
6. **Saving.** The JSON result and the selected checkpoint's trained weights.

A sweep repeats this for every model, size and seed, once per tuning setting, keeps the
setting with the best validation score and writes one CSV row. `summarize.py` turns the
CSV into the report.

The generative arm differs in the data (WikiText-2 cut into 128-token blocks: `n_train`
training blocks drawn per seed, 32 validation blocks and 64 test blocks fixed), the score
(mean cross-entropy per token in nats, lower is better; perplexity = e^loss) and the place
of the circuit (once per token, inside a residual adapter whose gate starts at zero, so at
step 0 the model is exactly the frozen base model).

## How the comparison is kept fair

- **Same training budget.** A fixed number of optimizer steps at every data size. Training
  for a fixed number of epochs would not be: 30 epochs at batch 16 give n = 16 only 30 steps
  and n = 1,024 1,920, so small-n results would measure speed of convergence, not learning
  from little data.
- **Same learning-rate rule.** `mixer_lr` applies to every mixer, quantum or classical;
  everything else uses `lr`. (Giving only the circuit a 10× larger rate can by itself look
  like a low-data quantum advantage.)
- **Same tuning.** Every model gets the same grid (`lr` × `mixer_lr`), and for each model,
  size and seed the setting with the best *validation* score is kept. Regularisation
  strengths and ranks of the RQ2 models are tuned the same way.
- **Same start.** At a seed, every model's compressor and output layer start from the same
  weights and see the same batches in the same order; only the mixer differs.
- **Controls that can train.** The two smallest classical controls, the 1-unit
  `mlp_matched_head` and the rank-1 `fourier_cp_head@fourier_rank=match`, sometimes fail to
  train (a dead hidden unit; a product of 8 factors that collapses to a constant): 6 and 5
  of 48 initialisations in an offline check (synthetic task, 8 qubits, 500 steps), against
  0 of 48 for `quantum_head`. Of the other heads checked (8 initialisations each: every
  stage-3 quantum variant, `mlp_head`, `compress_only_head`, rank-2 CP, rank-1 low-rank) only
  rank-1 low-rank failed, once, and the study tunes its rank over 1–8. A control stuck at
  chance would hand the quantum head wins that say nothing about generalisation, so in the
  classification stages these two get three initialisations (`restart=0,1,2`), chosen on
  validation like any hyperparameter; in the offline check validation picked one that
  trained for each of the 11 failures. This favours the controls. The generative arm's
  controls trained from every initialisation and get no restarts.
- **Selection never sees the test set.** Classification: validation examples come from
  SST-2's training split, disjoint from the training subset; SST-2's own validation split is
  the test set. Generative: WikiText validation selects, WikiText test reports.
- **Paired seeds.** Comparisons are per-seed differences: at a seed, both models had the
  same training subset, batch order and shared initial weights, so the difference removes
  subset-to-subset noise. The validation set is the same at every size, so along a learning
  curve only the training data changes.
- **Strongest opponent.** Headline tables compare with the *best* classical model at each
  size, chosen on validation, with Holm correction over the table.
- **Same function class.** RQ1 and RQ2 compare a quantum model only with surrogates of its
  own function class: the same number of qubits, Fourier degree per input, angle
  normalisation, and cross-qubit terms only if the circuit's outputs have them (measured
  once per circuit shape).

Caveat: 200 validation labels is more labelled data than n = 16 itself, so this is an
idealised low-data setting. It is the same for every model, so it does not bias the
comparisons.

## Models

Every name is registered in `models/__init__.py`. Each classification head `xxx_head` has a
generative twin `xxx_adapter_lm` with the same mixer, except `linear_head`, whose generative
counterpart is `bottleneck_adapter_lm`. A name fixes the keys that define the model
(`mixer`, `fourier_mode`, `adapter_type`, and `entangle: false` for the `_noent` models); a
config that sets one of them differently gets a warning, because e.g. `entangle: true` in a
base config would quietly turn `quantum_noent_head` into `quantum_head`.

The compressed heads share a 38,538-parameter compressor and output layer (MiniLM); the
adapters share 170,808 (SmolLM2). The mixer column below is what differs.

**Quantum models**

| name | mixer | mixer parameters |
|---|---|---|
| `quantum_head` / `quantum_adapter_lm` | 8-qubit circuit (QuFeX, 2 layers) | 32 (28 effective, see below) |
| `quantum_noent_head` / `quantum_noent_adapter_lm` | the same circuit with every two-qubit gate removed (no entanglement) | 32 (28) |

**Same-function-class surrogates (RQ1)**

| name | what it is | mixer parameters |
|---|---|---|
| `fourier_head` | a free coefficient on each of the 3⁸ = 6,561 Fourier terms an entangling circuit can produce | 52,496 |
| `fourier_sep_head` | single-qubit terms only, the class of a circuit without entanglement | 136 |

**Regularised or parameter-limited surrogates (RQ2)**, all in `fourier_head`'s function class:

| name | constraint | tuned knob |
|---|---|---|
| `fourier_l2_head` | L2 penalty on the coefficients | `mixer_l2` |
| `fourier_spectral_head` | penalty ∝ (total frequency)² per term: favours simple functions | `fourier_spectral` |
| `fourier_lowrank_head` | coefficient matrix of rank r | `fourier_rank` (1–8) |
| `fourier_cp_head` | CP-factorised coefficients; `fourier_rank: match` picks the rank closest to the circuit's effective parameters (rank 1 = 32 parameters) | `fourier_rank` |

**Practitioner baselines**

| name | what it is |
|---|---|
| `logreg_sk`, `svc_rbf_sk` | scikit-learn logistic regression / RBF-kernel SVM on the full 384-number embedding, regularisation C chosen on validation (the comparisons published for quantum heads) |
| `linear_head` | a linear layer on the full embedding, trained like the heads |
| `bottleneck_adapter_lm` | a standard (Houlsby) adapter D → D/4 → D, without the squeeze to 8 numbers |

**Ablations**

| name | tests | mixer parameters |
|---|---|---|
| `compress_only_head` | cos(angles), no mixer: is it the circuit or just the compression? | 0 |
| `mlp_head` | a small MLP (2n = 16 hidden units) | 280 |
| `mlp_matched_head` | an MLP sized to the circuit's effective parameters: 1 hidden unit | 25 |
| `linear_mixer_head` | cos(Linear(angles)) | 72 |

**Effective parameters.** Not every circuit weight can change the outputs. A Z rotation in
the last layer, followed only by gates that commute with Z (CZ) or map products of Z's to
products of Z's (CNOT) and then the Z measurement, cancels out of every ⟨Z⟩ and never
receives a gradient. Every library circuit has some: QuFeX has 4 of its 32 (28 effective);
QB-Net, strongly-entangling and re-uploading circuits one per qubit (40 of 48 at 8 qubits,
2 layers). Reports show both counts; the Caro scale and the parameter-matched models use
the effective count.

## Circuits and simulators

`circuits/library.py` defines each circuit once, as gates only; `get_circuit(config)`
returns `(qnode, weight_shapes)`.

| `circuit` | encoding | trainable layers | entangler |
|---|---|---|---|
| `qufex_circuit` (default) | H + RZ(x) | RX/RZ and RX/RY blocks (Jain & Kalev 2025) | CZ ring |
| `qbnet_circuit` | RY(x) | U3 (Xu, Zhao & Li 2025) | CNOT ladder |
| `strongly_entangling` | RY(x) | PennyLane `StronglyEntanglingLayers` | built in |
| `reupload_circuit` | RY(x) before every layer | Rot | CNOT ring + long-range CNOTs |

`entangle: false` removes every two-qubit gate. QuFeX and QB-Net are re-implemented from
short descriptions of the circuits, not from the authors' code; if you have the reference
implementations, replace them in `circuits/library.py` (same interface).

**Simulators** (`device`):

| `device` | notes |
|---|---|
| `torch` (study default) | built-in exact simulator (`circuits/torch_sim.py`): runs the same circuit definitions on the GPU, matches PennyLane to 1e-10 including gradients, and is 6–18× faster than `default.qubit` on a CPU (it plans each circuit once and fuses its gates) |
| `default.qubit` | PennyLane's exact simulator (CPU); needed for finite `shots` |
| `lightning.qubit` | PennyLane's faster C++ simulator (`pip install pennylane-lightning`) |
| `ionq.simulator`, `ionq.qpu` | IonQ's cloud (`pip install pennylane-ionq`, set `IONQ_API_KEY`); use `shots` |

`diff_method` defaults to backpropagation on exact `default.qubit`, adjoint on exact
`lightning.*`, and parameter-shift otherwise (finite shots, IonQ). The last two cannot
differentiate a batch with respect to its inputs, which are trained here (they come from
the compressor), so the batch is split into one circuit per example: training with shots
or on IonQ works, at one circuit evaluation per example (times the shift count) per step.

```bash
python train_classifier.py --config configs/sst2_quantum_head.yaml --set device=ionq.simulator shots=1000
```

Train in simulation and evaluate on hardware: the generative adapter needs one circuit per
token, so on hardware it is evaluation-only in practice.

Three circuit facts found while building this:

- **QuFeX with 1 layer has no usable entanglement.** The CZ ring sits right before the
  measurement, and CZ commutes with Z, so the outputs are identical with or without it
  (tested), and its RQ1 surrogate is `fourier_sep_head`. Use ≥ 2 layers.
- **QuFeX starts almost dead.** H + RZ puts every qubit on the equator, so with
  `quantum_init_scale: 0.01` all ⟨Z⟩ ≈ 0 at the start (output std ≈ 0.008, against 0.46
  for QB-Net), which makes results sensitive to learning rate and initialisation. Stage 3
  includes `quantum_head@quantum_init_scale=1.0` to measure this.
- **QuFeX starts unentangled.** Each layer ends with a CZ ring, and CZ·CZ = I, so while the
  rotations between the two rings are near zero the rings cancel: at
  `quantum_init_scale: 0.01` the circuit's states have Meyer–Wallach entanglement ≈ 0 (0.04
  at 0.1, 0.64 at 1.0). Training builds entanglement up (to about 0.3 after the study's 500
  steps, on the synthetic task), and stage 4 reports where the real runs end up
  (`meyer_wallach_trained`). To compare entanglement from an entangled start, stage 3 also
  runs `quantum_head@quantum_init_scale=1.0` against `quantum_noent_head@quantum_init_scale=1.0`.

**Constrained angles.** The compressor ends with a LayerNorm over the 8 pre-angles
(`angle_norm: layer`, the default). It keeps them in tanh's working range, but fixes their
mean and variance, so the angles have 6 free directions, not 8 (4 qubits: 2; 2 qubits:
only signs; 1 qubit: none, with a warning). The circuit and its surrogates see the same
angles, so RQ1 and RQ2 are unaffected, but a comparison across widths is not: 4 qubits keep
2 of 4 directions, 8 keep 6 of 8. Stage 3 also runs `angle_norm=none` for the circuit and
its surrogate to show whether the constraint matters.

## Configuration reference

Configs are YAML files in `configs/`. The study uses `poc_sst2.yaml` and `poc_lm.yaml`;
`sst2_quantum_head.yaml` and `smollm_quantum_adapter.yaml` are single runs with the same
protocol; `smoke_*.yaml` run offline. A key the code does not know (a typo such as
`n_layer`) is warned about, and the sweep refuses one in a model variant or a tuning grid
rather than run the default under a misleading label.

| key | meaning |
|---|---|
| `model` | a registry name (see [Models](#models)); it also sets the keys that define it, and a config overriding one of them is warned about |
| `seed` | fixes the training subset, the batch order and the initialisation |
| `backbone` / `random_backbone` | Hugging Face hub id, or a config dict for an offline random model; `tokenizer`: another tokenizer than the backbone's |
| `dataset.*`, `text_file`, `synthetic` | data source: a Hugging Face dataset (`dataset.name`, `subset`, `text_field`, `label_field`, `train_split`, `eval_split`, and for the generative arm `val_split`; e.g. another classification dataset), a local text file for the generative arm (cut 90/5/5), or offline synthetic data |
| `n_train` | training examples (classification) or 128-token blocks (generative; alias `max_train_blocks`), class-balanced / random per `seed`; `null` = all (minus the validation set) |
| `n_val`, `n_eval`, `max_eval_blocks` | validation size (selection) and test size (`null` = the full split) |
| `n_classes` | classification: number of labels, read from the training data (no need to set it) |
| `pooling`, `max_length`, `dropout` | classification: sentence embedding (`mean`, `cls` or `last` token), tokenizer truncation length (64), dropout on the embedding before the head (0.1) |
| `block_size`, `max_train_eval_blocks`, `grad_clip` | generative: tokens per block (128), training blocks the train loss is measured on (64), gradient-norm clip (1.0) |
| `prompt`, `max_new_tokens` | generative: a greedy sample printed and saved after training (no effect on scores) |
| `circuit`, `n_qubits`, `n_layers`, `entangle` | the circuit (see [Circuits](#circuits-and-simulators)) |
| `angle_norm` | `layer` (default): LayerNorm over the pre-angles (n − 2 free directions); `none`: all n |
| `device`, `shots`, `diff_method` | simulator or hardware |
| `quantum_init_scale` | std of the initial circuit weights |
| `restart` | `0` (default); `k > 0` initialises the trained part (head or adapters) from another random stream at the same seed, keeping data, batch order and frozen backbone; tune over it (`restart=0,1,2`) to give a model several initialisations, chosen on validation |
| `steps`, `eval_every`, `batch_size` | training budget (classification single runs also accept `epochs`; the generative arm accepts `max_steps` for `steps`) |
| `lr`, `mixer_lr`, `weight_decay` | learning rates (everything but the mixer / the mixer; `quantum_lr` is the old name of `mixer_lr`) and AdamW weight decay of the non-mixer weights |
| `mixer_l2`, `fourier_spectral`, `fourier_rank`, `mixer_hidden` | regularisation and size of the classical mixers (`mixer_hidden: match` sizes an MLP to the circuit) |
| `fourier_mode`, `fourier_degree`, `fourier_spectral_power` | Fourier mixers: `tensor`, `separable`, `lowrank` or `cp`; highest frequency per input (default: the circuit's own); the power p of the spectral penalty (default 2) |
| `mixer`, `adapter_type` | set by the model name: `quantum`, `fourier`, `mlp`, `linear` or `identity`; `bottleneck` for the standard adapter |
| `sk_C_grid` / `sk_C` | scikit-learn baselines: the C values tried on validation (default 0.01 … 100), or the one C without a validation set |
| `adapter_layers`, `gate_init` | generative: how many final blocks get an adapter; initial gate (0 = the base model exactly) |
| `torch_dtype` | backbone precision, default `float32` (always passed explicitly: transformers ≥ 5 would otherwise load SmolLM2 in the bfloat16 it is stored in); `float16`/`bfloat16` halve backbone memory, the trained parts stay float32 |
| `unfreeze_last_n` | also train the backbone's last k blocks (off in the study); they are saved with the run's weights |
| `output_dir`, `run_name`, `cache_embeddings`, `cache_dir`, `token_cache_dir`, `use_cache` | where runs, cached embeddings and (generative) tokenized corpora go; `run_name` (default: the model name) starts the saved files' names; `use_cache: false` neither reads nor writes the caches |
| `eval_batch_size`, `encode_batch_size`, `verbose` | batch sizes for evaluation and for embedding the data; progress printing |
| `fallback_on_error` | generative: an adapter whose circuit raises an error passes its input through instead (off; for flaky remote backends) |
| `torch_device` | force a device (`cpu`, `cuda:1`); default: the GPU when PyTorch sees one |

## Code map

```
train_classifier.py  one classification run (also fits the scikit-learn baselines)
train_lm.py          one generative (LM adapter) run
data.py              SST-2 / WikiText loading, validation splits, nested low-data subsets,
                     offline synthetic data
utils.py             config loading (YAML, --set, the known keys), seeding, device,
                     learning-rate groups, saving runs
models/
  __init__.py        model registry, parameter counting, warnings for configs that redefine a model
  mixers.py          every mixer (quantum, Fourier, MLP, …), penalties, the compressor, adapter blocks
  classifiers.py     frozen encoder + head (encode() is cached, head() is trained)
  adapters.py        frozen causal LM + adapters attached with forward hooks
  backbone.py        loading and freezing Hugging Face models, tokenizers, pooling
  state.py           saving and restoring exactly the trained weights
circuits/
  library.py         circuit definitions (gates only; entangle=False drops two-qubit gates)
  __init__.py        registry, get_circuit(), PennyLane devices, Fourier degree,
                     effective parameters and cross-qubit terms (measured per circuit shape)
  torch_sim.py       built-in batched statevector simulator (device: torch)
scripts/
  run_poc.sh         the study's stages
  low_data_sweep.py  models × sizes × seeds → CSV, with tuning, resuming and time estimates
  summarize.py       CSV(s) → report and figures
  diagnose.py        why a trained circuit does or does not help; trainability scan
configs/             study, single-run and offline smoke configs
tests/               offline tests, one file per part of the code (test_circuits.py,
                     test_models.py, test_data.py, test_training.py, test_sweep.py,
                     test_summarize.py, test_diagnose.py, test_pipeline.py)
```

Outputs, all git-ignored: `runs/` (per-run JSON and weights; each tuning trial's JSON under
`trials/`, whose weights are deleted once the chosen trial is copied to the run's own name,
unless `--keep-trial-weights`), `results/` (sweep CSVs, `*.trials.csv` with every tuning
trial, reports, figures), `cache/` (embeddings, tokenized corpora).

## Glossary

| term | meaning here |
|---|---|
| frozen backbone | the pretrained language model, whose weights are never changed |
| head | the small trained classifier on top of the frozen encoder |
| adapter | a small trained block inserted into the frozen language model (here after its last layer), added to its hidden state |
| compressor | the layers that squeeze the hidden state to n_qubits rotation angles |
| mixer | the part that maps the angles to n_qubits outputs: a circuit or a classical stand-in; the only part that differs between compared models |
| qubit, ⟨Z⟩ | a quantum bit; ⟨Z⟩ is the expected value of measuring it, in [−1, 1] |
| entanglement, product state | correlations between qubits that only two-qubit gates create; a circuit without them produces a product state, each qubit on its own |
| cross-qubit terms | parts of a function that multiply different inputs' terms, e.g. cos x₁ · sin x₂; a circuit can only produce them through entanglement |
| Fourier surrogate | a classical model built on the same Fourier terms the circuit can produce |
| function class | the set of functions a model can represent |
| inductive bias | which functions in its class a model finds easy to learn, before seeing data |
| effective parameters | circuit weights the outputs actually depend on |
| validation / test set | data used to choose checkpoints and settings / used only to report the final score |
| seed | the random number that fixes a run's data subset, batch order and initialisation |
| generalisation gap | training score − test score: how much a model overfits |
| Caro scale | √(T log T / N), the generalisation bound for a circuit with T trainable gates and N training examples |
| Holm correction | adjusts p-values for the number of comparisons in a table |
| barren plateau | gradients that vanish exponentially as circuits grow, making them untrainable |
| Meyer–Wallach measure | a number in [0, 1] for how entangled a state is (0 = not at all) |
| nats per token, perplexity | the language-modelling loss (natural-log cross-entropy); perplexity = e^loss |

## Limitations and open issues

- **Not yet run on real data.** Every stage has run end to end through the real loading
  path (tokenizer, `from_pretrained`, `load_dataset`) with tiny stand-in models and SST-2- and
  WikiText-shaped local data, but not with MiniLM, SmolLM2 or the real datasets.
- **SST-2 trains on phrases, evaluates on sentences.** GLUE's SST-2 training split holds the
  treebank's labelled phrases (67k examples from about 8.5k sentences, many only a few
  words long); its validation split is 872 full sentences. Every model sees the same
  subsets, so comparisons are fair, but a 16-example subset is mostly short phrases, and
  absolute accuracies are not comparable with papers that train on full sentences.
- **One dataset per arm.** A second classification dataset would show the result is not
  specific to SST-2; a domain corpus (`text_file:`) would give the generative arm a
  stronger signal, since WikiText is close to SmolLM2's pretraining data.
- **No noise model.** `shots` simulates measurement sampling; gate noise (e.g.
  `default.mixed` with noise channels) is not wired into the circuits.
- **Constrained angles.** The default compressor leaves the circuit n − 2 free input
  directions (6 of 8). Both sides of every RQ1/RQ2 comparison share it, but an absolute
  claim about what 8 qubits can do should cite stage 3's `angle_norm=none` rows.
- **Caro bound proxy.** T is taken as the number of effective circuit parameters, not of
  trainable gates; the scale is not shown for the generative arm, where tokens are not
  independent samples.
- **Multiple comparisons.** Holm correction covers each headline table, not the whole
  report; treat the pairwise tables as exploratory.
- **Choosing the opponent on validation.** A model's validation score is the best of its
  tuning trials, so models with more trials (larger RQ2 grids, restarts) look slightly
  better on validation than they will on test, which can steer the "best classical" choice
  toward a model that is weaker on test. The pairwise tables compare with every classical
  model, so a headline win can be checked against each of them.
- **Simulability.** Up to ~30 qubits these circuits are exactly simulable, so any advantage
  here is about inductive bias and parameter efficiency, not speed.

## Troubleshooting

| symptom | what to do |
|---|---|
| `device: cpu - this PyTorch build has no CUDA support` | install a CUDA build of PyTorch (see [Install](#install-and-first-runs)) |
| `device: cpu - PyTorch sees no CUDA device` | the build has CUDA but finds no GPU: update the NVIDIA driver, or pick a PyTorch build for an older CUDA version |
| CUDA out of memory while embedding | lower `encode_batch_size` (e.g. `--set encode_batch_size=32`) |
| CUDA out of memory in the generative arm | lower `eval_batch_size`; if that is not enough, `batch_size` or `--set torch_dtype=float16` (these two change the protocol, so earlier runs of the stage are redone) |
| a stage stopped part-way | run the same stage again: finished runs are kept (stages 2, 3, 5, 6, 7) |
| `… finished runs were tuned on another grid or run with another config …` | the grid or config changed since those runs; they are redone (keep them with `SWEEP_ARGS=--keep-stale`) |
| `warning: unknown config keys [...]` | a typo in a config or `--set`; the key is ignored |
| `$'\r': command not found` from `run_poc.sh` | the script was checked out with Windows line endings before `.gitattributes` applied; delete `scripts/run_poc.sh` and run `git checkout scripts/run_poc.sh` |
| `stage 5 is compared with stage 2's runs …` | run stage 2 first (likewise stage 7 needs stage 6) |
