#!/usr/bin/env bash
# Research pipeline for the two questions in README "Research questions".
# Each stage writes to results/ and can be rerun alone (sweeps are resumable):
#   bash scripts/run_poc.sh 0   # timing: one run of each head (plan the budget)
#   bash scripts/run_poc.sh 1   # pilot: 1 seed, 2 sizes, no tuning (minutes)
#   bash scripts/run_poc.sh 2   # RQ1 main: quantum vs exact Fourier surrogate + IonQ baselines
#   bash scripts/run_poc.sh 3   # mechanism: circuit / depth / entanglement / width / init
#   bash scripts/run_poc.sh 4   # diagnostics: entanglement, interaction share, Fourier surrogate fit
#   bash scripts/run_poc.sh 5   # RQ2: regularised / parameter-matched surrogates, generalisation gap
# Generative arm (per-token adapters in a frozen SmolLM2-135M, WikiText-2):
#   bash scripts/run_poc.sh 6   # LM-RQ1: quantum adapter vs exact Fourier surrogate + standard adapter
#   bash scripts/run_poc.sh 7   # LM-RQ2: regularised / parameter-matched surrogate adapters
#   bash scripts/run_poc.sh 8   # LM diagnostics: surrogate swapped into the LM, entanglement use
# SEEDS="0 1 2" bash scripts/run_poc.sh 2   # fewer seeds for a quicker first pass
# NS, CFG (and LM_SEEDS, LM_NS, LM_CFG for stages 6-8) can be overridden the same way.
# SWEEP_ARGS="--keep-stale" bash scripts/run_poc.sh 2   # extra flags for the stage's sweep
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-1}"
CFG="${CFG:-configs/poc_sst2.yaml}"
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"   # >= 6 seeds enables the Wilcoxon test
NS="${NS:-16 32 64 128 256 1024}"
LM_CFG="${LM_CFG:-configs/poc_lm.yaml}"
LM_SEEDS="${LM_SEEDS:-0 1 2 3 4}"
LM_NS="${LM_NS:-8 32 128 512}"         # training blocks of 128 tokens: 1k .. 65k tokens
SWEEP_ARGS="${SWEEP_ARGS:-}"
mkdir -p results
# `python` (Git Bash on Windows, venvs, conda); `python3` where only that exists (stock
# Ubuntu / WSL without a venv); PYTHON=/path/to/python to choose another interpreter
PY="${PYTHON:-$(command -v python || command -v python3 || echo python)}"

output_dir() {  # where a config's sweeps save their runs (diagnose.py reads them from there)
  "$PY" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1], encoding="utf-8")).get("output_dir") or "")' "$1"
}
ends() {  # first, middle and last of a list of sizes
  local a=($1); local k=${#a[@]}
  printf "%s\n" "${a[0]}" "${a[$((k / 2))]}" "${a[$((k - 1))]}" | awk '!seen[$0]++' | tr '\n' ' '
}
middle() { local a=($1); echo "${a[$((${#a[@]} / 2))]}"; }
runs_of() {  # saved run JSONs of model $1 at sizes $2 in directory $3
  local n f
  for n in $2; do
    for f in "$3/$1_n${n}_s"*.json; do [[ -e "$f" ]] && echo "$f"; done
  done
  return 0
}

# RQ1 opponents: IonQ-style baselines on the full embedding, generic heads, and the
# exact-function-class Fourier surrogate (+ its separable / ablation variants).
BASELINES="logreg_sk svc_rbf_sk linear_head mlp_head mlp_matched_head fourier_head fourier_sep_head compress_only_head"
QUANTUM="quantum_noent_head quantum_head"
# Same grid for every model, selected per run on the validation split.
TUNE="lr=0.0003,0.001,0.003 mixer_lr=0.001,0.01"
# The smallest classical controls (1-unit MLP, rank-1 CP model) fail to train from some
# initialisations (a dead hidden unit, a collapsed product: 6 and 5 of 48 in an offline check,
# against 0 of 48 for quantum_head), so they get three initialisations, picked on validation
# like any hyperparameter. That favours the controls; to give every model restarts, add
# restart=0,1,2 to TUNE (three times the cost).
RESTARTS="mlp_matched_head:restart=0,1,2 fourier_cp_head@fourier_rank=match:restart=0,1,2"
# RQ2: regularisation strengths / ranks, also selected on validation.
# fourier_cp_head tunes its rank; @fourier_rank=match keeps exactly the circuit's parameter
# budget (the Caro-style few-parameters control), since a spec's own value is never tuned over.
RQ2_MODELS="fourier_l2_head fourier_spectral_head fourier_lowrank_head fourier_cp_head fourier_cp_head@fourier_rank=match mlp_matched_head@mixer_l2=0.001"
# LM runs cost ~100x a head run, so the LM grid is smaller (still identical for every model).
LM_TUNE="mixer_lr=0.001,0.01"
LM_BASELINES="bottleneck_adapter_lm mlp_adapter_lm mlp_matched_adapter_lm fourier_adapter_lm fourier_sep_adapter_lm compress_only_adapter_lm"
LM_QUANTUM="quantum_noent_adapter_lm quantum_adapter_lm"
LM_RQ2_MODELS="fourier_l2_adapter_lm fourier_spectral_adapter_lm fourier_lowrank_adapter_lm fourier_cp_adapter_lm fourier_cp_adapter_lm@fourier_rank=match"
LM_RQ2_GRID="fourier_l2_adapter_lm:mixer_l2=0.0001,0.001,0.01
             fourier_spectral_adapter_lm:fourier_spectral=0.0001,0.001,0.01
             fourier_lowrank_adapter_lm:fourier_rank=1,4
             fourier_cp_adapter_lm:fourier_rank=match,4"
RQ2_GRID="fourier_l2_head:mixer_l2=0.00001,0.0001,0.001,0.01,0.1
          fourier_spectral_head:fourier_spectral=0.00001,0.0001,0.001,0.01,0.1
          fourier_lowrank_head:fourier_rank=1,2,4,8
          fourier_cp_head:fourier_rank=match,2,4,8"

# The sweep of each stage, as a function so stage 0 can estimate it with the same arguments.
sweep2() { "$PY" scripts/low_data_sweep.py --config $CFG --resume --tune $TUNE --tune-model $RESTARTS \
             --models $BASELINES $QUANTUM --n-train $NS --seeds $SEEDS --out results/main.csv $SWEEP_ARGS "$@"; }
# At the default quantum_init_scale (0.01) the 2-layer circuit starts unentangled (its two
# CZ rings cancel while the rotations between them are ~0), so the @quantum_init_scale=1.0
# pair, which starts entangled, compares entanglement without that confound.
sweep3() { "$PY" scripts/low_data_sweep.py --config $CFG --resume --tune $TUNE --tune-model $RESTARTS \
             --set output_dir=runs/poc_mechanism \
             --models quantum_head "quantum_head@n_layers=1" "quantum_head@n_layers=4" \
                      "quantum_head@circuit=qbnet_circuit" "quantum_head@circuit=qbnet_circuit,entangle=false" \
                      "quantum_head@circuit=reupload_circuit" "quantum_head@circuit=reupload_circuit,entangle=false" \
                      "quantum_head@n_qubits=4" "fourier_head@n_qubits=4" "mlp_matched_head@n_qubits=4" \
                      "quantum_head@quantum_init_scale=1.0" "quantum_noent_head@quantum_init_scale=1.0" \
                      "quantum_head@angle_norm=none" "fourier_head@angle_norm=none" \
             --n-train 32 128 --seeds $SEEDS --out results/mechanism.csv $SWEEP_ARGS "$@"; }
# quantum_head@n_layers=4 doubles the circuit's parameters: a Caro-style check of
# whether the quantum generalisation gap grows with parameter count.
sweep5() { "$PY" scripts/low_data_sweep.py --config $CFG --resume --tune $TUNE --tune-model $RQ2_GRID $RESTARTS \
             --models $RQ2_MODELS "quantum_head@n_layers=4" --n-train $NS --seeds $SEEDS \
             --out results/rq2.csv $SWEEP_ARGS "$@"; }
sweep6() { "$PY" scripts/low_data_sweep.py --config $LM_CFG --resume --tune $LM_TUNE \
             --models $LM_BASELINES $LM_QUANTUM --n-train $LM_NS --seeds $LM_SEEDS --out results/lm_main.csv $SWEEP_ARGS "$@"; }
sweep7() { "$PY" scripts/low_data_sweep.py --config $LM_CFG --resume --tune $LM_TUNE --tune-model $LM_RQ2_GRID \
             --models $LM_RQ2_MODELS "quantum_adapter_lm@n_layers=4" --n-train $LM_NS --seeds $LM_SEEDS \
             --out results/lm_rq2.csv $SWEEP_ARGS "$@"; }

case "$STAGE" in
  0)  "$PY" scripts/low_data_sweep.py --config $CFG --set output_dir=null \
        --models $BASELINES $QUANTUM $RQ2_MODELS --n-train 1024 --seeds 0 --out results/timing.csv
      "$PY" scripts/low_data_sweep.py --config $LM_CFG --set output_dir=null \
        --models bottleneck_adapter_lm fourier_adapter_lm quantum_adapter_lm --n-train 512 --seeds 0 \
        --out results/timing_lm.csv
      echo
      echo "Estimated time of each stage on this machine (from the runs above; stages 4 and 8"
      echo "add a few minutes per analysed run). Rows already in a stage's CSV are left out."
      for st in 2 3 5; do echo; echo "stage $st:"; sweep$st --estimate results/timing.csv; done
      for st in 6 7; do echo; echo "stage $st:"; sweep$st --estimate results/timing_lm.csv; done ;;
  1)  "$PY" scripts/low_data_sweep.py --config $CFG --set steps=300 output_dir=runs/pilot \
        --models $BASELINES $QUANTUM --n-train 32 256 --seeds 0 --out results/pilot.csv
      "$PY" scripts/summarize.py results/pilot.csv --out results/pilot ;;
  2)  sweep2
      "$PY" scripts/summarize.py results/main.csv --out results/main ;;
  3)  sweep3
      # pooled with stage 2 when it exists: the variants then meet the real baselines and the
      # 8-qubit Fourier surrogate (its quantum_head rows are replaced by this stage's, same config)
      if [[ -f results/main.csv ]]; then POOL=results/main.csv; else POOL=; fi
      "$PY" scripts/summarize.py $POOL results/mechanism.csv --out results/mechanism ;;
  4)  # Includes the Fourier surrogate: can a classical model in the circuit's exact basis,
      # fitted to the trained circuit (oracle) or to the training points only (data), replace it?
      # Runs of stage 2 at the smallest, middle and largest n_train.
      RUNS=$(output_dir "$CFG")
      mapfile -t FILES < <(runs_of quantum_head "$(ends "$NS")" "$RUNS"; runs_of quantum_noent_head "$(middle "$NS")" "$RUNS")
      [[ ${#FILES[@]} -gt 0 ]] || { echo "no saved quantum_head runs in '$RUNS': run stage 2 first"; exit 1; }
      "$PY" scripts/diagnose.py run "${FILES[@]}" --out results/diagnostics.json
      "$PY" scripts/diagnose.py scan --qubits 2 4 6 8 10 12 --layers 1 2 4 --out results/grad_scan.csv ;;
  5)  # RQ2 (needs stage 2): pooled with results/main.csv so quantum runs are reused.
      [[ -f results/main.csv ]] || { echo "stage 5 is compared with stage 2's runs (results/main.csv): run stage 2 first"; exit 1; }
      sweep5
      "$PY" scripts/summarize.py results/main.csv results/rq2.csv --out results/rq2 ;;
  6)  sweep6
      "$PY" scripts/summarize.py results/lm_main.csv --out results/lm_main ;;
  7)  # needs stage 6; pooled so the quantum runs are reused
      [[ -f results/lm_main.csv ]] || { echo "stage 7 is compared with stage 6's runs (results/lm_main.csv): run stage 6 first"; exit 1; }
      sweep7
      "$PY" scripts/summarize.py results/lm_main.csv results/lm_rq2.csv --out results/lm_rq2 ;;
  8)  RUNS=$(output_dir "$LM_CFG")
      LAST="${LM_NS##* }"
      mapfile -t FILES < <(runs_of quantum_adapter_lm "$(ends "$LM_NS")" "$RUNS"; runs_of quantum_noent_adapter_lm "$LAST" "$RUNS")
      [[ ${#FILES[@]} -gt 0 ]] || { echo "no saved quantum_adapter_lm runs in '$RUNS': run stage 6 first"; exit 1; }
      "$PY" scripts/diagnose.py run "${FILES[@]}" --out results/lm_diagnostics.json ;;
  *)  echo "usage: $0 {0|1|2|3|4|5|6|7|8}"; exit 1 ;;
esac
