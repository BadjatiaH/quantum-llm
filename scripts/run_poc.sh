#!/usr/bin/env bash
# Research pipeline for the two questions in README "Research questions".
# Each stage writes to results/ and can be rerun alone (sweeps are resumable):
#   bash scripts/run_poc.sh 0   # timing: one run of each head (plan the budget)
#   bash scripts/run_poc.sh 1   # pilot: 1 seed, 2 sizes, no tuning (minutes)
#   bash scripts/run_poc.sh 2   # RQ1 main: quantum vs exact Fourier surrogate + IonQ baselines
#   bash scripts/run_poc.sh 3   # mechanism: circuit / depth / entanglement / width / init
#   bash scripts/run_poc.sh 4   # diagnostics: entanglement, interaction share, Fourier surrogate fit
#   bash scripts/run_poc.sh 5   # RQ2: regularised / parameter-matched surrogates, generalisation gap
# SEEDS="0 1 2" bash scripts/run_poc.sh 2   # fewer seeds for a quicker first pass
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-1}"
CFG=configs/poc_sst2.yaml
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"   # >= 6 seeds enables the Wilcoxon test
NS="16 32 64 128 256 1024"
mkdir -p results

# RQ1 opponents: IonQ-style baselines on the full embedding, generic heads, and the
# exact-function-class Fourier surrogate (+ its separable / ablation variants).
BASELINES="logreg_sk svc_rbf_sk linear_head mlp_head mlp_matched_head fourier_head fourier_sep_head compress_only_head"
QUANTUM="quantum_noent_head quantum_head"
# Same grid for every model, selected per run on the validation split.
TUNE="lr=0.0003,0.001,0.003 mixer_lr=0.001,0.01"
# RQ2: regularisation strengths / ranks, also selected on validation.
RQ2_MODELS="fourier_l2_head fourier_spectral_head fourier_lowrank_head fourier_cp_head mlp_matched_head@mixer_l2=0.001"
RQ2_GRID="fourier_l2_head:mixer_l2=0.00001,0.0001,0.001,0.01,0.1
          fourier_spectral_head:fourier_spectral=0.00001,0.0001,0.001,0.01,0.1
          fourier_lowrank_head:fourier_rank=1,2,4,8
          fourier_cp_head:fourier_rank=match,2,4,8"

case "$STAGE" in
  0)  python scripts/low_data_sweep.py --config $CFG --set output_dir=null \
        --models $BASELINES $QUANTUM $RQ2_MODELS --n-train 1024 --seeds 0 --out results/timing.csv ;;
  1)  python scripts/low_data_sweep.py --config $CFG --set steps=300 output_dir=runs/pilot \
        --models $BASELINES $QUANTUM --n-train 32 256 --seeds 0 --out results/pilot.csv
      python scripts/summarize.py results/pilot.csv --out results/pilot ;;
  2)  python scripts/low_data_sweep.py --config $CFG --resume --tune $TUNE \
        --models $BASELINES $QUANTUM --n-train $NS --seeds $SEEDS --out results/main.csv
      python scripts/summarize.py results/main.csv --out results/main ;;
  3)  python scripts/low_data_sweep.py --config $CFG --resume --tune $TUNE \
        --set output_dir=runs/poc_mechanism \
        --models quantum_head "quantum_head@n_layers=1" "quantum_head@n_layers=4" \
                 "quantum_head@circuit=qbnet_circuit" "quantum_head@circuit=qbnet_circuit,entangle=false" \
                 "quantum_head@circuit=reupload_circuit" "quantum_head@circuit=reupload_circuit,entangle=false" \
                 "quantum_head@n_qubits=4" "fourier_head@n_qubits=4" "mlp_matched_head@n_qubits=4" \
                 "quantum_head@quantum_init_scale=1.0" \
        --n-train 32 128 --seeds $SEEDS --out results/mechanism.csv
      python scripts/summarize.py results/mechanism.csv --out results/mechanism ;;
  4)  # Includes the Fourier surrogate: can a classical model in the circuit's exact basis,
      # fitted to the trained circuit (oracle) or to the training points only (data), replace it?
      python scripts/diagnose.py run runs/poc_sst2/quantum_head_n16_s*.json \
                                     runs/poc_sst2/quantum_head_n128_s*.json \
                                     runs/poc_sst2/quantum_head_n1024_s*.json \
                                     runs/poc_sst2/quantum_noent_head_n128_s*.json \
        --out results/diagnostics.json
      python scripts/diagnose.py scan --qubits 2 4 6 8 10 12 --layers 1 2 4 --out results/grad_scan.csv ;;
  5)  # RQ2 (needs stage 2): pooled with results/main.csv so quantum runs are reused.
      # quantum_head@n_layers=4 doubles the circuit's parameters: a Caro-style check of
      # whether the quantum generalisation gap grows with parameter count.
      python scripts/low_data_sweep.py --config $CFG --resume --tune $TUNE --tune-model $RQ2_GRID \
        --models $RQ2_MODELS "quantum_head@n_layers=4" --n-train $NS --seeds $SEEDS --out results/rq2.csv
      python scripts/summarize.py results/main.csv results/rq2.csv --out results/rq2 ;;
  *)  echo "usage: $0 {0|1|2|3|4|5}"; exit 1 ;;
esac
