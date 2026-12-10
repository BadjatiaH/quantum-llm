#!/usr/bin/env bash
# Proof-of-concept pipeline. Each stage writes to results/ and can be rerun alone:
#   bash scripts/run_poc.sh 1     # quick pilot (~minutes)
#   bash scripts/run_poc.sh 2     # main sweep: how big is the advantage? (hours; resumable)
#   bash scripts/run_poc.sh 3     # why: circuit / depth / qubit variants
#   bash scripts/run_poc.sh 4     # diagnostics on saved runs + trainability scan
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-1}"
CFG=configs/poc_sst2.yaml
mkdir -p results

BASELINES="linear_head mlp_head mlp_matched_head fourier_head fourier_sep_head compress_only_head"
QUANTUM="quantum_noent_head quantum_head"

case "$STAGE" in
  1)  # Pilot: one seed, two sizes. Checks the pipeline and gives a first read.
      python scripts/low_data_sweep.py --config $CFG --set epochs=15 \
        --models $BASELINES $QUANTUM --n-train 32 256 --seeds 0 \
        --out results/pilot.csv
      python scripts/summarize.py results/pilot.csv --out results/pilot ;;
  2)  # Main result: advantage vs training-set size, 5 seeds, all baselines.
      python scripts/low_data_sweep.py --config $CFG --resume \
        --models $BASELINES $QUANTUM \
        --n-train 16 32 64 128 256 1024 --seeds 0 1 2 3 4 \
        --out results/main.csv
      python scripts/summarize.py results/main.csv --out results/main ;;
  3)  # Mechanism: does the gain track entanglement, depth, re-uploading, width?
      python scripts/low_data_sweep.py --config $CFG --resume \
        --models quantum_head "quantum_head@n_layers=1" "quantum_head@n_layers=4" \
                 "quantum_head@circuit=qbnet_circuit" "quantum_head@circuit=qbnet_circuit,entangle=false" \
                 "quantum_head@circuit=reupload_circuit" "quantum_head@circuit=reupload_circuit,entangle=false" \
                 "quantum_head@n_qubits=4" "fourier_head@n_qubits=4" "mlp_matched_head@n_qubits=4" \
        --n-train 32 128 --seeds 0 1 2 3 4 \
        --out results/mechanism.csv
      python scripts/summarize.py results/mechanism.csv --out results/mechanism ;;
  4)  # Diagnostics: entanglement, interaction share, saturation, trainability.
      python scripts/diagnose.py run runs/poc_sst2/quantum_head_n32_s*.json \
                                     runs/poc_sst2/quantum_head_n128_s*.json \
                                     runs/poc_sst2/quantum_noent_head_n128_s*.json \
        --out results/diagnostics.json
      python scripts/diagnose.py scan --qubits 2 4 6 8 10 12 --layers 1 2 4 \
        --out results/grad_scan.csv ;;
  *)  echo "usage: $0 {1|2|3|4}"; exit 1 ;;
esac
