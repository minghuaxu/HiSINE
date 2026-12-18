#!/usr/bin/env bash
# HiSINE end-to-end inference pipeline
#
#   1. candidates : SINE-Finder scan of the genome
#   2. windows    : candidate cores +/- flank (default 200 bp)
#   3. predict    : NT-v2 gate/span model decodes at most one SINE span per window
#   4. consensus  : MMseqs2 clustering (0.8/0.8/cov-mode 1) + chain-constrained
#                   Refiner rebuild + singleton removal (n_input >= 2)
#   5. guard      : direct-containment absorption with genome-level verification
#
# Usage:
#   bash pipeline/run_pipeline.sh --genome genome.fa --species human \
#        --checkpoint best.pt --backbone nt_backbone/ --out workdir \
#        [--flank 200] [--tau-gate 0.5] [--threads 8] [--batch-size 8] [--tool-bin /path/to/bin]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GENOME=""; SPECIES=""; CKPT=""; BACKBONE=""; OUT=""; TOOL_BIN=""
FLANK=200; TAU_GATE=0.5; THREADS=8; BATCH=8
while [[ $# -gt 0 ]]; do
  case $1 in
    --genome) GENOME=$2; shift 2;;
    --species) SPECIES=$2; shift 2;;
    --checkpoint) CKPT=$2; shift 2;;
    --backbone) BACKBONE=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --flank) FLANK=$2; shift 2;;
    --tau-gate) TAU_GATE=$2; shift 2;;
    --threads) THREADS=$2; shift 2;;
    --batch-size) BATCH=$2; shift 2;;
    --tool-bin) TOOL_BIN=$2; shift 2;;
    *) echo "unknown arg: $1"; exit 1;;
  esac
done
[[ -n "$GENOME" && -n "$SPECIES" && -n "$CKPT" && -n "$BACKBONE" && -n "$OUT" ]] || { sed -n '2,16p' "$0"; exit 1; }
GENOME="$(cd "$(dirname "$GENOME")" && pwd)/$(basename "$GENOME")"
mkdir -p "$OUT"/{1_candidates,2_windows,3_predict,4_consensus,5_library}
OUT="$(cd "$OUT" && pwd)"

echo "[1/5] SINE-Finder chunked candidates"
python3 "$ROOT/candidates/run_sf_chunked.py" \
  --genome "$GENOME" \
  --sinefinder "$ROOT/candidates/sinefinder/SINEFinder.py" \
  --workdir "$OUT/1_candidates/sf_work" \
  --output "$OUT/1_candidates/matches.fasta" \
  --jobs "$THREADS"
python3 "$ROOT/candidates/sf_matches_to_tsv.py" \
  --matches "$OUT/1_candidates/matches.fasta" --output "$OUT/1_candidates/candidates.tsv"

echo "[2/5] build ${FLANK}-bp flank windows"
python3 "$ROOT/predict/build_windows.py" \
  --tsv "$OUT/1_candidates/candidates.tsv" --genome "$GENOME" --species "$SPECIES" \
  --flank "$FLANK" --out-fasta "$OUT/2_windows/windows.fa" \
  --out-manifest "$OUT/2_windows/windows.manifest.tsv"

echo "[3/5] model prediction (tau_gate=${TAU_GATE})"
python3 "$ROOT/model/predict.py" \
  --checkpoint "$CKPT" --backbone "$BACKBONE" \
  --fasta "$OUT/2_windows/windows.fa" --output "$OUT/3_predict/records.jsonl" \
  --batch-size "$BATCH" --tau-gate "$TAU_GATE"
python3 "$ROOT/predict/extract_spans.py" \
  --windows "$OUT/2_windows/windows.fa" --records "$OUT/3_predict/records.jsonl" \
  --output "$OUT/3_predict/spans.fa" --prefix "$SPECIES"

echo "[4/5] mmseqs clustering + chain-constrained Refiner rebuild"
TOOL_BIN_ARGS=()
[[ -n "$TOOL_BIN" ]] && TOOL_BIN_ARGS=(--tool-bin "$TOOL_BIN")
python3 "$ROOT/postprocess/mmseqs_cluster.py" \
  -i "$OUT/3_predict/spans.fa" -o "$OUT/4_consensus/consensus_run" \
  ${TOOL_BIN_ARGS[@]+"${TOOL_BIN_ARGS[@]}"} \
  --threads "$THREADS" --jobs "$THREADS" --memory-mb 8000 \
  --min-seq-id 0.8 --coverage 0.8 --cov-mode 1 --cluster-mode 2
mkdir -p "$OUT/4_consensus/lib"
python3 "$ROOT/postprocess/rename_fasta_safe.py" \
  -i "$OUT/4_consensus/consensus_run/consensus.fasta" \
  -o "$OUT/4_consensus/lib/final_library.fa" -p "$SPECIES"
python3 "$ROOT/pipeline/rebuild_library.py" \
  --consensus-run "$OUT/4_consensus/consensus_run" \
  --refiner "$ROOT/postprocess/refiner/Refiner" \
  --output "$OUT/5_library/keep_library.fa"

echo "[5/5] containment guard"
python3 "$ROOT/pipeline/guard_library.py" \
  --library "$OUT/5_library/keep_library.fa" --genome "$GENOME" \
  --direct-containment "$ROOT/postprocess/direct_containment.py" \
  --output "$OUT/5_library/final_library.fa"

echo "DONE: $OUT/5_library/final_library.fa"
