# HiSINE

De novo SINE discovery and family-library construction: structural candidate
generation → Nucleotide Transformer v2 (NT-v2) Integrity gating and base-level
boundary prediction → clustering, consensus reconstruction and redundancy
filtering.

## Pipeline

```
genome ──SINE-Finder──> candidate cores ──+flank──> windows
       ──NT-v2 model (Integrity gate + single-span decode)──> SINE spans
       ──MMseqs2 (0.8/0.8/cov-mode 1)──> clusters
       ──chain-constrained Refiner──> consensus (singletons dropped)
       ──containment guard──> final SINE library
```

## Layout

| Directory | Contents |
|---|---|
| `candidates/` | SINE-Finder (`sinefinder/SINEFinder.py`), chunked runner (`run_sf_chunked.py`), and match converter (`sf_matches_to_tsv.py`) |
| `model/` | NT-v2 inference model (`model.py`, `coarse_fine.py`), data loader (`data.py`), checkpoint/backbone loader (`inference.py`, `safe_nt_backbone_loader.py`), and CLI (`predict.py`) |
| `predict/` | Window construction (`build_windows.py`) and span extraction (`extract_spans.py`) |
| `postprocess/` | `mmseqs_cluster.py`, `build_consensus.py`, chain-constrained `refiner/{Refiner,ChainFilter.pm,MultAln.pm}`, `direct_containment.py`, `rename_fasta_safe.py` |
| `pipeline/` | End-to-end entry point `run_pipeline.sh` plus `rebuild_library.py` / `guard_library.py` |

## Usage

```bash
bash pipeline/run_pipeline.sh \
  --genome genome.fa \
  --species human \
  --out workdir \
  --checkpoint HiSINE_v1.01.pt \
  --backbone NT_raw_50M_v2_multi_species/ \
  --flank 200 \
  --tau-gate 0.75 \
  --threads 8
# final library: workdir/5_library/final_library.fa
```

- Use `--tau-gate 0.5` for target-order-held-out models and `--tau-gate 0.75` for the all-species deployment model (`HiSINE*`).
- Optional `--tool-bin /path/to/bin` can be passed if `mmseqs` or `Refiner` are not on `$PATH`.

## Requirements

- Python ≥ 3.9 with `torch`, `transformers`, `safetensors`, `numpy`; GPU recommended for prediction
- Nucleotide Transformer v2 (50M) backbone: [`NT_backbone.tar.gz`](https://github.com/minghuaxu/HiSINE/releases/tag/v1.01)
- Trained checkpoint: [`HiSINE_v1.01.pt`](https://github.com/minghuaxu/HiSINE/releases/tag/v1.01)
- `blastn` / `makeblastdb` (NCBI BLAST+) and `mmseqs` (MMseqs2) on `$PATH` (or via `--tool-bin`)
- Perl and RepeatMasker/RepeatModeler Perl modules (`RepModelConfig.pm`, `SearchResult.pm`, etc.) for `postprocess/refiner/Refiner`

## Notes

- Inference uses the Integrity gate ($p_{\mathrm{full}} \ge \tau_{\mathrm{full}}$) and retains at most one highest-scoring decoded interval per window.
- The chain-constrained Refiner enforces coordinate-consistent alignments
  (one member-to-reference path, no source-base reuse), which prevents
  dimer-poisoned consensus sequences in mixed monomer/dimer clusters.
- Adaptive terminal support: clusters with ≥3 members refine with
  `-minTerminalCopies 2`, 2-member clusters with `1`.
- The containment guard absorbs a short template only when ≥70% of its genomic
  copies are also full-length copies of the longer template.
