#!/usr/bin/env python3
"""Build symmetric-flank gradient windows for v66 inference.

Window = [core_start - F, core_end + F) on the plus strand, 0-based half-open
(the candidate TSV convention: start/end are the old +/-150 window in the same
system, verified against flank_left+seq+flank_right). Minus-strand candidates
are reverse-complemented so every window reads SINE 5'->3'.

FASTA header: {species}|{chrom}_{lo}-{hi}|row{N}   (actual fetched interval,
contig-edge clipped), matching the eval_g05 uid format.
"""
import argparse
import json
from pathlib import Path

RC = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def rc(s):
    return s.translate(RC)[::-1]


def load_genome(path):
    d, name = {}, None
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                name = line[1:].split()[0]
                d[name] = []
            elif name:
                d[name].append(line.strip())
    return {k: "".join(v) for k, v in d.items()}


def read_tsv(path):
    lines = Path(path).read_text().splitlines()
    hdr = lines[0].split("\t")
    return hdr, [dict(zip(hdr, l.split("\t"))) for l in lines[1:] if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--genome", required=True)
    ap.add_argument("--species", required=True)
    ap.add_argument("--flank", type=int, required=True)
    ap.add_argument("--out-fasta", required=True)
    ap.add_argument("--out-manifest", required=True)
    a = ap.parse_args()
    F = a.flank

    g = load_genome(a.genome)
    hdr, rows = read_tsv(a.tsv)
    missing = sorted({r["chrom"] for r in rows if r["chrom"] not in g})
    if missing:
        raise SystemExit(f"chroms missing from genome: {missing[:5]}")

    n_clip_l = n_clip_r = 0
    lens = []
    with open(a.out_fasta, "x") as fa, open(a.out_manifest, "x") as mf:
        mf.write("row\tchrom\tcore_start\tcore_end\torig_strand\tflank\twin_lo\twin_hi\t"
                 "clip_left\tclip_right\tseq_len\n")
        for i, r in enumerate(rows):
            chrom = r["chrom"]
            cs, ce = int(r["core_start"]), int(r["core_end"])
            glen = len(g[chrom])
            lo_raw, hi_raw = cs - F, ce + F
            lo, hi = max(0, lo_raw), min(glen, hi_raw)
            cl, cr = lo_raw != lo, hi_raw != hi
            n_clip_l += cl
            n_clip_r += cr
            plus = g[chrom][lo:hi]
            window = plus if r["orig_strand"] == "+" else rc(plus)
            lens.append(len(window))
            uid = f"{a.species}|{chrom}_{lo}-{hi}|row{i}"
            fa.write(f">{uid}\n")
            for j in range(0, len(window), 100):
                fa.write(window[j:j + 100] + "\n")
            mf.write(f"{i}\t{chrom}\t{cs}\t{ce}\t{r['orig_strand']}\t{F}\t{lo}\t{hi}\t"
                     f"{int(cl)}\t{int(cr)}\t{len(window)}\n")
    lens.sort()
    report = dict(species=a.species, flank=F, n_windows=len(rows),
                  clipped_left=n_clip_l, clipped_right=n_clip_r,
                  min_len=lens[0], median_len=lens[len(lens) // 2], max_len=lens[-1],
                  genome=Path(a.genome).name, tsv=Path(a.tsv).name)
    Path(a.out_manifest).with_suffix(".report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
