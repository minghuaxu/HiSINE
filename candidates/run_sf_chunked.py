#!/usr/bin/env python3
"""Chunked SINE-Finder: split genome, scan chunks in parallel, merge matches.

Splits each chromosome into CHUNK-bp windows with OVERLAP-bp overlap (matches
lost at split sites are recovered from the neighbouring chunk), runs the
published SINEFinder.py per chunk, then merges: chunk-relative coordinates are
converted back to chromosome coordinates and duplicates are removed.
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def iter_chroms(path):
    name, buf = None, []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if name:
                    yield name, "".join(buf)
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip())
    if name:
        yield name, "".join(buf)


def scan(job):
    cf, sinefinder = job
    out = cf.parent / (cf.stem + "-matches.fasta")
    if out.exists():
        return out
    r = subprocess.run([sys.executable, sinefinder, str(cf)],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, cwd=str(cf.parent))
    if r.returncode != 0:
        raise RuntimeError("chunk %s failed (exit %d): %s" % (cf.name, r.returncode, r.stderr[-300:]))
    if not out.exists():
        raise RuntimeError("chunk %s produced no match file: %s" % (cf.name, out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", required=True)
    ap.add_argument("--sinefinder", required=True)
    ap.add_argument("--workdir", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--chunk", type=int, default=20000000)
    ap.add_argument("--overlap", type=int, default=5000)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    chunks_dir = args.workdir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for chrom, seq in iter_chroms(args.genome):
        step = args.chunk - args.overlap
        for lo in range(0, len(seq), step):
            hi = min(lo + args.chunk, len(seq))
            sub = seq[lo:hi]
            cf = chunks_dir / ("%s_%d.fa" % (chrom, lo))
            if not cf.exists():
                with cf.open("w") as f:
                    f.write(">%s_%d-%d\n" % (chrom, lo, hi))
                    for j in range(0, len(sub), 100):
                        f.write(sub[j:j + 100] + "\n")
            jobs.append((cf, args.sinefinder))
            if hi == len(seq):
                break

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        results = list(ex.map(scan, jobs))

    seen, n = set(), 0
    with args.output.open("w") as merged:
        for out in results:
            if out is None:
                continue
            stem = out.name.replace("-matches.fasta", "")
            chrom_, lo_s = stem.rsplit("_", 1)
            lo = int(lo_s)
            lines = out.read_text().splitlines()
            i = 0
            while i < len(lines):
                if not lines[i].startswith(">"):
                    i += 1
                    continue
                f_ = lines[i][1:].split()
                strand = f_[1] if len(f_) > 1 and f_[1] in ("F", "R") else "F"
                coords = next((t for t in f_ if ":" in t), None)
                if coords is None:
                    i += 1
                    continue
                s_rel, e_rel = coords.split(":")
                cs, ce = lo + int(s_rel), lo + int(e_rel)
                key = (chrom_, cs, ce, strand)
                j = i + 1
                seqbuf = []
                while j < len(lines) and not lines[j].startswith(">"):
                    seqbuf.append(lines[j])
                    j += 1
                if key not in seen:
                    seen.add(key)
                    rest = " ".join(t for t in f_[2:] if ":" not in t and t not in ("F", "R"))
                    merged.write(">%s_%d-%d %s %d:%d %s\n" % (chrom_, cs, ce, strand, cs, ce, rest))
                    merged.write("".join(seqbuf) + "\n")
                    n += 1
                i = j
    print("merged %d matches -> %s" % (n, args.output), flush=True)


if __name__ == "__main__":
    main()
