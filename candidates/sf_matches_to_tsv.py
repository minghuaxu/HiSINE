#!/usr/bin/env python3
"""Convert original SINE-Finder matches (``*-matches.fasta``) to the candidate TSV
consumed by ``predict/build_windows.py``.

SINE-Finder header::

    >NC_138961.1_145032171-145032466 R 145032171:145032466 TSD-len=11;...

Output TSV columns: ``chrom  core_start  core_end  orig_strand`` where coordinates
are converted from SINE-Finder's 1-based inclusive range to 0-based half-open
(the build_windows convention).
"""
import argparse
import re
from pathlib import Path

HDR = re.compile(r'^>(\S+)_(\d+)-(\d+)\s+([RF])\s+(\d+):(\d+)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--matches', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()

    n = 0
    with args.matches.open() as fin, args.output.open('w') as fout:
        fout.write('chrom\tcore_start\tcore_end\torig_strand\n')
        for line in fin:
            m = HDR.match(line)
            if not m:
                continue
            chrom, s, e, strand = m.group(1), int(m.group(5)), int(m.group(6)), m.group(4)
            fout.write(f'{chrom}\t{s - 1}\t{e}\t{"-" if strand == "R" else "+"}\n')
            n += 1
    print(f'{n} candidates -> {args.output}')


if __name__ == '__main__':
    main()
