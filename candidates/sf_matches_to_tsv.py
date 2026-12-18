#!/usr/bin/env python3
"""Convert SINE-Finder matches (``*-matches.fasta``) to the candidate TSV
consumed by ``predict/build_windows.py``.

Accepts both direct ``SINEFinder.py`` headers::

    >NC_138961.1 R 145032171:145032466 TSD-len=11;...

and ``run_sf_chunked.py`` merged headers::

    >NC_138961.1_145032171-145032466 R 145032171:145032466 TSD-len=11;...

SINE-Finder emits Python 0-based half-open slice coordinates ``start:end``
(``seq[start:end]``), matching ``predict/build_windows.py`` directly.
Duplicate ``(chrom, core_start, core_end, orig_strand)`` records (e.g. from
chunkwise overlap regions) are deduplicated while preserving input order.
"""
import argparse
import re
from pathlib import Path

HDR = re.compile(r'^>(\S+)\s+([RF])\s+(\d+):(\d+)')


def parse_header(line):
    m = HDR.match(line)
    if not m:
        return None
    raw_name, strand, s, e = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
    suffix = f'_{s}-{e}'
    chrom = raw_name[:-len(suffix)] if raw_name.endswith(suffix) and len(raw_name) > len(suffix) else raw_name
    return chrom, s, e, ('-' if strand == 'R' else '+')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--matches', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()

    n = 0
    seen = set()
    with args.matches.open() as fin, args.output.open('w') as fout:
        fout.write('chrom\tcore_start\tcore_end\torig_strand\n')
        for line in fin:
            if not line.startswith('>'):
                continue
            parsed = parse_header(line)
            if parsed is None:
                continue
            if parsed in seen:
                continue
            seen.add(parsed)
            chrom, s, e, strand = parsed
            fout.write(f'{chrom}\t{s}\t{e}\t{strand}\n')
            n += 1
    print(f'{n} candidates -> {args.output}')


if __name__ == '__main__':
    main()
