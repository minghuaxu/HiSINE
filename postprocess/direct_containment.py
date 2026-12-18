#!/usr/bin/env python3
"""Remove directly contained library templates, without connected components.

Run separately for each flank/species library. This does not infer TE identity,
construct a consensus, or count genomic copies. Python >=3.8 and blastn required.
"""
import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys


VERSION = 'direct_containment_v1'
OUTFMT = '6 qseqid sseqid pident length qstart qend sstart send qlen slen bitscore evalue'
DNA = set('ACGTRYSWKMBDHVN')


@dataclass(frozen=True)
class Record:
    identifier: str
    header: str
    sequence: str

    @property
    def length(self):
        return len(self.sequence)


@dataclass(frozen=True)
class SequenceInfo:
    """Length-only metadata for auditing a frozen alignment, not FASTA output."""
    identifier: str
    length: int


@dataclass(frozen=True)
class Thresholds:
    min_identity: float = .80
    min_short_coverage: float = .90
    max_length_ratio: float = .80

    def validate(self):
        for name in ('min_identity', 'min_short_coverage'):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(name + ' must be a fraction in (0, 1]')
        if not math.isfinite(self.max_length_ratio) or not 0 < self.max_length_ratio < 1:
            raise ValueError('max_length_ratio must be a fraction in (0, 1)')


@dataclass(frozen=True)
class Hit:
    short_id: str
    long_id: str
    short_length: int
    long_length: int
    identity_pct: float
    short_coverage: float
    long_coverage: float
    length_ratio: float
    short_start: int
    short_end: int
    long_start: int
    long_end: int
    bitscore: float
    evalue: float
    raw_query: str
    raw_subject: str

    def failed_conditions(self, thresholds):
        failures = []
        if self.identity_pct < 100 * thresholds.min_identity:
            failures.append('identity')
        if self.short_coverage < thresholds.min_short_coverage:
            failures.append('short_coverage')
        if self.length_ratio > thresholds.max_length_ratio:
            failures.append('length_ratio')
        return failures

    def preference(self):
        # Prefer the strongest direct alignment among FINAL retained targets.
        return (-self.bitscore, -self.short_coverage, -self.identity_pct,
                -self.long_length, self.long_id, self.short_start, self.short_end,
                self.long_start, self.long_end, self.raw_query, self.raw_subject)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_fasta(path):
    records = {}
    header = None
    chunks = []

    def finish():
        if header is None:
            return
        identifier = header.split()[0]
        sequence = ''.join(chunks)
        if not sequence:
            raise ValueError('Empty sequence: ' + identifier)
        invalid = set(sequence.upper()) - DNA
        if invalid:
            raise ValueError('Invalid DNA residues in %s: %s' % (identifier, ''.join(sorted(invalid))))
        if identifier in records:
            raise ValueError('Duplicate FASTA ID: ' + identifier)
        records[identifier] = Record(identifier, header, sequence)

    with Path(path).open() as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                finish()
                header, chunks = line[1:], []
                if not header.strip():
                    raise ValueError('Empty FASTA header at line %d' % number)
            else:
                if header is None:
                    raise ValueError('Sequence before FASTA header at line %d' % number)
                chunks.append(''.join(line.split()))
    finish()
    if not records:
        raise ValueError('No FASTA records: ' + str(path))
    return records


def parse_hit(line, id_map):
    fields = line.rstrip('\n').split('\t')
    if len(fields) != 12:
        raise ValueError('Expected 12 BLAST columns, got %d' % len(fields))
    q, s, pid, columns, qs, qe, ss, se, ql, sl, bits, ev = fields
    if q not in id_map or s not in id_map:
        raise ValueError('Unknown BLAST ID: %s / %s' % (q, s))
    qr, sr = id_map[q], id_map[s]
    pid, bits, ev = float(pid), float(bits), float(ev)
    qs, qe, ss, se, ql, sl, columns = map(int, (qs, qe, ss, se, ql, sl, columns))
    if ql != qr.length or sl != sr.length:
        raise ValueError('BLAST/FASTA length mismatch: %s / %s' % (q, s))
    if not all(math.isfinite(x) for x in (pid, bits, ev)) or not 0 <= pid <= 100 or bits < 0 or ev < 0:
        raise ValueError('Invalid BLAST scores')
    if columns <= 0 or not all(1 <= pos <= length for pos, length in
                               ((qs, ql), (qe, ql), (ss, sl), (se, sl))):
        raise ValueError('Invalid BLAST coordinates')
    if qr.identifier == sr.identifier or ql == sl:
        return None
    # Normalize by LENGTH, never assume the BLAST query is the short sequence.
    if ql < sl:
        short, long, al, bl, a1, a2, b1, b2 = qr, sr, ql, sl, qs, qe, ss, se
    else:
        short, long, al, bl, a1, a2, b1, b2 = sr, qr, sl, ql, ss, se, qs, qe
    return Hit(short.identifier, long.identifier, al, bl, pid,
               (abs(a2-a1)+1)/al, (abs(b2-b1)+1)/bl, al/bl,
               a1, a2, b1, b2, bits, ev, qr.identifier, sr.identifier)


def select_representatives(records, hits, thresholds):
    """Only a direct passing HSP to an already retained target permits removal."""
    thresholds.validate()
    candidates = {}
    for hit in hits:
        if hit.short_id not in records or hit.long_id not in records:
            raise ValueError('Hit refers to an unknown sequence')
        if (hit.short_length != records[hit.short_id].length
                or hit.long_length != records[hit.long_id].length
                or hit.short_length >= hit.long_length):
            raise ValueError('Hit length/orientation mismatch')
        if not hit.failed_conditions(thresholds):
            pair = hit.short_id, hit.long_id
            if pair not in candidates or hit.preference() < candidates[pair].preference():
                candidates[pair] = hit
    by_short = {}
    for hit in candidates.values():
        by_short.setdefault(hit.short_id, []).append(hit)
    retained, absorbed = set(), {}
    for identifier in sorted(records, key=lambda name: (-records[name].length, name)):
        eligible = [h for h in by_short.get(identifier, []) if h.long_id in retained]
        if eligible:
            absorbed[identifier] = min(eligible, key=lambda h: h.preference())
        else:
            retained.add(identifier)
    if retained & set(absorbed) or retained | set(absorbed) != set(records):
        raise RuntimeError('Invalid output partition')
    for hit in absorbed.values():
        if hit.long_id not in retained or hit.failed_conditions(thresholds):
            raise RuntimeError('Removal without direct evidence to a final representative')
    return retained, absorbed, candidates


def write_tsv(path, rows, fields):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    thresholds = Thresholds(args.min_identity, args.short_coverage, args.max_length_ratio)
    thresholds.validate()
    source = Path(args.input).resolve()
    source_sha = sha(source)
    records = read_fasta(source)
    executable = shutil.which(args.blastn)
    if not executable:
        raise ValueError('blastn not found; provide --blastn /absolute/path/to/blastn')
    work = Path(args.out_dir).resolve()
    if work.exists() and (not work.is_dir() or any(work.iterdir())):
        raise ValueError('Output directory must be new or empty: ' + str(work))
    work.mkdir(parents=True, exist_ok=True)
    # Stable safe IDs prevent BLAST accession/header parsing from changing IDs.
    id_map = {'DC%08d' % i: records[name] for i, name in enumerate(sorted(records), 1)}
    alignment_input = work / 'alignment_input.fa'
    alignment_input.write_text(''.join('>%s\n%s\n' % (sid, rec.sequence.upper())
                                      for sid, rec in id_map.items()))
    write_tsv(work/'input_mapping.tsv',
              [dict(safe_id=sid, original_id=rec.identifier, length=len(rec.sequence))
               for sid, rec in id_map.items()], ['safe_id', 'original_id', 'length'])
    alignment_output = work/'all_vs_all.tsv'
    command = [executable, '-task', 'blastn', '-word_size', '7', '-dust', 'no',
               '-evalue', '1e-5', '-strand', 'both', '-query', str(alignment_input),
               '-subject', str(alignment_input), '-max_target_seqs', str(max(500, len(records))),
               '-outfmt', OUTFMT, '-out', str(alignment_output)]
    version = subprocess.run([executable, '-version'], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, universal_newlines=True, check=True).stdout.strip()
    manifest = dict(status='running', algorithm=VERSION, input=str(source), input_sha256=source_sha,
                    script_sha256=sha(__file__), thresholds=asdict(thresholds), blastn=executable,
                    blastn_version=version, command=command,
                    coverage_definition='one HSP; inclusive coordinate span / shorter sequence length',
                    scope='One input library. No TE classification, genomic-copy counting, or consensus rebuilding.')
    (work/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    (work/'blastn.log').write_text(completed.stdout + completed.stderr)
    if completed.returncode:
        raise RuntimeError('blastn failed; see ' + str(work/'blastn.log'))
    hits = []
    with alignment_output.open() as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                hit = parse_hit(line, id_map)
            except ValueError as error:
                raise ValueError('BLAST line %d: %s' % (number, error)) from error
            if hit is not None:
                hits.append(hit)
    retained, absorbed, candidates = select_representatives(records, hits, thresholds)
    fields = list(Hit.__dataclass_fields__)
    write_tsv(work/'pairwise_diagnostics.tsv',
              [dict(asdict(h), failed_conditions=';'.join(h.failed_conditions(thresholds))) for h in hits],
              fields+['failed_conditions'])
    write_tsv(work/'candidate_edges.tsv', [asdict(candidates[k]) for k in sorted(candidates)], fields)
    write_tsv(work/'absorbed.tsv', [asdict(absorbed[k]) for k in sorted(absorbed)], fields)
    assignments = [dict(input_template=name,
                        retained_template=absorbed[name].long_id if name in absorbed else name,
                        status='absorbed' if name in absorbed else 'retained') for name in records]
    write_tsv(work/'template_assignments.tsv', assignments,
              ['input_template', 'retained_template', 'status'])
    output = work/'library.fa'
    output.write_text(''.join('>%s\n%s\n' % (rec.header, rec.sequence)
                             for name, rec in records.items() if name in retained))
    observed = read_fasta(output)
    if set(observed) != retained or any(observed[k] != records[k] for k in retained):
        raise RuntimeError('Retained FASTA sequence/header changed unexpectedly')
    if sha(source) != source_sha:
        raise RuntimeError('Input changed during execution')
    manifest.update(status='complete', entries_in=len(records), entries_out=len(retained),
                    absorbed_count=len(absorbed), eligible_direct_pairs=len(candidates),
                    output=str(output), output_sha256=sha(output),
                    alignment_sha256=sha(alignment_output),
                    all_removals_direct_to_final_representative=True,
                    input_unchanged=True, retained_sequences_and_headers_unchanged=True,
                    absorbed=[asdict(absorbed[k]) for k in sorted(absorbed)])
    (work/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(dict(status='complete', entries_in=len(records), entries_out=len(retained),
                          absorbed=manifest['absorbed'], output=str(output)), indent=2))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-i', '--input', required=True, help='One species/flank library FASTA')
    parser.add_argument('-o', '--out-dir', required=True, help='New or empty output directory')
    parser.add_argument('--blastn', default='blastn')
    parser.add_argument('--min-identity', type=float, default=.80, help='Fraction; default 0.80')
    parser.add_argument('--short-coverage', type=float, default=.90, help='Fraction; default 0.90')
    parser.add_argument('--max-length-ratio', type=float, default=.80, help='Short/long; default 0.80')
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print('ERROR: ' + str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
