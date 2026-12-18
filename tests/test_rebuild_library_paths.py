#!/usr/bin/env python3
"""Regression test for relative paths passed to rebuild_library.py."""
import json
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REBUILD = REPO / 'pipeline' / 'rebuild_library.py'

FAKE_REFINER = '''#!/usr/bin/env python3
import json
import os
import sys

args = sys.argv[1:]
input_path = args[-1]
min_copies = args[args.index('-minTerminalCopies') + 1]
with open('refiner_call.json', 'w') as handle:
    json.dump({'input': input_path, 'exists': os.path.exists(input_path),
               'min_copies': min_copies}, handle)
if not os.path.exists(input_path):
    sys.exit(2)
consensus = 'GGGG' if min_copies == '1' else 'TTTT'
with open(input_path + '.refiner_cons', 'w') as handle:
    handle.write('>cons\\n' + consensus + '\\n')
'''


class RebuildLibraryPathTest(unittest.TestCase):
    def test_relative_output_path_refines_every_cluster(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'workdir'
            run = work / '4_consensus' / 'consensus_run'
            lib = work / '4_consensus' / 'lib'
            (run / 'families' / 'fam2').mkdir(parents=True)
            (run / 'families' / 'fam3').mkdir(parents=True)
            lib.mkdir(parents=True)
            (run / 'families.tsv').write_text(
                'family_id\tcluster_index\tn_input\n'
                'fam2\t0\t2\n'
                'fam3\t1\t3\n')
            for cid in ('fam2', 'fam3'):
                (run / 'families' / cid / 'members.fasta').write_text(
                    '>m1\nACGTACGT\n>m2\nACGTACGT\n')
            (lib / 'final_library.fa').write_text(
                '>SINE_00002\nAAAA\n>SINE_00003\nCCCC\n')
            (lib / 'final_library.fa.rename.map.tsv').write_text(
                'fam2\tSINE_00002\nfam3\tSINE_00003\n')

            fake = root / 'fake_refiner.py'
            fake.write_text(FAKE_REFINER)
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)

            # Relative paths, matching README-style `--out workdir`.
            proc = subprocess.run(
                [sys.executable, str(REBUILD),
                 '--consensus-run', 'workdir/4_consensus/consensus_run',
                 '--refiner', str(fake),
                 '--output', 'workdir/5_library/keep_library.fa'],
                cwd=str(root), capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn('fallback=0', proc.stdout)

            library = (work / '5_library' / 'keep_library.fa').read_text()
            self.assertIn('>SINE_00002\nGGGG\n', library)
            self.assertIn('>SINE_00003\nTTTT\n', library)

            cases = work / '5_library' / 'cases'
            call2 = json.loads((cases / 'fam2_SINE_00002' / 'refiner_call.json').read_text())
            call3 = json.loads((cases / 'fam3_SINE_00003' / 'refiner_call.json').read_text())
            self.assertTrue(call2['exists'])
            self.assertTrue(call3['exists'])
            self.assertEqual(call2['min_copies'], '1')
            self.assertEqual(call3['min_copies'], '2')


if __name__ == '__main__':
    unittest.main()
