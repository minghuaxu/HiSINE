#!/usr/bin/env python3
"""Regression test for run_pipeline.sh without --tool-bin under `set -u`."""
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PIPELINE = REPO / 'pipeline' / 'run_pipeline.sh'
BASH = shutil.which('bash') or '/bin/bash'

FAKE_PYTHON = '''#!/bin/sh
{
  printf 'CALL'
  for arg in "$@"; do printf ' [%s]' "$arg"; done
  printf '\\n'
} >> "$CALL_LOG"
exit 0
'''


class RunPipelineEmptyToolBinTest(unittest.TestCase):
    def _run(self, extra_args=()):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / 'genome.fa').write_text('>chr1\nACGTACGTACGT\n')
        (root / 'ckpt.pt').write_bytes(b'')
        (root / 'backbone').mkdir()
        (root / 'stub_bin').mkdir()
        stub = root / 'stub_bin' / 'python3'
        stub.write_text(FAKE_PYTHON)
        stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
        calls = root / 'calls.log'
        env = dict(os.environ)
        env['PATH'] = str(root / 'stub_bin') + os.pathsep + env.get('PATH', '')
        env['CALL_LOG'] = str(calls)
        proc = subprocess.run(
            [BASH, str(PIPELINE),
             '--genome', 'genome.fa', '--species', 'human',
             '--out', 'workdir', '--checkpoint', 'ckpt.pt',
             '--backbone', 'backbone', *extra_args],
            cwd=str(root), env=env, capture_output=True, text=True)
        return proc, (calls.read_text() if calls.exists() else ''), root

    def test_readme_command_without_tool_bin(self):
        proc, calls, root = self._run()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('DONE:', proc.stdout)
        self.assertTrue((root / 'workdir').is_dir())
        self.assertNotIn('[]', calls)
        self.assertTrue(any('mmseqs_cluster.py' in line for line in calls.splitlines()))

    def test_tool_bin_is_forwarded_when_given(self):
        proc, calls, _ = self._run(('--tool-bin', '/opt/tool/bin'))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cluster_call = next(line for line in calls.splitlines()
                            if 'mmseqs_cluster.py' in line)
        self.assertIn('[--tool-bin] [/opt/tool/bin]', cluster_call)


if __name__ == '__main__':
    unittest.main()
