"""Exercise the one-shot decoder CLI without a model or GPU."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

RUN = Path(__file__).resolve().parents[2] / "scripts" / "run.py"
TOKENIZER = """\
class AutoTokenizer:
    @staticmethod
    def from_pretrained(*args, **kwargs):
        return AutoTokenizer()

    def encode(self, text, **kwargs):
        return [999 if text == '<|im_end|>' else 1]

    def decode(self, *args):
        return 'ok'
"""
DECODER = """\
#!/usr/bin/env python3
import os
import struct
import sys

if os.environ['DECODER_CASE'] == 'failure':
    print('model unavailable', file=sys.stderr)
    sys.exit(23)

if os.environ['DECODER_CASE'] == 'kv_env':
    for name in ('LUCE_KV_F16', 'LUCE_KV_Q4', 'LUCE_KV_TQ3'):
        print(f'{name}={os.environ.get(name)}', file=sys.stderr)
    sys.exit(0)

sys.stderr.write('startup diagnostic\\n' * 16384)
sys.stderr.flush()
fd = int(next(arg for arg in sys.argv if arg.startswith('--stream-fd=')).split('=')[1])
os.write(fd, struct.pack('<i', 42))
"""


@unittest.skipUnless(os.name == "posix", "the fake decoder uses POSIX pipe descriptors")
class RunCliTests(unittest.TestCase):
    def run_cli(self, case, *extra_args):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "transformers.py").write_text(TOKENIZER, encoding="utf-8")
            decoder = root / "decoder"
            decoder.write_text(DECODER, encoding="utf-8")
            decoder.chmod(0o755)
            draft = root / "draft.gguf"
            draft.touch()
            env = {k: v for k, v in os.environ.items() if not k.startswith("LUCE_KV_")}
            return subprocess.run(
                [sys.executable, str(RUN), "--raw", "--prompt", "test",
                 "--bin", str(decoder), "--draft", str(draft), *extra_args],
                env={**env, "PYTHONPATH": directory, "DECODER_CASE": case},
                capture_output=True,
                text=True,
                timeout=3,
            )

    def test_decoder_startup_diagnostics_do_not_block_token_output(self):
        result = self.run_cli("verbose")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "ok")
        self.assertEqual(result.stderr.count("startup diagnostic\n"), 16384)
        self.assertIn("generated 1 tokens", result.stderr)

    def test_decoder_error_is_returned_to_the_caller(self):
        result = self.run_cli("failure")
        self.assertEqual(result.returncode, 23)
        self.assertIn("model unavailable", result.stderr)
        self.assertNotIn("[run] generated", result.stderr)

    def test_kv_shorthand_flags_reach_the_decoder(self):
        names = ("LUCE_KV_F16", "LUCE_KV_Q4", "LUCE_KV_TQ3")
        cases = ((None, None), ("--kv-f16", "LUCE_KV_F16"),
                 ("--kv-q4", "LUCE_KV_Q4"), ("--kv-tq3", "LUCE_KV_TQ3"))
        for flag, enabled in cases:
            with self.subTest(flag=flag):
                result = self.run_cli("kv_env", *([flag] if flag else []))
                self.assertEqual(result.returncode, 0, result.stderr)
                for name in names:
                    value = "1" if name == enabled else "None"
                    self.assertIn(f"{name}={value}\n", result.stderr)


if __name__ == "__main__":
    unittest.main()
