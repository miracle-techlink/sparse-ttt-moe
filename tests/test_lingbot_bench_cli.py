"""CPU-only CLI/compile-budget tests; never start model or GPU."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest

spec=importlib.util.spec_from_file_location('lingbot_benchmark_cli',
     Path(__file__).resolve().parents[1]/'benchmarks'/'benchmark_lingbot_sampling.py')
bench=importlib.util.module_from_spec(spec);spec.loader.exec_module(bench)

class DynamoLimitTests(unittest.TestCase):
    def parse(self,*args):
        with patch('sys.argv',['bench','--checkpoint','/tmp/ckpt','--output','/tmp/out',*args]):
            return bench.parse_args()
    def fake_torch(self):
        return SimpleNamespace(_dynamo=SimpleNamespace(config=SimpleNamespace(recompile_limit=8,accumulated_recompile_limit=256)))
    def test_default_retains_runtime_default(self):
        args=self.parse();torch=self.fake_torch();limits=bench.configure_dynamo(args,torch)
        self.assertEqual(limits,{'recompile_limit':8,'accumulated_recompile_limit':256})
    def test_explicit_limit_only_changes_requested_setting(self):
        args=self.parse('--dynamo-recompile-limit','32');torch=self.fake_torch()
        self.assertEqual(bench.configure_dynamo(args,torch),{'recompile_limit':32,'accumulated_recompile_limit':256})
    def test_feedback_warmup_options(self):
        self.assertEqual(self.parse().feedback_warmup,0)
        self.assertEqual(self.parse('--feedback-warmup','2','--feedback-repeat','3').feedback_warmup,2)
        with self.assertRaises(SystemExit):self.parse('--feedback-warmup','2')
        with self.assertRaises(SystemExit):self.parse('--feedback-warmup','-1','--feedback-repeat','1')
    def test_invalid_limit_rejected(self):
        with self.assertRaises(SystemExit):self.parse('--dynamo-recompile-limit','0')

if __name__=='__main__':unittest.main()
