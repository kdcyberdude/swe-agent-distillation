"""Actual pinned SamplingParams method, AST-extracted without CUDA imports."""
import ast
import json
from pathlib import Path
import types
from typing import Any
import unittest
ROOT=Path(__file__).resolve().parents[5]

class EffectiveStop(unittest.TestCase):
    def test_actual_native_config_update_has_all_three_stop_ids(self):
        path=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/sampling_params.py'
        module=ast.parse(path.read_text())
        cls=next(n for n in module.body if isinstance(n,ast.ClassDef) and n.name=='SamplingParams')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='update_from_generation_config')
        method.decorator_list=[]
        scope={'Any':Any}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),str(path),'exec'),scope)
        params=types.SimpleNamespace(ignore_eos=False,_eos_token_id=None,_all_stop_token_ids=set(),stop_token_ids=[])
        generation=json.loads((ROOT/'models/gemma-4-E2B-it/generation_config.json').read_text())
        scope['update_from_generation_config'](params,generation,1)
        self.assertEqual(params._all_stop_token_ids,{1,106,50})
        self.assertEqual(set(params.stop_token_ids),{106,50})
        self.assertEqual(params._eos_token_id,1)

if __name__=='__main__':unittest.main()
