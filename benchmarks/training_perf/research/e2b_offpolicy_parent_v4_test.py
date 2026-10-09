"""Focused CPU collector/context repair checks; no actor, Docker or GPU."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import e2b_offpolicy_parent_v4 as entry


class CombinedEntry(unittest.TestCase):
    def test_private_exact_context_changes_only_ceiling_and_error(self):
        code = entry.context_source().replace('context != 32768:', 'context != 65536:').replace(
            'E2B exact-token mode requires a 32,768-token context',
            'Lab exact-token mode requires a 65,536-token context')
        self.assertEqual(ast.dump(ast.parse(code)), ast.dump(ast.parse(entry.CONTEXT.read_text())))
        options = dict(model='E2B', tokenize_base='http://unused/v1', run_dir=Path('/unused'),
            mode='summary', max_output_tokens=512, threshold=16384, summary_max_tokens=512,
            temperature=1., top_p=1., seed=7, tool_schema=None, prepare_messages=lambda x:x,
            model_query=None, summary_query=None, lab_exact_ceiling=True)
        manager = entry.context_class()(context=32768, **options)
        self.assertEqual((manager.context, manager.safety_margin, manager.max_output_tokens), (32768, 0, 512))
        self.assertEqual(manager.tokenize_url, 'http://unused/tokenize')
        with self.assertRaisesRegex(ValueError, '32,768'):
            entry.context_class()(context=65536, **options)
        self.assertNotIn('torch', sys.modules)

    def test_collector_command_only_uses_agent_environment(self):
        runtime = entry.prepared(); calls = []; identity = {'current':'actual'}
        globals_ = runtime.Parent._collect.__globals__
        original_python = globals_['PYTHON']
        self.assertEqual(original_python, entry.ROOT/'benchmarks/.venv/bin/python')
        with tempfile.TemporaryDirectory() as temporary:
            parent = object.__new__(runtime.Parent)
            parent.output = Path(temporary); parent.runtime_packet = Path('/unused-packet')
            parent.token = 'owned-test'; parent.attempts = []; parent.container_closures = []; parent.packet = {}
            parent.spawn = lambda command, cores, gpu, label: calls.append((command,cores,gpu,label)) or object()
            parent.wait = lambda *args: None
            record = {'attempt_index':0, 'cycle_id':'test', 'actor_identity':identity}
            with patch.dict(globals_, read=lambda path:record, cleanup_containers=lambda *args:[],
                            learner=SimpleNamespace(preflight=lambda *args:None)):
                self.assertEqual(parent._collect(0,identity,'test'), record)
        self.assertEqual(calls[0][0][0], str(entry.COLLECTOR_PYTHON))
        self.assertEqual(calls[0][0][1], str(Path(entry.__file__).resolve()))
        self.assertEqual(calls[0][1:], ([12,13],None,'collector0'))
        self.assertIs(runtime.main.__globals__['_offpolicy_collect'], entry.collector_run)
        self.assertEqual(globals_['PYTHON'], original_python)
        self.assertNotIn('torch', sys.modules)

    def test_actual_agent_env_preflight_is_machine_json_and_cpu_only(self):
        packet = entry.HERE/'e2b-offpolicy-current-cycle-v3-packet.json'
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES':'', 'OMP_NUM_THREADS':'2', 'MKL_NUM_THREADS':'2',
               'LITELLM_LOCAL_MODEL_COST_MAP':'True', 'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1'}
        result = subprocess.run([str(entry.COLLECTOR_PYTHON), str(Path(entry.__file__).resolve()), '--cpu-preflight'],
            input=packet.read_text(), capture_output=True, text=True, timeout=30, env=env, check=True)
        report = json.loads(result.stdout)
        self.assertEqual(report['status'], 'CPU_runner_preflight_pass')
        self.assertEqual(report['python'], str(entry.COLLECTOR_PYTHON))
        self.assertEqual(report['context'], 32768)
        self.assertFalse(report['Torch_imported'])
        self.assertEqual(report['model_HTTP_Docker_GPU_calls'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
