"""CPU controls for native constructor forwarding and frozen quality admission."""
import argparse
import ast
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import inference_adk_qat_head_startup as observer
from inference_adk_qat_mtp2_head_quality import invert_config, validate, WORKER

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT/'benchmarks/inference_records/performance/e2b_qat_20261017/preparation'
PREP = HERE/'quality_MTP2_head_FP32_mem96_v801'
NATIVE = HERE/'fp32_head_source_v502_cache/model_executor/layers/logits_processor.py'


class Controls(unittest.TestCase):
    def config(self, rank=0, target=True):
        return NS(parallel_config=NS(data_parallel_rank=rank), model_config=NS(
            dtype='torch.bfloat16', head_dtype='torch.float32' if target else 'torch.bfloat16',
            quantization='compressed-tensors' if target else None,
            hf_config=NS(model_type='CPU_fixture', head_dtype='float32' if target else None)))

    def native(self, config):
        tree = ast.parse(NATIVE.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'LogitsProcessor')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
        cls = ast.ClassDef(name='Captured', bases=[ast.Name(id='object', ctx=ast.Load())],
                           keywords=[], body=[method], decorator_list=[])
        scope = dict(get_current_vllm_config=lambda: config,
                     current_platform=NS(use_all_gather=lambda: True))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                     str(NATIVE), 'exec'), scope)
        return scope['Captured']

    def headers(self):
        rows = []
        for rank in range(6):
            for target in (True, False):
                config = self.config(rank, target)
                processor = self.native(config)(262144, soft_cap=30.)
                row = observer.frame(processor, config); row['pid'] = 100+rank
                rows.append(row)
        return rows

    def parse(self, rows):
        return observer.readback('\n'.join('(EngineCore_DP0 pid=100) '+json.dumps(r) for r in rows),
                                 observer.sha(observer.__file__))

    def test_exact_native_constructor_forwarding(self):
        for target in (True, False):
            for args, kwargs in [((262144,), {}), ((262144, 262143, .5, True, 12.), {}),
                                 ((), dict(vocab_size=262144, scale=2., soft_cap=30.))]:
                config = self.config(target=target); before = deepcopy(config); emitted = []
                processor = self.native(config); reference = processor(*args, **kwargs)
                observer.install(processor, NATIVE, lambda: config, emitted.append)
                actual = processor(*args, **kwargs)
                self.assertEqual(vars(actual), vars(reference)); self.assertEqual(config, before)
                self.assertEqual(len(emitted), 1)
                self.assertEqual(emitted[0]['actual_head_dtype'], str(config.model_config.head_dtype))

    def test_native_exception_unchanged_and_no_readback(self):
        config = self.config(); processor = self.native(config); emitted = []
        observer.install(processor, NATIVE, lambda: config, emitted.append)
        with self.assertRaises(TypeError): processor(262144, unknown=True)
        self.assertEqual(emitted, [])

    def test_original_result_identity_and_argument_identity(self):
        token, result = object(), object(); calls = []
        config = self.config()
        class Processor:
            def __init__(self, *args, **kwargs):
                calls.append((args, kwargs)); self.head_dtype = 'torch.float32'
                self.vocab_size, self.scale, self.soft_cap = 262144, 1., 30.
                return result
        observer.install(Processor, NATIVE, lambda: config, lambda row: None)
        self.assertIs(Processor.__init__(object.__new__(Processor), token, x=token), result)
        self.assertIs(calls[0][0][0], token); self.assertIs(calls[0][1]['x'], token)

    def test_changed_native_source_rejected_before_patch(self):
        processor = self.native(self.config()); original = processor.__init__
        with self.assertRaises(ValueError):
            observer.install(processor, __file__, lambda: self.config(), lambda row: None)
        self.assertIs(processor.__init__, original)

    def test_actual_six_rank_pair_parser(self):
        self.assertTrue(self.parse(self.headers())['actual_target_FP32_draft_BF16_all_six'])

    def test_incomplete_wrong_dtype_source_rank_or_worker_rejected(self):
        changes = [lambda rows: rows.pop(), lambda rows: rows.append(deepcopy(rows[0])),
            lambda rows: rows[0].update(actual_head_dtype='torch.bfloat16'),
            lambda rows: rows[1].update(configured_head_dtype='torch.float32'),
            lambda rows: rows[0].update(observer_source_sha256='0'*64),
            lambda rows: rows[0].update(constructor_source_sha256='0'*64),
            lambda rows: rows[0].update(rank=7), lambda rows: rows[0].update(pid=999),
            lambda rows: rows[0].update(quantization=None), lambda rows: rows[0].update(soft_cap=20.),
            lambda rows: rows[2].update(rank=0), lambda rows: rows[1].update(quantization='fp8')]
        for change in changes:
            rows = self.headers(); change(rows)
            with self.subTest(change=change), self.assertRaises(ValueError): self.parse(rows)

    def test_exact_config_inversion_and_rejection(self):
        before = json.loads((HERE/'quality_MTP2_native_control_v692/prepared_sources/run-config.json').read_text())
        actual = json.loads((PREP/'prepared_sources/run-config.json').read_text())
        self.assertEqual(invert_config(actual, before), before)
        for change in [lambda c: c.update(gpu_memory_utilization=.97),
            lambda c: c.update(data_parallel=5),
            lambda c: c['vllm_extra_args'].extend(['--enforce-eager']),
            lambda c: c['vllm_extra_args'].__setitem__(c['vllm_extra_args'].index('--hf-overrides')+1,
                                                     '{"head_dtype":"float32"}'),
            lambda c: c['vllm_extra_args'].__setitem__(c['vllm_extra_args'].index(WORKER), 'other.Worker')]:
            config = deepcopy(actual); change(config)
            with self.subTest(change=change), self.assertRaises(ValueError): invert_config(config, before)

    def test_prepared_candidate_and_unchanged_original_native_gates(self):
        spec = json.loads((PREP/'run_spec.json').read_text()); validate(spec)
        for key in ('quality', 'batch_size_per_gpu', 'compile_cache'):
            changed = deepcopy(spec); changed[key] = None
            with self.subTest(key=key), self.assertRaises(ValueError): validate(changed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Controls))
    args.output.mkdir(exist_ok=False, parents=True)
    (args.output/'completion.json').write_text(json.dumps(dict(passed=result.wasSuccessful(), tests=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), CUDA_initialized=False), indent=2)+'\n')
    raise SystemExit(not result.wasSuccessful())
