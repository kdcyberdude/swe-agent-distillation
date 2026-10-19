"""CPU fixtures for the real native-export methods, with no model or CUDA."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

state_module = ModuleType('inference_e2b_native_state')
state_module.E2BNativeStateProbe = type('E2BNativeStateProbe', (), {})
sys.modules.setdefault(state_module.__name__, state_module)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'integration_v4'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'model_gelu_v52'))
export_spec = importlib.util.spec_from_file_location('native_export_v55_test', Path(__file__).with_name('native_export.py'))
native_export = importlib.util.module_from_spec(export_spec)
export_spec.loader.exec_module(native_export)

ROOT = Path(__file__).resolve().parents[5]


class Array:
    def __init__(self, value):
        self.value = value

    def detach(self):
        return self

    def to(self, *, device):
        assert device == 'cpu'
        return self

    def tolist(self):
        return self.value

    def __getitem__(self, index):
        return self if isinstance(index, slice) else Array(self.value[index])


class ModelState:
    def __init__(self, metadata):
        self.metadata = metadata
        self.calls = []
        self.error = None

    def prepare_attn(self, *args, **kwargs):
        if self.error is not None:
            raise self.error
        self.calls.append((args, kwargs))
        return self.metadata


class Tests(unittest.TestCase):
    def fixture(self):
        impl_type = type('NativeAttention', (), {'__module__': native_export.BACKEND,
            'forward': lambda self, *args: args})
        layers = []
        metadata = {}
        for i in range(35):
            name = f'language_model.model.layers.{i}.self_attn.attn'
            d = 512 if i % 5 == 4 else 256
            attention = SimpleNamespace(layer_name=name, impl=impl_type(), kv_cache=SimpleNamespace(shape=(128, 1, 16, 2 * d)))
            layers.append(SimpleNamespace(self_attn=SimpleNamespace(attn=attention,
                rotary_emb=SimpleNamespace(cos_sin_cache=Array('opaque original RoPE')))))
            metadata[name] = SimpleNamespace(seq_lens=Array([112, 1]), query_start_loc=Array([0, 112, 112]),
                block_table=Array([[2, 6, 1, 5, 3, 7, 9], [0] * 7]))
        text = SimpleNamespace(layers=layers, named_parameters=lambda: [], named_buffers=lambda: [])
        state = ModelState(metadata)
        worker = native_export.E2BNativePrefillExport()
        worker.model_runner = SimpleNamespace(model_state=state)
        worker.get_model = lambda: SimpleNamespace(language_model=SimpleNamespace(model=text))
        worker.model_config = SimpleNamespace(model=str(ROOT / 'models/gemma-4-E2B-it'))
        worker.cache_config = SimpleNamespace(gpu_memory_utilization=.8)
        worker.scheduler_config = SimpleNamespace(max_num_seqs=6, max_num_batched_tokens=2048)
        worker.use_v2_model_runner = True
        worker.e2b_native_identity = lambda: dict(tensor_parallel=1, pipeline_parallel=1, dtype='torch.bfloat16',
            context_length=32768, seed=42, uuid='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
            data_parallel=1, quantization=None, enforce_eager=False, prefix_caching=False,
            fast_prefill=False, cache_dtype='auto')
        with patch.dict('os.environ', VLLM_ENABLE_V1_MULTIPROCESSING='0'), patch.object(native_export, 'validate_raw_state', return_value={}):
            result = worker.e2b_export_arm([2] * 112, 'opaque CPU state fixture')
        self.assertTrue(result['armed'])
        return worker, state, text

    def torch_fixture(self):
        module = ModuleType('torch')
        module.cuda = SimpleNamespace(synchronize=lambda: None)
        return patch.dict(sys.modules, torch=module)

    def test_host_preparation_preserves_result_identity_and_attention_methods(self):
        worker, state, text = self.fixture()
        forwards = [layer.self_attn.attn.impl.forward.__func__ for layer in text.layers]
        marker = object()
        self.assertIs(state.prepare_attn(marker, for_capture=False), state.metadata)
        self.assertEqual(state.calls, [((marker,), {'for_capture': False})])
        self.assertEqual(forwards, [layer.self_attn.attn.impl.forward.__func__ for layer in text.layers])
        worker._mpk_last_metadata = None
        with self.assertRaisesRegex(ValueError, 'host-prepared'):
            worker.e2b_export_take()
        self.assertEqual(state.prepare_attn.__func__, ModelState.prepare_attn)

    def test_completed_export_uses_all_actual_owner_caches_and_padded_metadata(self):
        worker, state, text = self.fixture()
        state.prepare_attn(object())
        gathered = []
        def pack(cache, plan):
            gathered.append((cache, plan))
            return dict(k='opaque original gathered K', v='opaque original gathered V')
        with self.torch_fixture(), patch.object(native_export, 'pack_native_cache', side_effect=pack):
            result = worker.e2b_export_take()
        self.assertEqual(result['owner_ids'], tuple(range(15)))
        self.assertEqual(len(gathered), 15)
        for i, (cache, plan) in enumerate(gathered):
            self.assertIs(cache, text.layers[i].self_attn.attn.kv_cache)
            self.assertEqual((plan.start, plan.stop, plan.pages[0], plan.pages[-1]), (0, 112, 2, 9))
        self.assertEqual(state.prepare_attn.__func__, ModelState.prepare_attn)
        self.assertIsNone(worker._mpk_prepare_owner)

    def test_absent_metadata_restores_before_any_device_import(self):
        worker, state, _ = self.fixture()
        with patch.dict(sys.modules, torch=None), self.assertRaisesRegex(ValueError, 'host-prepared'):
            worker.e2b_export_take()
        self.assertEqual(state.prepare_attn.__func__, ModelState.prepare_attn)

    def test_ambiguous_request_rejects_before_cache_copy_and_restores(self):
        worker, state, _ = self.fixture()
        for row in state.metadata.values():
            row.seq_lens = Array([112, 112])
            row.query_start_loc = Array([0, 112, 224])
        state.prepare_attn(object())
        with self.torch_fixture(), patch.object(native_export, 'pack_native_cache') as pack:
            with self.assertRaisesRegex(ValueError, 'Unique completed'):
                worker.e2b_export_take()
            pack.assert_not_called()
        self.assertEqual(state.prepare_attn.__func__, ModelState.prepare_attn)

    def test_original_preparation_error_propagates_and_missing_export_restores(self):
        worker, state, _ = self.fixture()
        error = RuntimeError('original metadata error')
        state.error = error
        with self.assertRaises(RuntimeError) as raised:
            state.prepare_attn(object())
        self.assertIs(raised.exception, error)
        with self.assertRaisesRegex(ValueError, 'host-prepared'):
            worker.e2b_export_take()
        self.assertEqual(state.prepare_attn.__func__, ModelState.prepare_attn)


if __name__ == '__main__':
    unittest.main()
