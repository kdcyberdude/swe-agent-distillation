"""CPU regression for the actual private gate and effective V2 state bindings."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G / 'adapters'))
sys.path.insert(0, str(G / 'tests'))
import test_BASE_shared_host_cycle_v1 as _v1
import BASE_shared_host_cycle_common_v2 as c
import BASE_shared_host_cycle_worker_v2 as w


class SharedCycleV2CPU(_v1.SharedCycleCPU):
    def setUp(self):
        self._bindings = patch.multiple(_v1, c=c, w=w)
        self._bindings.start()
        self.addCleanup(self._bindings.stop)
        super().setUp()

    def test_real_cache_gate_preserves_exact_original_objects_and_refuses_replacement(self):
        native = c.original.benchmark.storage.native
        native.clear_native_marlin_caches()
        self.assertIs(c._ORIGINAL_CACHE_BINDINGS, c.original._ORIGINAL_CACHE_BINDINGS)
        with patch.object(w, '_SCOPE', {'observer': SimpleNamespace(profile=None)}):
            closed = w.require_cache_closed()
            self.assertTrue(closed['whole_CPU_cache_scope_closed'])
            self.assertTrue(closed['private_packed_CPU_cache_empty'])
            self.assertFalse(closed['shared_backing_released_before_step'])
            with patch.object(native, '_current_layer', lambda *args: None):
                with self.assertRaisesRegex(ValueError, 'released before original clip'):
                    w.require_cache_closed()

    def test_effective_generator_and_sole_step_code_identity(self):
        self.assertIs(w.common, c)
        self.assertIs(w.shared_factory_scope.__wrapped__.__globals__, vars(w))
        self.assertIs(w.shared_factory_scope.__wrapped__.__code__,
            w._previous_worker.shared_factory_scope.__wrapped__.__code__)
        for name in ('_update', '_restore', '_initial_state', 'require_cache_closed', 'run'):
            self.assertIs(getattr(w, name).__globals__, vars(w))
            self.assertIs(getattr(w, name).__code__, getattr(w._previous_worker, name).__code__)
        self.assertIs(c._owned_start.__code__, c._previous_common._owned_start.__code__)
        self.assertIs(c._owned_start.__globals__['preflight'], c.preflight)
        self.assertIs(c._owned_start.__globals__['coordinator_owner_gate'], c.coordinator_owner_gate)
        self.assertIs(c.owned_start.__globals__, vars(c))
        self.assertIs(c._READY, c._previous_common._READY)
        self.assertIs(w.clip_and_step, w.original_update.clip_and_step)

    def test_actual_generator_uses_one_new_scope_and_cleans_on_failure(self):
        import torch
        import shared_frozen_native_provider_v1 as provider_module
        import qat_bf16_recomputed_policy_v25_shared_host_frozen_v1 as factory_module
        from contextlib import nullcontext
        value = torch.ones((1,), dtype=torch.bfloat16)
        specs = {f'CPU_fixture_{index}': {} for index in range(410)}
        provider = SimpleNamespace(plan={'specs': specs}, dense=lambda *args: value,
            prepared=lambda *args: None)
        observer = SimpleNamespace(profile=None)
        factory = SimpleNamespace(CPU_fixture_only=True)
        root = G / 'reports/CPU_fixture_shared_scope'
        manifest = {'resource_request': {'artifact_root': str(root)}, 'shared_backing_plan': {'fixture': 'plan'}}
        key = str(root / 'manifest.json')
        ready = {'fd_links': {}, 'owner': {}, 'build_receipts': {'dense': {'fixture': 'dense'}}}
        dense = {'raw_hashes': {'tensor_sha256': {name: w.tensor_sha(value) for name in specs}}}
        with patch.dict(c._READY, {key: ({}, ready)}), \
                patch.object(provider_module, 'ReadonlySharedProvider', return_value=provider), \
                patch.object(factory_module, 'setup_shared_host_backing', return_value=factory), \
                patch.object(w.shared_backward, 'PreparedObserver', return_value=observer), \
                patch.object(w, 'check_link', side_effect=lambda spec: dense if spec.get('fixture') == 'dense' else {}), \
                patch.object(w.original.benchmark, 'factory25_scope', side_effect=nullcontext):
            self.assertIsNone(w._previous_worker._SCOPE)
            with self.assertRaisesRegex(ValueError, 'CPU fixture scope failure'):
                with w.shared_factory_scope(manifest):
                    self.assertIs(w.current_factory(), factory)
                    self.assertIs(w._SCOPE['provider'], provider)
                    self.assertIsNone(w._previous_worker._SCOPE)
                    w.require_cache_closed()
                    raise ValueError('CPU fixture scope failure')
            self.assertIsNone(w._SCOPE)
            self.assertIsNone(w._previous_worker._SCOPE)


if __name__ == '__main__':
    unittest.main()
