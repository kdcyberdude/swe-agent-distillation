"""Actual staged finish ordering, never-admitted aborts and preserved V5 guards."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import native_current_head_scheduler_finish_v1 as finish

EXECUTED = 'chatcmpl-be7232b2e4ef4aa1-89674fee'
QUEUED = 'chatcmpl-bc5ce59d9fe568a2-8fa620ed'


class SchedulerFinishChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=finish.source.LAB / 'experiments', prefix='CPU-SCHEDULER-FINISH-')
        self.artifact = Path(self.temp.name)
        (self.artifact / 'resident').mkdir(mode=0o700)
        self.patches = [patch.object(finish, '_artifact', self.artifact),
            patch.object(finish, '_manifest_sha256', 'b' * 64),
            patch.object(finish, '_before', finish.frozen.before_request),
            patch.object(finish, '_after', finish.frozen.after_request_finished),
            patch.object(finish.frozen, '_boot_id', return_value='a' * 16),
            patch.object(finish.frozen, 'capture_after_request', return_value={
                'selected_base_identity_unchanged': True, 'selected_tensors': {}, 'quant_samples': {}}),
            patch.dict(os.environ, {'INVOCATION_ID': 'CPU-finish', 'GRPO_LAB_V2_RESIDENT_DIR': str(self.artifact / 'resident')})]
        for active in self.patches:
            active.start()
        path = finish.source.LAB / 'adapters/vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py'
        tree = ast.parse(path.read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'GPUModelRunner')
        function = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'finish_requests')
        namespace = {'SchedulerOutput': NS}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(path), 'exec'), namespace)
        self.actual_staged_finish = namespace['finish_requests']

    def tearDown(self):
        for active in reversed(self.patches):
            active.stop()
        self.temp.cleanup()

    def runner(self, rank):
        record = {'schema_version': 1, 'pid': os.getpid(), 'pp_rank': rank, 'boot_id': 'a' * 16,
            'invocation_id': 'CPU-finish', 'policy_version': 'base', 'loaded_lora_adapter_ids': []}
        runner = NS(_grpo_resident_identity_v5=record, req_states=NS(req_id_to_index={}),
            lora_manager=NS(list_adapters=lambda: []), sampler=None, pooling_runner=None, removed=[])
        def remove(native):
            runner.removed.append(native); return runner.req_states.req_id_to_index.pop(native, None) is not None
        runner._remove_request = remove
        return runner

    def admit(self, runner, native=EXECUTED):
        request = NS(req_id=native, lora_request=None, prompt_token_ids=[1, 2], sampling_params=None)
        finish.before_request(runner, request, native)
        runner.req_states.req_id_to_index[native] = 0

    def test_actual_sorted_two_finished_IDs_on_all3PP_keep_executed_original_finish(self):
        for rank in range(3):
            with patch.object(finish.frozen, '_rank', return_value=rank):
                runner = self.runner(rank); self.admit(runner)
                # Exact original failure: the queued ID sorts before the admitted one.
                with self.assertRaisesRegex(ValueError, 'post-request native process/request identity'):
                    finish._after(runner, QUEUED)
                scheduler = NS(finished_req_ids={EXECUTED, QUEUED}, preempted_req_ids=set())
                with patch.object(finish.frozen, 'after_request_finished', finish.after_request_finished):
                    self.actual_staged_finish(runner, scheduler)
                self.assertEqual(runner.removed, sorted([EXECUTED, QUEUED]))
                executed_digest = hashlib.sha256(EXECUTED.encode()).hexdigest()
                queued_digest = hashlib.sha256(QUEUED.encode()).hexdigest()
                post = self.artifact / 'resident' / f'post-request-pp{rank}-{os.getpid()}-{executed_digest}.json'
                self.assertEqual(json.loads(post.read_text())['event'], 'selected_base_unchanged_after_native_finish')
                audit = self.artifact / 'resident' / f'never-admitted-finish-pp{rank}-{os.getpid()}-{queued_digest}.json'
                self.assertFalse(json.loads(audit.read_text())['policy_density_or_completion_qualified'])
                self.assertFalse((audit.parent / f'post-request-pp{rank}-{os.getpid()}-{queued_digest}.json').exists())

    def test_admitted_wrong_identity_and_model_capture_failures_propagate_unchanged(self):
        with patch.object(finish.frozen, '_rank', return_value=0):
            runner = self.runner(0); self.admit(runner)
            runner._grpo_request_id_v5 = 'wrong'
            with self.assertRaisesRegex(ValueError, 'post-request native process/request identity'):
                finish.after_request_finished(runner, EXECUTED)
            runner._grpo_request_id_v5 = EXECUTED
            with patch.object(finish.frozen, 'capture_after_request', side_effect=RuntimeError('actual model proof failed')):
                with self.assertRaisesRegex(RuntimeError, 'actual model proof failed'):
                    finish.after_request_finished(runner, EXECUTED)

    def test_absent_tracking_with_worker_state_or_receipt_cannot_be_skipped(self):
        with patch.object(finish.frozen, '_rank', return_value=0):
            runner = self.runner(0); runner.req_states.req_id_to_index[QUEUED] = 0
            with self.assertRaisesRegex(ValueError, 'worker admission'):
                finish.after_request_finished(runner, QUEUED)
            runner.req_states.req_id_to_index.clear()
            digest = hashlib.sha256(QUEUED.encode()).hexdigest()
            (self.artifact / 'resident' / f'request-pp0-{os.getpid()}-{digest}.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'native request receipt'):
                finish.after_request_finished(runner, QUEUED)

    def test_never_admitted_finish_retains_process_nonce_and_internal_ID_guards(self):
        with patch.object(finish.frozen, '_rank', return_value=0):
            runner = self.runner(0)
            runner._grpo_resident_identity_v5['boot_id'] = 'wrong'
            with self.assertRaisesRegex(ValueError, 'resident/process/native identity'):
                finish.after_request_finished(runner, QUEUED)
            runner._grpo_resident_identity_v5['boot_id'] = 'a' * 16
            with self.assertRaisesRegex(ValueError, 'resident/process/native identity'):
                finish.after_request_finished(runner, '_warmup_0_')

    def test_unknown_finish_audit_is_create_only_and_admission_errors_not_tracked(self):
        with patch.object(finish.frozen, '_rank', return_value=0):
            runner = self.runner(0)
            finish.after_request_finished(runner, QUEUED)
            with self.assertRaises(FileExistsError):
                finish.after_request_finished(runner, QUEUED)
            with patch.object(finish, '_before', side_effect=ValueError('request rejected')):
                with self.assertRaisesRegex(ValueError, 'request rejected'):
                    finish.before_request(runner, NS(), EXECUTED)
            self.assertNotIn(EXECUTED, getattr(runner, '_grpo_finish_admitted_ids', set()))

    def test_install_records_actual_callback_epoch_and_preserves_original_functions(self):
        (self.artifact / 'imports').mkdir(mode=0o700)
        manifest = {'id': self.artifact.name, 'unit': 'grpo-lab-cpu-finish.service', 'root_authorized_once': True,
            'current_head_capture': {'enabled': True}, 'source_sha256': {str(path.relative_to(finish.source.ROOT)): finish.source.sha(path)
                for path in (Path(finish.__file__), Path(finish.frozen.__file__))}}
        path = self.artifact / 'manifest.json'; path.write_text(json.dumps(manifest))
        original_read = Path.read_text
        def read(target, *args, **kwargs):
            if target == Path('/proc/self/cgroup'):
                return '0::/grpo-lab-cpu-finish.service\n'
            return original_read(target, *args, **kwargs)
        old_before, old_after = finish.frozen.before_request, finish.frozen.after_request_finished
        with patch.object(finish, '_before', None), patch.object(finish, '_after', None), \
            patch.object(finish.frozen, 'before_request', old_before), patch.object(finish.frozen, 'after_request_finished', old_after), \
            patch.object(Path, 'read_text', read), patch.dict(os.environ, {'GRPO_LAB_CURRENT_HEAD_MANIFEST': str(path),
                'GRPO_LAB_V2_IMPORT_DIR': str(self.artifact / 'imports')}):
            finish.install()
            self.assertIs(finish._before, old_before); self.assertIs(finish._after, old_after)
            row = json.loads((self.artifact / 'imports' / f'scheduler-finish-{os.getpid()}.json').read_text())
            self.assertEqual(row['actor_manifest_sha256'], finish.source.sha(path))
            self.assertEqual(row['original_after']['module'], 'vllm30_v2_resident_hook_v5')
            self.assertTrue(row['admitted_request_finish_unchanged'])
            self.assertFalse(row['never_admitted_finish_density_qualified'])
            with self.assertRaisesRegex(ValueError, 'already installed'):
                finish.install()


if __name__ == '__main__':
    unittest.main()
