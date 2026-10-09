"""Bounded stdlib-only lifetime/admission tests; all positive data is synthetic.

These tests never create runtime qualification or import real torch/models.
"""
import ast
from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


class FakeResult:
    requires_grad = True
    def __init__(self): self.hooks = []
    def register_hook(self, hook): self.hooks.append(hook)
    def backward(self):
        for hook in self.hooks: hook('fake incoming gradient')


@contextmanager
def fake_native():
    torch = ModuleType('torch')
    torch.backends = SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)))
    gemma = ModuleType('transformers.models.gemma4.modeling_gemma4')
    original = object(); gemma.eager_attention_forward = original
    package = ModuleType('transformers.models.gemma4'); package.modeling_gemma4 = gemma
    integration = ModuleType('e2b_attention_candidate_v1_integration')
    integration._active_calls = None
    integration.attention_forward = object()
    @contextmanager
    def installed():
        previous, old = integration._active_calls, gemma.eager_attention_forward
        calls = []; integration._active_calls = calls
        gemma.eager_attention_forward = integration.attention_forward
        try: yield calls
        finally:
            integration._active_calls = previous; gemma.eager_attention_forward = old
    integration.installed_attention = installed
    old = ModuleType('e2b_grpo_native_v3'); old.torch = torch
    old.make_policy = object(); old.objective = object(); old.PRECISION_FLAGS = ()
    old.score_selected_actions = lambda *args, **kwargs: FakeResult()
    old.segment_loss = lambda *args, **kwargs: FakeResult()
    fake_modules = {'torch': torch, 'torch.distributed': ModuleType('torch.distributed'),
        'e2b_grpo_native_v3': old, 'e2b_attention_candidate_v1_integration': integration,
        'transformers': ModuleType('transformers'), 'transformers.models': ModuleType('transformers.models'),
        'transformers.models.gemma4': package, 'transformers.models.gemma4.modeling_gemma4': gemma}
    with patch.dict(sys.modules, fake_modules):
        native = module(HERE/'e2b_grpo_native_v4.py', '_test_native_v4')
        yield native, torch, gemma, integration, original


class ContextTests(unittest.TestCase):
    def test_score_loss_and_backward_require_live_context(self):
        with fake_native() as (native, torch, gemma, integration, original):
            with self.assertRaisesRegex(ValueError, 'Outer FP32'):
                native.score_selected_actions(None, None)
            with native.arithmetic_context():
                score = native.score_selected_actions(None, None)
                loss = native.segment_loss(None, None, 1., compaction_action_count=1, compaction_count=1)
                score.backward(); loss.backward()
            self.assertIs(gemma.eager_attention_forward, original)
            self.assertIsNone(integration._active_calls)
            with self.assertRaisesRegex(ValueError, 'checkpoint replay'): loss.backward()

    def test_tf32_and_registry_change_reject(self):
        with fake_native() as (native, torch, gemma, integration, original):
            torch.backends.cuda.matmul.allow_tf32 = True
            with self.assertRaisesRegex(ValueError, 'TF32'): 
                with native.arithmetic_context(): pass
            torch.backends.cuda.matmul.allow_tf32 = False
            with native.arithmetic_context():
                score = native.score_selected_actions(None, None)
                torch.backends.cuda.matmul.allow_tf32 = True
                with self.assertRaisesRegex(ValueError, 'TF32'): score.backward()
                torch.backends.cuda.matmul.allow_tf32 = False
                gemma.eager_attention_forward = original
                with self.assertRaisesRegex(ValueError, 'Outer FP32'): score.backward()
                gemma.eager_attention_forward = integration.attention_forward

    def test_failure_restores_registry(self):
        with fake_native() as (native, torch, gemma, integration, original):
            with self.assertRaisesRegex(RuntimeError, 'synthetic failure'):
                with native.arithmetic_context(): raise RuntimeError('synthetic failure')
            self.assertIsNone(integration._active_calls)
            self.assertIs(gemma.eager_attention_forward, original)

    def test_core_standalone_training_rejects_missing_context(self):
        core = module(HERE/'e2b-grpo-full-cycle-entry-v5.py', '_test_core_v5')
        with fake_native() as (native, torch, gemma, integration, original):
            with patch.object(core, 'native', return_value=native):
                with self.assertRaisesRegex(ValueError, 'Outer FP32'):
                    core.train_one_group(None, [], None, prepared_sha256='a'*64)


class SourceTests(unittest.TestCase):
    def test_core_math_is_original_after_declared_seams(self):
        old = ast.parse((HERE/'e2b-grpo-full-cycle-entry-v4.py').read_text())
        new = ast.parse((HERE/'e2b-grpo-full-cycle-entry-v5.py').read_text())
        originals = {node.name:node for node in old.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        class Normalize(ast.NodeTransformer):
            def visit_Constant(self, node):
                if isinstance(node.value, str):
                    node.value = node.value.replace('e2b_native_fresh_K6_group_v5', 'e2b_native_fresh_K6_group_v4')
                    node.value = node.value.replace('e2b_grpo_native_resume_v5', 'e2b_grpo_native_resume_v4')
                    node.value = node.value.replace('e2b_grpo_full_cycle_v5', 'e2b_grpo_full_cycle_v4')
                    node.value = node.value.replace('e2b_native_actor_adapter_v5', 'e2b_native_actor_adapter_v4')
                    node.value = node.value.replace('Explicit V4 FP32-attention score/density protocol required', 'Explicit V3 score/density protocol required')
                return node
        for node in new.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name != 'native':
                if node.name == 'train_one_group':
                    node.body = [n for n in node.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                        and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == 'require_arithmetic_context')]
                node = Normalize().visit(node)
                self.assertEqual(ast.dump(node), ast.dump(originals[node.name]), node.name)
        native = next(n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == 'native')
        self.assertIn('arithmetic_context', ast.unparse(native))
        self.assertIn('e2b_grpo_native_v4.py', ast.unparse(native))

    def test_learner_update_restore_body_is_original(self):
        old = ast.parse((HERE/'e2b_full_cycle_learner_v1.py').read_text())
        new = ast.parse((HERE/'e2b_full_cycle_learner_v2.py').read_text())
        source = next(n for n in old.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
        candidate = next(n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == '_run_admitted')
        source.body.pop(0); source.name = '_run_admitted'
        self.assertEqual(ast.dump(source), ast.dump(candidate))
        originals = {n.name:n for n in old.body if isinstance(n, ast.FunctionDef)}
        for n in new.body:
            if isinstance(n, ast.FunctionDef) and n.name in ['represented_state', 'adapter_weights', 'load_adapter', 'state', 'write', 'main']:
                self.assertEqual(ast.dump(n), ast.dump(originals[n.name]), n.name)


class AdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.learner = module(HERE/'e2b_full_cycle_learner_v2.py', '_test_learner_v2')

    def test_actual_failed_chat_rejects_before_reader_or_framework(self):
        failed = HERE.parents[1]/'results/training_perf/gpu_queue/jobs/e2b_actual_chat_FP32_attention_density_v1/independent-chat-density-readout-v1.json'
        packet = {'density_qualification':{'path':str(failed),'sha256':sha(failed)}}
        with patch.object(self.learner, 'reviewed_density', side_effect=AssertionError('reader must not run')):
            with self.assertRaisesRegex(ValueError, 'NEW actual two-chat'):
                self.learner.preflight(packet, {})

    def fixture(self, directory):
        learner = self.learner
        identity = {'arithmetic_mode':learner.ARITHMETIC,'sampler_contract':'e2b_observed_neutral_distribution_v2',
            'head_dtype':'float32','adapter_sha256':'synthetic-adapter'}
        proof = {'schema':'e2b_actual_chat_FP32_attention_independent_readout_v2','status':'two_chat_density_pass',
            'arithmetic_mode':learner.ARITHMETIC,'expected_rows':2,'completed_rows':2,
            'request_max_tokens':512,'thresholds_unchanged':{'mean':.02,'max':.10},
            'realized_FP32_head':{'realized_head_dtype':'torch.float32'},'actor_recipe':{'synthetic':True},
            'actor_recipe_sha256':'synthetic-recipe','adapter_sha256':'synthetic-adapter',
            'runtime_source_sha256':{str(learner.READER):sha(learner.READER)},
            'evidence_sha256':{'synthetic-only':'synthetic-not-runtime'}}
        for key in ['all_actions_captured','engine_terminal_verified','native_density_passed','resident_adapter_verified',
                    'representative_two_chat_density_supported','both_raw_numerical_gates_passed','owned_cleanup_verified']:
            proof[key] = True
        proof['observations'] = [{'mode':mode,'generated_tokens':1,'requested_max_tokens':512,
            'raw_distribution_and_masks_verified':True,'resident_nonzero_adapter_bytes_verified':mode=='adapter'} for mode in ['base','adapter']]
        paths = [Path(learner.__file__),learner.CORE,HERE/'e2b_grpo_native_v4.py',HERE/'e2b_grpo_native_v3.py',
            HERE/'e2b_grpo_native_v2.py',HERE/'e2b_attention_candidate_v1_integration.py',HERE/'e2b_fp32_head_autograd_v1.py',
            HERE/'e2b_stable_selected_logprob_v1.py',learner.ROOT/'benchmarks/resum_training.py',learner.READER]
        path = directory/'synthetic-proof.json'
        packet = {'identity':identity,'qualified_actor_recipe':proof['actor_recipe'],'actor_recipe_sha256':'synthetic-recipe',
            'learner_sequence_max':8192,'cycle_id':'synthetic-no-runtime','source_sha256':{str(p):sha(p) for p in paths},
            'density_reader':{'path':str(learner.READER),'sha256':sha(learner.READER)}}
        document = {'actor_identity':identity,'cycle_id':packet['cycle_id'],'rollouts':[]}
        def publish():
            path.write_text(json.dumps(proof));packet['density_qualification']={'path':str(path),'sha256':sha(path)}
        publish();return proof,packet,document,publish

    def test_bounded_schema_seams_return_one_independent_review(self):
        with tempfile.TemporaryDirectory() as directory:
            proof,packet,document,publish = self.fixture(Path(directory))
            with patch.object(self.learner, 'reviewed_density', return_value=proof) as review:
                self.assertIs(self.learner.preflight(packet,document),proof)
                review.assert_called_once()

    def test_missing_sources_wrong_identity_or_limits_reject(self):
        with tempfile.TemporaryDirectory() as directory:
            proof,packet,document,publish = self.fixture(Path(directory))
            for key,value in [('arithmetic_mode','old-native'),('completed_rows',0),('request_max_tokens',32),('all_actions_captured',False)]:
                initial = proof[key];proof[key] = value;publish()
                with self.assertRaises(ValueError): self.learner.preflight(packet,document)
                proof[key] = initial;publish()
            packet['source_sha256'] = {}
            with self.assertRaisesRegex(ValueError, 'source fingerprint'):self.learner.preflight(packet,document)

    def test_entire_learner_lifetime_failure_ledger_and_restore(self):
        with tempfile.TemporaryDirectory() as directory, fake_native() as (native, torch, gemma, integration, original):
            args = SimpleNamespace(output=Path(directory)/'output', phase='update')
            def execution(*unused):
                args.output.mkdir();native.segment_loss(None,None,1.,compaction_action_count=1,compaction_count=1).backward()
                integration._active_calls.append({'synthetic_only':True})
                raise RuntimeError('synthetic admitted operation failed')
            with patch.object(self.learner,'preflight'),patch.object(self.learner,'core',return_value=SimpleNamespace(native=lambda:native)),patch.object(self.learner,'_run_admitted',side_effect=execution):
                with self.assertRaisesRegex(RuntimeError,'synthetic admitted'):self.learner.run(args,{}, {})
            ledger = json.loads((args.output/'arithmetic-context.json').read_text())
            self.assertFalse(ledger['completed']);self.assertEqual(ledger['attention_calls_observed'],1)
            self.assertIsNone(integration._active_calls);self.assertIs(gemma.eager_attention_forward,original)


if __name__ == '__main__': unittest.main()
