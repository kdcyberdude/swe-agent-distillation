"""Default-off V5 continuous reverse prefetch; full Ready V4 context/math retained."""
import hashlib
import importlib.util
import ast
from pathlib import Path

_bw_here = Path(__file__).resolve().parent
_bw_old = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
_bw_new = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'
_bw_component = 'sft31-current-P2P-two-buffer-backward-prefetch-resume-20261010-'
_bw_provider = _bw_here / (_bw_old + 'worker-v4.py')
if hashlib.sha256(_bw_provider.read_bytes()).hexdigest() != 'bc585bb093fcb2146c28e7a6a8a7832a9a14c560a0cd23555e7736a9bc60b645':
    raise ValueError('Frozen complete Ready V4 provider')
_bw_spec = importlib.util.spec_from_file_location('frozen_ready_V4_for_reverse_prefetch', _bw_provider)
_ready_v4 = importlib.util.module_from_spec(_bw_spec); _bw_spec.loader.exec_module(_ready_v4)
validate_mount_transition = _ready_v4.validate_mount_transition
_mount_refs, _mount_pinned = _ready_v4._mount_refs, _ready_v4._mount_pinned
_scope_v2 = _ready_v4._scope_v3._scope_v2  # Retained actual missing-Scope failure control.
_backward_refs = {
    'component_source_proof': dict(path=str(_bw_here / (_bw_component + 'proof-v1.json')), bytes=75311,
        sha256='ab42c9d7038fae770238bb170f985c6a905e0845fdf3d0ee768cac2480689747'),
    'component_independent_review': dict(path=str(_bw_here / (_bw_component + 'independent-review-v1.json')), bytes=13494,
        sha256='e6b5e07cd538db5e6458f83a2c8a0fd30b7027233eeb32d5e7a3ac2243542e83'),
    'ready_V4_source_proof': dict(path=str(_bw_here / (_bw_old + 'proof-v4.json')), bytes=22010,
        sha256='e555c3fc5ffb8ecef8ae3d338ccea6b11f042c62a4e80394dd89085c7f23e05c'),
    'ready_V4_independent_review': dict(path=str(_bw_here / (_bw_old + 'independent-review-v4.json')), bytes=26400,
        sha256='a1aa7e494abfe29826bfcd2fb3f7e115468ebc1649e5d79085bbfe2dde080f80')}


def validate_backward_transition(plan, earned=None, review=None):
    require(plan['backward_prefetch_prerequisites'] == _backward_refs, 'Exact reviewed reverse-prefetch source prerequisites')
    records = {key: _mount_pinned(value) for key, value in _backward_refs.items()}
    require(records['component_source_proof']['passed'] and records['ready_V4_source_proof']['passed']
            and records['component_independent_review']['source_review_passed']
            and records['ready_V4_independent_review']['source_review_passed'], 'Frozen component and complete Ready V4 source reviews pass')
    mode = plan['sustained_runtime']['mode']
    prior_path = HERE / (_bw_old + f'prepare-{mode}-v4.json')
    prior_sha = {'integration':'45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320',
                 'sustained':'5fe03b0d6de2818f9ac53913fe5866a09dbd7a3b496b0f5b2643eff810934bc4'}
    require(mode in prior_sha and sha(prior_path) == prior_sha[mode], 'Protected original Ready V4 source/workload packet')
    prior = read(prior_path)
    flags = dict(root_admitted=not plan['default_off'], source_review_passed=not plan['default_off'])
    require(plan['two_buffer_prefetch'] == {**prior['two_buffer_prefetch'], **flags,
                'phase':'forward_and_backward', 'phases':['forward','backward'], 'backward_prefetch':True}
            and plan['layer_sharded_binding'] == {**prior['layer_sharded_binding'], **flags, 'backward_prefetch':True},
            'Only exact reviewed reverse phase/opt-in switches; original raw cap and binding contract retained')
    require(plan['checkpoint_identity'] == prior['checkpoint_identity']
            and plan['checkpoint_mount_prerequisites'] == prior['checkpoint_mount_prerequisites'], 'Original Ready V4 earned mount and ledger remain exact')
    permitted = {'schema','prepared_utc','job_label','source_check','source_preparation_verification',
        'source_sha256','root_binding','held_commands','future_queue_schema','declared_earned_field_changes',
        'expected_dynamic_counts','two_buffer_prefetch','layer_sharded_binding','backward_prefetch_prerequisites',
        'default_off','dispatch_allowed','hold_reason','root_source_admission','inner_mlp_replay',
        'centered_attention','fused_attention'}
    require(set(plan) <= set(prior) | {'backward_prefetch_prerequisites','root_source_admission'}
            and all(plan[key] == value for key,value in prior.items() if key not in permitted),
            'All other protected Ready V4 math/corpus/objective/cap/budget fields remain exact')
    require(all(plan[key] == (prior[key] if plan['default_off'] else {**prior[key], **flags}) for key in
                ('inner_mlp_replay','centered_attention','fused_attention'))
            and set(plan['declared_earned_field_changes']) == set(prior['declared_earned_field_changes']) | {'backward_prefetch_prerequisites'}
            and plan['expected_dynamic_counts'] == (counts(6) if mode=='integration' else
                {**prior['expected_dynamic_counts'],'async_gathers':'118*(N+1)','synchronous_gathers':1}),
            'Only explicit reverse prerequisite declaration/counts and reviewed existing opt-in flags')
    if earned is not None:
        require(plan['two_buffer_prefetch'] == {**earned['two_buffer_prefetch'],
                    'phase':'forward_and_backward', 'phases':['forward','backward'], 'backward_prefetch':True}
                and plan['layer_sharded_binding'] == {**earned['layer_sharded_binding'], 'backward_prefetch':True},
                'Explicit admitted ancestor reverse-only transition')
    if review is not None:
        require(review['backward_prefetch_prerequisites'] == _backward_refs, 'Root review binds exact reverse prerequisites')


def _backward_build_binding(runtime):
    baseline = compile_module(seams.binding_source(BINDING1.read_text()), BINDING1,
        'private_reverse_continuous_baseline', {'_sustained_runtime':runtime})
    forward_path = HERE / (P2 + 'binding-v1.py')
    forward_source = seams.change(forward_path.read_text(), (('baseline = old.baseline', 'baseline = _continuous_baseline'),))
    forward = compile_module(forward_source, forward_path, 'private_reverse_continuous_forward_binding', {'_continuous_baseline':baseline})
    component_source = seams.change(BINDING.read_text(), ((
        '_spec = importlib.util.spec_from_file_location("private_frozen_forward_prefetch", OLD)\nold = importlib.util.module_from_spec(_spec)\n_spec.loader.exec_module(old)',
        'old = _continuous_forward_binding'),))
    binding = compile_module(component_source, BINDING, 'private_reverse_continuous_binding', {'_continuous_forward_binding':forward})
    source_provider = load(OWNER, 'frozen_reverse_owner_exact_source')
    owner_source = seams.change(source_provider._rendered, (
        ('len(self.issue_ledger) < 237, "Admitted warm/Adam1 gather bound"',
         'len(self.issue_ledger) < 119 + 118 * 512, "Admitted continuous512 gather bound"'),
        ('len(self.issue_ledger) == 237 and len(self.visits) == 240',
         'len(self.issue_ledger) == 119 + 118 * _sustained_runtime.completed_updates and len(self.visits) == 120 * (_sustained_runtime.completed_updates + 1)'),
        ('self.byte_checks_started == self.byte_checks_returned == 237',
         'self.byte_checks_started == self.byte_checks_returned == 119 + 118 * _sustained_runtime.completed_updates'),
        ('self.gather_calls_started == self.gather_calls_returned == 237',
         'self.gather_calls_started == self.gather_calls_returned == 119 + 118 * _sustained_runtime.completed_updates')))
    owner = compile_module(owner_source, OWNER, 'private_reverse_continuous_owner', {'_sustained_runtime':runtime})
    actual = binding._namespace
    original_load = actual['load']
    def private_load(path, name):
        return owner if Path(path) == OWNER else original_load(path,name)
    actual['load'] = private_load
    binding.continuous_owner = owner
    return binding


_binding_node = next(node for node in ast.parse(_ready_v4._ready_source).body
                     if isinstance(node,ast.FunctionDef) and node.name == 'build_binding')
_binding_source = ''.join(_ready_v4._ready_source.splitlines(keepends=True)[_binding_node.lineno-1:_binding_node.end_lineno])
_bw_source = _ready_v4.seams.change(_ready_v4._ready_source, (
    ("PREFIX = '" + _bw_old + "'", "PREFIX = '" + _bw_new + "'"),
    ("f'prepare-{mode}-v4.json'", "f'prepare-{mode}-v5.json'"),
    ("f'admitted-{mode}-v4.json'", "f'admitted-{mode}-v5.json'"),
    ("PREFIX + 'controller-v4.py'", "PREFIX + 'controller-v5.py'"),
    ("BINDING, OWNER = HERE / (P2 + 'binding-v1.py'), HERE / (P2 + 'candidate-v1.py')",
     "BINDING, OWNER = HERE / (_bw_component + 'binding-v1.py'), HERE / (_bw_component + 'candidate-v1.py')"),
    ("'checkpoint_identity', 'checkpoint_mount_prerequisites'))", "'checkpoint_identity', 'checkpoint_mount_prerequisites', 'backward_prefetch_prerequisites'))"),
    ('async_gathers=59 * passes, synchronous_gathers=60 + 59 * updates,', 'async_gathers=118 * passes, synchronous_gathers=1,'),
    (_binding_source, 'build_binding = _backward_build_binding\n'),
    ("    v4, gpu = route.worker, route.worker.base\n", "    v4, gpu = route.worker, route.worker.base\n    v4.BINDING = BINDING  # Private selected reverse-prefetch factory; original files stay frozen.\n"),
    ("for key in ('centered_attention', 'fused_attention', 'two_buffer_prefetch'):", "for key in ('centered_attention', 'fused_attention'):"),
    ("    refs = plan['combined_actual_prerequisites']", "    validate_backward_transition(plan, earned, review)\n    refs = plan['combined_actual_prerequisites']")))
exec(compile(_bw_source, __file__ + ':whole_ready_V4_backward_inverse', 'exec'), globals())
