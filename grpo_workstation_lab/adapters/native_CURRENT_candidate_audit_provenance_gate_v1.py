"""Candidate-only audit provenance gate; unchanged numeric core and full receipts."""
import copy
import json
import math
from pathlib import Path
from types import FunctionType

import native_CURRENT_shared_MLP_stream_runtime_v1 as core

LAB, ROOT = core.LAB, core.ROOT
PACKET = LAB / 'reports/native_CURRENT_candidate_audit_provenance_gate_v1_CPU_readiness.json'
CORE = {'path': str(core.PACKET), 'sha256': '668b9d14d6b0d67e4c6986663f34bcb50a57cb89c33251a16e30c2e85316cb46'}
KIND = 'CURRENT_V6_native_audit_provenance_gate_v1'
POLICY = 'exact_native_semantics_independent_B_C_audit_receipt_bindings'
FIELDS = ('losses', 'grad_norm', 'rounds', 'real_segments', 'parity', 'initial_state', 'prepared_buffers', 'selected_outputs')
COUNTS = (24, 24, 23, 23, 23, 23)


def metadata_gate(manifest):
    side = manifest['metadata_sidecar_provenance']
    core.require(set(side) == {'kind', 'source_packet', 'independent_review', 'comparison', 'immutable_numeric_core_source_packet'}
        and side['kind'] == KIND and side['comparison'] == POLICY
        and side['immutable_numeric_core_source_packet'] == CORE and side['source_packet']['path'] == str(PACKET),
        'Exact declared CURRENT native-audit metadata sidecar required')
    return copy.deepcopy(side)


def augment_runtime_contract(contract, manifest):
    profile = {**contract['controlled_CURRENT_execution'], 'metadata_gate': metadata_gate(manifest)}
    return {**contract, 'controlled_CURRENT_execution': profile}


def source_gate(manifest):
    side = metadata_gate(manifest); packet = core.checked(side['source_packet']); review = core.checked(side['independent_review'])
    core.require(packet['kind'] == 'native_CURRENT_candidate_audit_provenance_gate_v1_CPU_readiness'
        and packet['status'] == 'pass_CPU_source_scope_only' and packet['immutable_numeric_core_source_packet'] == CORE
        and review['kind'] == 'native_CURRENT_candidate_audit_provenance_gate_v1_independent_source_review'
        and review['status'] in ('pass', 'pass_CPU_source_scope_only') and review['independent_review'] is True
        and review['reviewed_packet'] == side['source_packet'] and review['source_sha256'] == packet['source_sha256'],
        'Exact independently reviewed metadata-only candidate glue required')
    original = core.checked(CORE)
    relative = str(Path(core.__file__).relative_to(ROOT))
    core.require(core.sha(core.__file__) == original['source_sha256'][relative], 'Immutable original numeric/core gate source changed')
    pins = dict(packet['source_sha256'])
    core.require({str(Path(__file__).relative_to(ROOT)),
        str((LAB / 'adapters/native_CURRENT_shared_MLP_stream_update_v2.py').relative_to(ROOT))} <= set(pins),
        'Both actual candidate entry and metadata hook sources required')
    core.require(all(core.sha(ROOT / name) == digest for name, digest in pins.items()), 'Candidate metadata glue source changed')
    for spec in (side['source_packet'], side['independent_review']): pins[str(Path(spec['path']).relative_to(ROOT))] = spec['sha256']
    return {'source_sha256': pins, 'metadata_gate': side}


def audit_bundle(parity, artifact, contract, source):
    """Validate each actual arm's own hashed audit receipts, retaining full refs."""
    scalar = {key: value for key, value in parity.items() if key != 'audit_receipts'}
    core.require(parity['kind'] == 'resum_grpo_native_current_all_action_audit_v1'
        and (parity['calls'], parity['actions'], parity['nonempty_compaction_intervals']) == (140, 48238, 12)
        and parity['strict_native_current_behavior_parity_passed'] is True
        and parity['mean_limit'] == .02 and parity['max_limit'] == .10
        and math.isfinite(parity['mean_abs_error']) and parity['mean_abs_error'] <= .02
        and math.isfinite(parity['max_abs_error']) and parity['max_abs_error'] <= .10
        and set(parity['audit_receipts']) == set(map(str, range(6))), 'Every original CURRENT action and unchanged native audit limit required')
    segments = {}; actions = 0; identities = set()
    for rank in range(6):
        spec = parity['audit_receipts'][str(rank)]
        core.require(Path(spec['path']) == artifact / 'updated_initial_behavior_audit' / f'audit-rank{rank}.json',
            'Native audit receipt must belong to its exact arm artifact')
        audit = core.checked(spec)
        core.require(audit['kind'] == 'resum_grpo_native_current_all_action_audit_rank_v1'
            and audit['rank'] == rank and audit['source_sha256'] == source and audit['runtime_contract'] == contract
            and audit['metrics'] == scalar and len(audit['raw_segments']) == COUNTS[rank],
            'Actual audit source/runtime/metrics and real rank coverage required')
        segments[str(rank)] = audit['raw_segments']
        for segment in audit['raw_segments']:
            positions, current, behavior = (segment[key] for key in ('positions', 'current_logprobs', 'behavior_logprobs'))
            identity = (segment['rollout_id'], segment['segment_index'], segment['resum_segment_index'])
            core.require(identity not in identities and positions and positions == sorted(set(positions))
                and all(type(value) is int and value >= 0 for value in positions)
                and len(positions) == len(current) == len(behavior)
                and all(math.isfinite(value) for value in current + behavior), 'Complete unique real calls and finite exact all-action arrays required')
            identities.add(identity); actions += len(positions)
    core.require(len(identities) == 140 and actions == 48238, 'All140 real calls and all48238 native actions required')
    return scalar, segments


def compare_audits(runtime, output):
    manifest = runtime.manifest; closure = core.checked(manifest['original_CURRENT_baseline_closure'])
    baseline_manifest, baseline_owner = core.checked(closure['manifest']), core.checked(closure['owner'])
    terminal = core.checked(closure['terminal']); source = core.checked(CORE)['source_sha256']
    artifact = Path(manifest['resource_request']['artifact_root'])
    baseline_artifact = Path(baseline_manifest['resource_request']['artifact_root'])
    owner = json.loads((artifact / 'parent_owned_v1.json').read_text())
    core.require(closure['kind'] == 'ROOT_actual_CURRENT_baseline_before_candidate_v1' and closure['status'] == 'pass'
        and closure['source_sha256'] == output['source_sha256'] == source
        and closure['original_worker_epoch_gone'] is True and closure['selected_GPU_apps_absent'] is True
        and closure['raw_gradients_rehashed'] is True and set(closure['all6_preclip']) == set(map(str, range(6)))
        and terminal['original_owner'] == baseline_owner and terminal['actual_terminal']['state'] == 'inactive'
        and terminal['actual_terminal']['main_pid'] == 0 and owner['unit'] == manifest['unit']
        and baseline_owner['unit'] == baseline_manifest['unit'] and baseline_owner['unit'] != owner['unit']
        and baseline_owner['invocation_id'] != owner['invocation_id']
        and output['invocation_id'] == owner['invocation_id'] and output['runtime_contract'] == manifest['runtime_contract'],
        'Both actual separate source/runtime/owner-bound native audit arms required')
    first = None
    for rank in range(6):
        spec = closure['all6_preclip'][str(rank)]
        core.require(Path(spec['path']) == baseline_artifact / 'baseline/preclip' / f'preclip-rank{rank}.json', 'Exact original baseline preclip arm path required')
        before = core.checked(spec)
        core.require(before['kind'] == 'native_CURRENT_shared_MLP_stream_preclip_rank_v1'
            and before['rank'] == rank and before['arm'] == 'baseline' and before['source_sha256'] == source
            and before['runtime_contract'] == baseline_manifest['runtime_contract']
            and before['invocation_id'] == baseline_owner['invocation_id']
            and before['manifest_sha256'] == closure['manifest']['sha256'], 'Every actual original baseline preclip owner/source/runtime required')
        if first is None: first = before['parity']
        core.require(before['parity'] == first, 'All six original baseline native audit bundles must agree')
    candidate = audit_bundle(output['parity'], artifact, output['runtime_contract'], source)
    baseline = audit_bundle(first, baseline_artifact, baseline_manifest['runtime_contract'], source)
    core.require(candidate == baseline, 'Native scalar metrics/complete positions/current/behavior arrays differ')
    return {'baseline_manifest': closure['manifest'], 'baseline_owner': closure['owner'],
        'candidate_manifest': {'path': str(runtime.args.runtime_manifest), 'sha256': core.sha(runtime.args.runtime_manifest)},
        'all140_native_calls_and48238_actions_exact': True, 'original_refs_retained': True}


def parity_free_before_clip():
    original = core.CurrentRuntime.before_clip
    constants = list(original.__code__.co_consts)
    core.require(constants.count(FIELDS) == 1, 'Exactly one immutable original comparison fields tuple required')
    constants[constants.index(FIELDS)] = tuple(field for field in FIELDS if field != 'parity')
    result = FunctionType(original.__code__.replace(co_consts=tuple(constants)), original.__globals__,
        original.__name__, original.__defaults__, original.__closure__)
    result.__kwdefaults__ = original.__kwdefaults__
    return result


_original_after_audit = parity_free_before_clip()


class CandidateRuntime(core.CurrentRuntime):
    def runtime_contract(self, args):
        return augment_runtime_contract(super().runtime_contract(args), self.manifest)

    def before_clip(self, policy, optimizer, device, output, args):
        from learner_suffix_discriminator_v2 import atomic_new_json
        torch, dist = self.namespace['torch'], self.namespace['dist']; rank = dist.get_rank()
        evidence = None; error = None
        try: evidence = compare_audits(self, output)
        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as caught: error = str(caught)
        guard = torch.tensor(int(error is None), device=device); dist.all_reduce(guard, op=dist.ReduceOp.MIN)
        atomic_new_json(Path(self.manifest['resource_request']['artifact_root']) / 'candidate/preclip' /
            f'native-audit-provenance-rank{rank}.json', {'kind': KIND, 'rank': rank,
                'status': 'pass' if guard.item() else 'refused', 'error': error, 'evidence': evidence,
                'runtime_contract': output['runtime_contract'], 'source_sha256': output['source_sha256'],
                'invocation_id': output['invocation_id'], 'metadata_gate': metadata_gate(self.manifest),
                'candidate_optimizer_steps_at_comparison': self.namespace['_OPTIMIZER_STEPS']})
        core.require(guard.item(), 'Native audit provenance/semantics mismatch preserved; candidateStep refused')
        return _original_after_audit(self, policy, optimizer, device, output, args)


def run(args, selected):
    manifest = json.loads(args.runtime_manifest.read_text()); pins = source_gate(manifest)['source_sha256']
    core.require(all(manifest['source_sha256'].get(name) == digest for name, digest in pins.items()),
        'Actual candidate manifest must pin all reviewed metadata glue before runtime construction')
    cpu = core.bound(core._cpu_ready, {**vars(core), 'CurrentRuntime': CandidateRuntime})
    ready = core.bound(core.cpu_ready, {**vars(core), '_cpu_ready': cpu})
    execute = core.bound(core.run, {**vars(core), 'cpu_ready': ready})
    return execute(args, selected)
