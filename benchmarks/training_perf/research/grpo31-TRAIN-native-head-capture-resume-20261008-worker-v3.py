"""Exact native capture body bound to audited original TRAIN attempt0 tokens."""
import ast
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'grpo31-TRAIN-native-head-capture-resume-20261008-worker-v1.py'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != '3267890c8ad1a8eafbffa3b925142e5874649208cffa0dd8e8f03cb7fa1c2563':
    raise ValueError('Frozen exact native capture implementation changed')
tree = ast.parse(SOURCE.read_text())
if not isinstance(tree.body[-1], ast.If) or ast.unparse(tree.body[-1].test) != "__name__ == '__main__'":
    raise ValueError('Exact frozen original CLI/optional import seam changed')
tree.body.pop()  # Activation belongs to this fresh facade; function bodies remain exact.
scope = {'__name__': __name__, '__file__': __file__}
exec(compile(tree, str(SOURCE) + ':exact_body_fresh_input', 'exec'), scope)


def selected_case(spec):
    require = scope['require']; read = scope['read']; sha = scope['sha']
    audit_link = spec['retained_attempt0_root_authority']
    require(sha(audit_link['path']) == audit_link['sha256'], 'Exact root-admitted completed TRAIN audit changed')
    audit = read(audit_link['path'])
    require(audit['schema'] == 'grpo31_TRAIN_complete_epoch_CPU_audit_v1'
        and audit['status'] == 'ACTUAL_CLOSED_ORIGINAL_TRAIN_EPOCH_AUDITED'
        and audit['planned_group_denominator'] == 6 and audit['binding']['policy']['version'] == 'base',
        'Only actual audited original TRAIN epoch under common unchanged BASE policy')
    episode = audit['episodes'][0]
    require(episode['attempt_index'] == 0 and episode['seed'] == 2026092900
        and episode['bounded_result'] == spec['retained_attempt0']
        and episode['manifest'] == spec['retained_attempt0_manifest'], 'Exactly first prescribed original TRAIN attempt')
    for link in (spec['retained_attempt0'], spec['retained_attempt0_manifest']):
        require(sha(link['path']) == link['sha256'], 'Retained original TRAIN input changed')
    manifest = read(spec['retained_attempt0_manifest']['path'])
    require(manifest['task_number'] == 6 and manifest['instance_id'] == 'rich_3882'
        and manifest['partition'] == 'train' and manifest['bounded_attempt_index'] == 0
        and manifest['episode_timeout_seconds'] == 1800 and manifest['proposal_output_max_tokens'] == 2048
        and manifest['rendered_memory_max_tokens'] == 8192 and manifest['combined_context_tokens'] == 32768,
        'Original task/partition/denominator/prompt/output/timeout contract unchanged')
    result = read(spec['retained_attempt0']['path'])['result']
    require(result['status'] == 'complete' and result['rollout_index'] == 0
        and result['seed'] == 2026092900, 'Genuine completed original TRAIN episode required')
    case = result['all_agent_cases'][0]
    require(case['episode_segment_index'] == 0 and case['rollout_index'] == 0
        and len(case['generated']) > 0 and case['action_positions'] == list(range(len(case['prompt']), len(case['prompt']) + len(case['generated'])))
        and len(case['prompt']) + len(case['generated']) <= 32768, 'Exact original first call tokens/geometry')
    targets = sorted({0, min(127, len(case['generated']) - 1)})
    require(targets == spec['target_action_indices'], 'Same prospectively declared action selection rule')
    return case, targets


scope.update(PREPARATION=HERE / 'grpo31-TRAIN-native-head-capture-resume-20261008-preparation-v3.json',
    ACTUAL_PLAN=HERE / 'grpo31-TRAIN-native-head-capture-resume-20261008-admitted-plan-v3.json', selected_case=selected_case)
CaptureExtension = scope['CaptureExtension']


def main():
    return scope['main']()


if __name__ == '__main__':
    main()
elif __name__ == Path(__file__).stem and os.environ.get('GRPO31_NATIVE_HEAD_CAPTURE_ARMED') == '1':
    scope['install']()
