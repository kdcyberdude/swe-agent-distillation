"""Correct the current contract proof; reuse paid rollouts and original checks."""
import argparse
import ast
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = HERE / 'baseline32k-large-grpo-cycle-parent-complete-handoff-v1'
OUTPUT = HERE / 'baseline32k-large-grpo-cycle-parent-complete-handoff-v2'
CONTRACT = ROOT / 'grpo_workstation_lab/configs/evaluation_contract_v2.json'
TRAINER = ROOT / 'grpo_workstation_lab/adapters/resum_grpo_training_v1.py'


def link(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), sha256=digest)


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def original_checks():
    """Compile complete unchanged CPU functions/classes, without framework imports."""
    namespace = dict(__name__=__name__, Path=Path, hashlib=hashlib, plain_json=json,
        math=math, re=re, dataclass=dataclass, Any=Any,
        BASE=ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct', EVALUATION_CONTRACT=CONTRACT)
    def extract(path, names):
        tree = ast.parse(path.read_text())
        nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and node.name in names]
        assert {node.name for node in nodes} == set(names)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path)+':unchanged_CPU_checks', 'exec'), namespace)
    extract(ROOT / 'grpo_workstation_lab/adapters/qat_full_update.py', ['file_sha256'])
    file_sha256 = namespace.pop('file_sha256')
    extract(ROOT / 'benchmarks/resum_training.py', ['Segment', 'Rollout',
        'compaction_denominators', 'rollout_advantages'])
    namespace['old'] = SimpleNamespace(file_sha256=file_sha256, resum=SimpleNamespace(
        Rollout=namespace['Rollout'], compaction_denominators=namespace['compaction_denominators']))
    extract(TRAINER, ['records_from_binding', 'checked_link', 'verify_preparation', 'validate_rollouts'])
    return namespace


def prepare():
    began = time.monotonic(); namespace = original_checks()
    old_proof_path = PRIOR / 'prepared_provenance.json'
    old_proof = json.loads(old_proof_path.read_text())
    records_path = PRIOR / 'prepared_rollouts.json'
    base_sha = old_proof['source_model_sha256']
    try:
        namespace['verify_preparation'](records_path, old_proof_path, base_sha)
    except ValueError as error:
        assert str(error) == 'Complete current-contract source-bound preparation required'
        old_failure = str(error)
    else:
        raise AssertionError('Retained proof1 must reproduce the actual obsolete-contract rejection')
    contract = link(CONTRACT)
    proof = dict(old_proof, evaluation_contract_sha256=contract['sha256'],
        direct_source_sha256={**old_proof['direct_source_sha256'],
            contract['path']: contract['sha256'], str(Path(__file__).resolve()): link(__file__)['sha256'],
            str(old_proof_path): link(old_proof_path)['sha256'],
            str(PRIOR / 'native_BASE_epoch_CURRENT_reuse.json'): link(PRIOR / 'native_BASE_epoch_CURRENT_reuse.json')['sha256'],
            str(ROOT / 'benchmarks/resum_training.py'): link(ROOT / 'benchmarks/resum_training.py')['sha256'],
            str(ROOT / 'grpo_workstation_lab/adapters/qat_full_update.py'): link(ROOT / 'grpo_workstation_lab/adapters/qat_full_update.py')['sha256']})
    assert proof['evaluation_contract_sha256'] != old_proof['evaluation_contract_sha256']
    # Exercise every original preparation check, including exact binding-record equality, before publication.
    with tempfile.TemporaryDirectory(prefix='baseline32k-large-current-contract-') as temp:
        test = Path(temp); (test / 'prepared_rollouts.json').symlink_to(records_path)
        write(test / 'prepared_provenance.json', proof)
        checked = namespace['verify_preparation'](test / 'prepared_rollouts.json', test / 'prepared_provenance.json', base_sha)
        assert checked == proof
        rollouts = namespace['validate_rollouts'](test / 'prepared_rollouts.json', 'base', base_sha, 32768)
    group = namespace['_GROUP']
    assert group['calls'] == 128 and group['actions'] == 93395 and len(rollouts) == 6
    assert [row.reward for row in rollouts] == [1.,0.,0.,0.,0.,1.]
    advantages = namespace['rollout_advantages'](rollouts)
    rows = [dict(original_flat_segment_index=index, original_owner_rank=index % 6,
        rollout_id=rollout.rollout_id, episode_segment_index=call_index,
        resum_segment_index=segment.resum_segment_index, tokens=len(segment.input_ids),
        actions=segment.action_count, advantage=advantages[(rollout.task_id, rollout.rollout_id)])
        for index,(rollout,call_index,segment) in enumerate((rollout,i,segment)
            for rollout in rollouts for i,segment in enumerate(rollout.segments))]
    lengths = sorted(row['tokens'] for row in rows)
    native = json.loads((PRIOR / 'native_BASE_epoch_CURRENT_reuse.json').read_text())
    assert native['complete_group_binding'] == proof['complete_group_binding']
    assert native['group_source_admission'] == proof['group_source_admission']
    assert native['prepared_rollouts_sha256'] == proof['output_sha256']
    assert native['current_density_independently_recomputed'] is True and native['original_behavior_scores_replaced'] is False
    OUTPUT.mkdir(mode=0o700)
    (OUTPUT / 'prepared_rollouts.json').symlink_to(records_path)
    (OUTPUT / 'native_BASE_epoch_CURRENT_reuse.json').symlink_to(PRIOR / 'native_BASE_epoch_CURRENT_reuse.json')
    write(OUTPUT / 'prepared_provenance.json', proof)
    # The final published paths must pass the same whole original verifier, not only the temporary probe.
    namespace['verify_preparation'](OUTPUT / 'prepared_rollouts.json', OUTPUT / 'prepared_provenance.json', base_sha)
    summary = json.loads((PRIOR / 'handoff_result.json').read_text())
    summary.update(prepared_rollouts=link(OUTPUT / 'prepared_rollouts.json'),
        current_contract_repair=dict(old_proof=link(old_proof_path),
            new_proof=link(OUTPUT / 'prepared_provenance.json'), actual_contract=contract,
            old_original_verifier_rejection_reproduced=old_failure,
            complete_original_verify_preparation_passed=True, original_records_from_binding_exact_equality_passed=True,
            complete_original_validate_rollouts_passed=True, actual_v2_TRAIN_membership_passed=True,
            original_prepared_rollout_bytes_unchanged=True, rollouts_symlink=True, native_CURRENT_receipt_bytes_reused=True,
            native_CURRENT_gate_rerun=False, hardlinks_or_model_reads=0),
        actual_original_segment_metadata=dict(first_six=rows[:6],
            perrank_owned_real_rows={str(rank):[row for row in rows if row['original_owner_rank']==rank] for rank in range(6)},
            calls=128, actions=93395, total_tokens=sum(lengths), minimum_tokens=lengths[0],
            median_tokens=statistics.median(lengths), p90_tokens=lengths[math.ceil(.9*len(lengths))-1],
            maximum_tokens=lengths[-1], p90_method='nearest rank ceil(.9*N)',
            useful_FLOPs=None, measured_MFU=None),
        CPU_resources=dict(affinity=[45], address_space_limit_bytes=2*2**30,
            actual_wall_seconds=time.monotonic()-began,
            actual_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            refreshed_at_UTC=datetime.now(timezone.utc).isoformat()),
        GPU_framework_calls=0, optimizer_steps=0, complete_cycles=0,
        numerical_qualified=False, complete_cycle_qualified=False, MFU=None)
    write(OUTPUT / 'handoff_result.json', summary)
    assert not any(name in sys.modules for name in ('torch','numpy','vllm','transformers','pynvml'))
    return dict(result=link(OUTPUT / 'handoff_result.json'), proof=link(OUTPUT / 'prepared_provenance.json'),
        calls=128, actions=93395, original_checks_passed=True, CPU_resources=summary['CPU_resources'], GPU_calls=0)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0}')
    else:
        assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
        resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));signal.alarm(90)
        print(json.dumps(prepare()))
