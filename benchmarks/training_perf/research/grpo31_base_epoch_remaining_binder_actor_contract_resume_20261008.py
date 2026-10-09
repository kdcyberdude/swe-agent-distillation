"""Exact original adapter checks with one explicitly admitted BASE-epoch kind."""
import ast
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
LAB=ROOT/'grpo_workstation_lab'
SOURCE=LAB/'adapters/native_current_head_adapter_contract_v1.py'
SOURCE_SHA='a83ed1d4ace6410de646a5010b186bb34c084e5b929398487ac72132d9ec977f'
KIND='grpo31_BASE_epoch_native_value_learner_resume_v1'
CANDIDATE=HERE/'grpo31-base-remaining-K6-learner-resume-20261008-source-candidate-v1.json'
CANDIDATE_SHA='c13d98529b6b14a7bab881c0163722fc1674b3e6be6dffcf67c13d296b4ea45a'
REVIEW_KIND='grpo31_BASE_epoch_updated_actor_handoff_review_v1'
METADATA_KIND='grpo31_BASE_epoch_updated_actor_handoff_v1'
METADATA_KEYS={'kind','learner_source_candidate','independent_handoff_review','complete_group_binding',
    'group_source_admission','prepared_rollouts','published_update_result','fresh_restore_result','current_BASE_model_identity'}
_INSTALLED=None


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(link):
    if set(link)!={'path','sha256'}:raise ValueError('Exact actor handoff descriptor required')
    path=Path(link['path'])
    if not path.is_absolute() or path.resolve()!=path or not path.is_relative_to(ROOT) or sha(path)!=link['sha256']:
        raise ValueError('Pinned repository actor handoff descriptor changed')
    return json.loads(path.read_text())


def verify_new_epoch(manifest,state):
    config=manifest['current_head_capture'];metadata=config['BASE_epoch_update_handoff']
    if set(metadata)!=METADATA_KEYS or metadata['kind']!=METADATA_KIND:
        raise ValueError('Exact explicit first BASE-epoch update handoff required')
    candidate_link=metadata['learner_source_candidate']
    if candidate_link!={'path':str(CANDIDATE),'sha256':CANDIDATE_SHA}:
        raise ValueError('Exact frozen BASE-epoch learner candidate required')
    candidate=checked(candidate_link);review=checked(metadata['independent_handoff_review'])
    if review['kind']!=REVIEW_KIND or review['status']!='PASS':
        raise ValueError('Independent actual update/restore actor handoff review required')
    flags=('actual_complete_K6_verified','genuine_nonzero_population_variance_verified','actual_one_step_update_verified',
        'actual_atomic_export_verified','actual_fresh_six_rank_Adam_RNG_restore_verified',
        'current_factory25_32768_backward_and_fit_verified','current_BOOT_BASE_model_identity_verified')
    if not all(review.get(key) is True for key in flags):
        raise ValueError('Actual update/restore/current backward-fit evidence missing')
    for key in METADATA_KEYS-{'kind','learner_source_candidate','independent_handoff_review'}:
        if review['evidence'][key]!=metadata[key]:raise ValueError('Actor review evidence binding differs: '+key)
        checked(metadata[key])
    group=checked(metadata['complete_group_binding'])
    if (group['status']!='COMPLETE_K6_BASE_EPOCH_BINDING_ONLY' or group['completed_attempts']!=6
        or group['pending_attempts']!=0 or group['policy_version']!='base'
        or group['synthetic'] is not False or group['partition']!='train' or group['validation_only'] is not False
        or group['planned_rollouts']!=6 or len(group['records'])!=6
        or group['genuine_nonzero_reward_variance'] is not True):
        raise ValueError('Actual genuine complete original BASE K6 required before updated actor')
    expected=list(range(6))
    seeds=list(range(2026092900,2026092906));rewards=[row['reward'] for row in group['episodes']]
    if ([row['rollout_index'] for row in group['episodes']]!=expected
        or [row['seed'] for row in group['episodes']]!=seeds or group['prespecified_seeds']!=seeds
        or not all(type(reward) in (int,float) and reward in (0,1) for reward in rewards) or len(set(rewards))!=2
        or len({row['binding_sha256'] for row in group['per_attempt_epochs']})!=6):
        raise ValueError('All six original earned attempts required')
    if (state['contract']['kind']!=KIND or state['contract']!=review['learner_contract']
        or state['source_sha256']!=candidate['source_sha256'] or state['updates_completed']!=1
        or state['applied_prepared_sha256']!=[metadata['prepared_rollouts']['sha256']]
        or review['policy_version']!=state['policy_version']
        or review['policy_version']!=config['policy_version']
        or review['policy_checkpoint']!=state['adapter_sha256'] or review['policy_checkpoint']!=config['policy_checkpoint']
        or review['adapter_directory']!=config['adapter_directory']
        or review['adapter_files_sha256']!=config['adapter_files_sha256']):
        raise ValueError('Root-reviewed first-step state/contract/export/history differs')
    if state['policy_version']!=config['policy_version']:raise ValueError('Exact new policy version required')
    for relative,digest in candidate['source_sha256'].items():
        if sha(ROOT/relative)!=digest:raise ValueError('Current learner source closure changed: '+relative)
    for relative,digest in review['source_sha256'].items():
        if sha(ROOT/relative)!=digest:raise ValueError('Actor handoff source review changed: '+relative)
    for path in (Path(__file__).resolve(),CANDIDATE):
        if review['source_sha256'].get(str(path.relative_to(ROOT)))!=sha(path):
            raise ValueError('Exact actor contract/current learner review source missing')
    return True


def reader_tree(source):
    tree=ast.parse(inspect.getsource(source._read_export_identity));seams=0
    for node in ast.walk(tree):
        if isinstance(node,ast.BoolOp) and isinstance(node.op,ast.And):
            for index,value in enumerate(node.values):
                if (isinstance(value,ast.Call) and isinstance(value.func,ast.Attribute) and value.func.attr=='startswith'
                    and len(value.args)==1 and isinstance(value.args[0],ast.Constant)
                    and value.args[0].value=='resum_grpo_training_native_value_v'):
                    node.values[index]=ast.BoolOp(op=ast.Or(),values=[value,
                        ast.parse('contract.get("kind") == _BASE_EPOCH_KIND and _verify_BASE_epoch(manifest,state)',mode='eval').body])
                    seams+=1
    if seams!=1:raise ValueError('Exact original exported kind guard seam changed')
    return ast.fix_missing_locations(tree)


def install():
    global _INSTALLED
    if _INSTALLED is not None:return _INSTALLED
    if sha(SOURCE)!=SOURCE_SHA:raise ValueError('Frozen original adapter contract source changed')
    sys.path.insert(0,str(SOURCE.parent))
    source=importlib.import_module('native_current_head_adapter_contract_v1')
    tree=reader_tree(source);namespace=source.__dict__
    namespace.update(_BASE_EPOCH_KIND=KIND,_verify_BASE_epoch=verify_new_epoch)
    exec(compile(tree,__file__+':exact original kind seam','exec'),namespace)
    source._cached_export_identity.cache_clear()
    _INSTALLED=source
    return source


def prepared_verifier():
    install()
    return importlib.import_module('native_current_head_policy_verify_v1')


if __name__=='__main__':
    print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0,"payload_reads":0}')
