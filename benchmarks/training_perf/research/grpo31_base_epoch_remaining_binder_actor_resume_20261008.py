"""Source-staged fresh original PP3 actor for the admitted first BASE K6 export."""
import argparse
import ast
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import sys
from types import FunctionType

import grpo31_base_epoch_remaining_binder_actor_contract_resume_20261008 as extension

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
LAB=ROOT/'grpo_workstation_lab'
SOURCE=LAB/'orchestration/resume_head_updated_acting_actor_parent_v3.py'
SOURCE_SHA='14735c22fdf678a6931c21586a9a720222e902266ba8fa2d3469538dd58567fe'
SITE=HERE/'grpo31_base_epoch_remaining_binder_actor_activation_resume_20261008'
ACTOR_SOURCE_PACKET=HERE/'grpo31-base-remaining-K6-fresh-actor-density-resume-20261008-source-candidate-v1.json'


def original_verify_tree(source):
    original=source._boot_actor_source_v3._namespace_source_v2
    tree=ast.parse(inspect.getsource(original.verify_actual_export));seams=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Import) and len(node.names)==1 and node.names[0].name=='resum_grpo_training_native_value_v4':
            tree.body[0].body[tree.body[0].body.index(node)]=ast.parse('learner = _prepare_BASE_learner()').body[0];seams+=1
    if seams!=1:raise ValueError('Exact original V4 exported learner import seam changed')
    return ast.fix_missing_locations(tree)


def original_build_tree(source):
    original=source._boot_actor_source_v3._namespace_source_v2
    tree=ast.parse(inspect.getsource(original.build));seams=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='packet' and 'native_current_head_adapter_v1_CPU_candidate.json' in ast.unparse(node.value):
            node.value=ast.Name(id='ACTOR_SOURCE_PACKET',ctx=ast.Load());seams+=1
    if seams!=1:raise ValueError('Exact original native adapter source packet seam changed')
    return ast.fix_missing_locations(tree)


def _prepare_BASE_learner():
    import grpo31_base_epoch_remaining_binder_learner_resume_20261008 as learner
    return learner.RuntimeView(learner.prepared())


def verify_actual_export(config):
    if ROOT_HANDOFF is None:raise ValueError('Explicit actual root-reviewed update handoff required')
    if config.get('BASE_epoch_update_handoff',ROOT_HANDOFF)!=ROOT_HANDOFF:
        raise ValueError('Actor exported handoff metadata changed')
    config['BASE_epoch_update_handoff']=ROOT_HANDOFF
    return _BASE_original_verify(config)


def configure_namespace(identity,port,metadata):
    global ROOT_HANDOFF,_namespaced_build,verify_actual_export,MODEL_RECEIPT
    if set(metadata)!=extension.METADATA_KEYS or metadata['kind']!=extension.METADATA_KIND:
        raise ValueError('Exact new original BASE-epoch actor handoff metadata required')
    _BASE_original_configure(identity,port)
    ROOT_HANDOFF=metadata
    MODEL_RECEIPT=Path(metadata['current_BASE_model_identity']['path'])
    verify_actual_export=_BASE_export_wrapper
    exec(compile(_BASE_build_tree,__file__+':original source packet seam','exec'),globals())
    _namespaced_build=build
    globals()['build']=_BASE_build_wrapper


def build():
    manifest=_BASE_original_boot_build()
    request=manifest['resource_request']
    if request['timeout_seconds']!=12000:raise ValueError('Exact original updated service lifetime changed')
    request['timeout_seconds']=3300
    paths=(Path(__file__).resolve(),Path(extension.__file__).resolve(),SITE/'sitecustomize.py',ACTOR_SOURCE_PACKET,
        extension.CANDIDATE,SOURCE,LAB/'adapters/resume_head_updated_acting_activation_site_v2/sitecustomize.py')
    manifest['source_sha256'].update({str(path.relative_to(ROOT)):extension.sha(path) for path in paths})
    review=extension.checked(ROOT_HANDOFF['independent_handoff_review'])
    for relative,digest in review['source_sha256'].items():
        if extension.sha(ROOT/relative)!=digest:raise ValueError('Pinned independent actor review closure changed')
    for path in (Path(__file__).resolve(),Path(extension.__file__).resolve(),SITE/'sitecustomize.py',ACTOR_SOURCE_PACKET):
        if review['source_sha256'].get(str(path.relative_to(ROOT)))!=extension.sha(path):
            raise ValueError('Independent actor review lacks exact new parent/contract/activation/candidate')
    manifest['source_sha256'].update(review['source_sha256'])
    for key,link in ROOT_HANDOFF.items():
        if key!='kind':manifest['source_sha256'][str(Path(link['path']).relative_to(ROOT))]=link['sha256']
    manifest.update(BASE_epoch_update_handoff=ROOT_HANDOFF,source_staged_parent_kind='grpo31_BASE_epoch_updated_actor_parent_v1',
        original_service_lifetime_seconds=12000,bounded_service_lifetime_seconds=3300,
        actual_GPU_resume_verified_by_this_CPU_parent=False,full_cycle_admission=False,
        scope='Original same-BASE PP3 native actor/head with the root-reviewed actual first BASE-epoch K6 nonzero adapter export; source-staged bounded service.')
    return manifest


def prepared():
    if extension.sha(SOURCE)!=SOURCE_SHA:raise ValueError('Frozen original updated actor parent changed')
    sys.path[:0]=[str(LAB/'orchestration'),str(LAB/'adapters')]
    source=importlib.import_module('resume_head_updated_acting_actor_parent_v3')
    namespace={key:value for key,value in source.__dict__.items() if not key.startswith('__')}
    namespace.update(__name__='_grpo31_BASE_epoch_updated_actor',__file__=str(Path(__file__).resolve()))
    for key,value in source.__dict__.items():
        if isinstance(value,FunctionType) and value.__globals__ is source.__dict__:
            bound=FunctionType(value.__code__,namespace,value.__name__,value.__defaults__,value.__closure__)
            bound.__kwdefaults__=value.__kwdefaults__;namespace[key]=bound
    namespace.update(extension=extension,SITE=SITE,ACTOR_SOURCE_PACKET=ACTOR_SOURCE_PACKET,ROOT_HANDOFF=None,
        SOURCE=SOURCE,LEARNER_PACKET=extension.CANDIDATE,LEARNER_PACKET_SHA=extension.CANDIDATE_SHA,
        adapter=extension.install(),_prepare_BASE_learner=_prepare_BASE_learner,
        _BASE_original_configure=namespace['configure_namespace'],_BASE_original_boot_build=namespace['build'],
        _BASE_build_tree=original_build_tree(source))
    verify=original_verify_tree(source);verify.body[0].name='_BASE_original_verify'
    exec(compile(verify,__file__+':original learner import seam','exec'),namespace)
    for function in (verify_actual_export,configure_namespace,build):
        bound=FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)
        bound.__kwdefaults__=function.__kwdefaults__;namespace[function.__name__]=bound
    namespace['_BASE_export_wrapper']=namespace['verify_actual_export']
    namespace['_BASE_build_wrapper']=namespace['build']
    return namespace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--worker',action='store_true')
    parser.add_argument('--manifest',type=Path);parser.add_argument('--handoff',type=Path)
    parser.add_argument('--id');parser.add_argument('--port',type=int)
    parser.add_argument('--adapter',type=Path);parser.add_argument('--policy-version')
    parser.add_argument('--policy-alias');parser.add_argument('--policy-checkpoint')
    args=parser.parse_args()
    if not any(vars(args).values()):
        print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0,"payload_reads":0}');return
    namespace=prepared()
    if args.worker:
        if args.prepare or args.manifest is None or any((args.handoff,args.id,args.port,args.adapter,args.policy_version,args.policy_alias,args.policy_checkpoint)):
            raise ValueError('Exact original actor worker manifest branch required')
        manifest=json.loads(args.manifest.read_text());config=manifest['current_head_capture']
        metadata=config['BASE_epoch_update_handoff']
        if manifest['BASE_epoch_update_handoff']!=metadata or manifest.get('root_authorized_once') is not True:
            raise ValueError('Exact root worker update handoff required')
        namespace['configure_namespace'](manifest['id'],manifest['resource_request']['ports'][0],metadata)
        if args.manifest.resolve()!=namespace['OUT']/'manifest.json':raise ValueError('Exact actor worker manifest route required')
        if (manifest['actor_manifest_kind']!='resum_native_current_head_updated_actor_v2'
            or manifest['unit']!=namespace['UNIT'] or manifest['private_TMP']!=str(namespace['TMP'])):
            raise ValueError('Original exact updated actor kind/unit/private TMP required')
        for relative,digest in manifest['source_sha256'].items():
            if extension.sha(ROOT/relative)!=digest:raise ValueError('Original actor worker source closure changed')
        namespace['configure_actual_export'](Path(config['adapter_directory']),config['policy_version'],config['policy_alias'],
            config['policy_checkpoint'],config['adapter_files_sha256'])
        namespace['worker'](args.manifest);return
    if not args.prepare or args.manifest is not None or not all((args.handoff,args.id,args.port,args.adapter,args.policy_version,args.policy_alias,args.policy_checkpoint)):
        raise ValueError('Source preparation requires every actual root handoff/export argument')
    metadata=json.loads(args.handoff.read_text())
    namespace['configure_namespace'](args.id,args.port,metadata)
    namespace['configure_actual_export'](args.adapter,args.policy_version,args.policy_alias,args.policy_checkpoint)
    print(json.dumps({'status':'ACTUAL_EXPORT_SOURCE_PREPARED_NO_GPU_LAUNCH','manifest':namespace['build']()},allow_nan=False))


if __name__=='__main__':main()
