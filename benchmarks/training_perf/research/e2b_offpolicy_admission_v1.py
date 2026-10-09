"""Explicit provisional actual-q admission; original on-policy failures stay failed.

Only stdlib/source reads occur here. The independent behavior reader reconstructs
both actual chats and 961 original q/p scores. Numerical operation evidence is
source-bound separately; it does not certify whole-model backward or quality.
"""
import importlib.util
import hashlib
import copy
import json
from pathlib import Path

from e2b_public_episode_v1 import require,sha as original_sha

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PROTOCOL='prospective_actual_q_clipped_token_surrogate_v1'
ARITHMETIC='default_BF16_body_FP32_attention_sharedKV_reduction_FP32_head_stable_selected_VJP_v2'
OLD_ARITHMETIC='default_BF16_body_FP32_attention_FP32_head_stable_selected_VJP_v1'
READER=HERE/'e2b_chat_adapter_offpolicy_v1_readout_v2.py'
CORE=HERE/'e2b_offpolicy_cycle_core_v2.py'
CORE_SHA='b223e89094ad864bd1b144fd5cc8e0d81dccd11dd0b95303fcf844ed00a08149'
NATIVE=HERE/'e2b_grpo_native_v5.py'
NATIVE_SHA='74abdb108055e474532abe30f0334597e7f923f1ba3f5822d13b61cc74ecf828'
_CHECKED_SOURCES={}
_BEHAVIOR=None
_NUMERICAL=None
_CACHE_MIN_BYTES=8*2**20


def sha(path):
    # Small source/metadata files are always hashed, including same-tick writes.
    # Large immutable proofs are hashed once then identity/stat-guarded.
    path=Path(path).resolve();stat=path.stat()
    signature=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
    if stat.st_size<_CACHE_MIN_BYTES:return original_sha(path)
    if path in _CHECKED_SOURCES:
        old,digest=_CHECKED_SOURCES[path]
        require(old==signature,'Pinned artifact changed after validation: '+str(path));return digest
    digest=original_sha(path);again=path.stat()
    require(signature==(again.st_dev,again.st_ino,again.st_size,again.st_mtime_ns,again.st_ctime_ns),
        'Pinned artifact changed during hashing: '+str(path))
    _CHECKED_SOURCES[path]=(signature,digest);return digest


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module


def pinned(link):
    require(sha(link['path'])==link['sha256'],'Retained source/proof changed: '+str(link['path']))
    return json.loads(Path(link['path']).read_text())


def same_proof(a,b):
    # Only a wall-clock CPU cost field may vary under pure reconstruction.
    return {k:v for k,v in a.items() if k!='CPU_seconds'}=={k:v for k,v in b.items() if k!='CPU_seconds'}


def archived_job(job):
    job=Path(job);manifest=json.loads((job/'job.json').read_text());receipt=json.loads((job/'receipt.json').read_text())
    require(receipt['exit_code']==0 and not receipt['timed_out'],'Actual numerical diagnostic did not complete')
    for digest in set(manifest['source_sha256'].values()):
        require(sha(job/'sources'/digest)==digest,'Archived diagnostic source changed')
    return manifest,receipt


def numerical(packet):
    global _NUMERICAL
    sources=packet['source_sha256'];links=packet['numerical_qualification']
    cache_key=(tuple((name,links[name]['path'],links[name]['sha256']) for name in ('head','geometry')),
        tuple(sorted(sources.items())))
    if _NUMERICAL is not None and _NUMERICAL[0]==cache_key:
        for path,digest in _NUMERICAL[2].items():require(sha(path)==digest,'Numerical evidence changed')
        return copy.deepcopy(_NUMERICAL[1])
    head=pinned(links['head']);head_path=Path(links['head']['path'])
    require(head_path.name=='head-numerical.json' and head_path.parent.name=='worker',
        'Original actual head diagnostic required')
    manifest,_=archived_job(head_path.parent.parent)
    require(head['kind']=='e2b_actual_native_head_numerical_v3' and head['status']=='component_accuracy_supported'
        and head['original_native_selected_scores_reproduced'] and head['full_model_loaded'] is False,
        'Default represented-input stable FP32 head operation evidence required')
    require(sha(head_path.with_name('head-proof.safetensors'))==head['proof_sha256'],
        'Head represented-input/reference/gradient proof changed')
    for variant in ('stable_FP32_M32','stable_FP32_M1'):
        require(head['variants'][variant]['forward']['passed'] and head['variants'][variant]['hidden_VJP']['passed'],
            'Qualified head forward and same-upstream hidden VJP required')
    for path in (HERE/'e2b_fp32_head_autograd_v1.py',HERE/'e2b_stable_selected_logprob_v1.py'):
        require(sources.get(str(path))==manifest['source_sha256'].get(str(path))==sha(path),
            'Learner head arithmetic differs from qualified head primitive')
    geometry=pinned(links['geometry'])
    require(geometry['schema']=='e2b_attention_geometry_numerical_admission_v2'
        and geometry['status']=='component_accuracy_supported' and geometry['component_supported']
        and geometry['arithmetic_mode']==ARITHMETIC and geometry['serialized_operands_and_FP64_reference_recomputed']
        and geometry['predeclared_policy_unchanged'] and geometry['original_strict_failures_preserved']
        and geometry['precision_flags_restored'],'Independent unchanged-budget shared-KV gradient evidence required')
    reader=HERE/'e2b_attention_geometry_v2_readout.py'
    require(geometry['reader_source_sha256']==sources.get(str(reader))==sha(reader),
        'Independent numerical reader source changed')
    projection=HERE/'e2b_attention_geometry_v2_admission_prepare.py'
    require(geometry['projection_source_sha256']==sources.get(str(projection))==sha(projection),
        'Compact numerical projection source changed')
    complete=geometry['independent_complete_report']
    require(sha(complete['path'])==complete['sha256']=='10cc2e7e1bb5c2f8e3497b9b947481865eb20cd2be512f89cb31940529591393'
        and complete['reader_sha256']==geometry['reader_source_sha256'],'Complete checked numerical attestation changed')
    expected={'local256_window512':(256,512,0),'global512_fullcausal':(512,None,4)}
    require(set(geometry['cases'])==set(expected),'Exactly two qualified geometries required')
    for name,(dim,window,layer) in expected.items():
        case=geometry['cases'][name];g=case['geometry']
        require((g['head_dim'],g['window'],g['layer_idx'])==(dim,window,layer)
            and g['Q']==[8,64,dim] and g['KV']==[1,624,dim] and g['query_positions']==[560,623],
            'Qualified local/global/GQA geometry changed')
        require(case['all_signals_cancellation_aware_pass'] and set(case['metrics'])=={'Y','gQ','gK','gV'}
            and all(m['finite'] and m['cancellation_aware_pass'] and m['aware_element_failures']==0
                and m['row_failures_count']==0 for m in case['metrics'].values()),
            'All attention forward/query/shared-KV gradient signals must satisfy predeclared budgets')
    for path,digest in geometry['evidence_sha256'].items():require(sha(path)==digest,'Numerical proof evidence changed')
    for path,digest in geometry['source_sha256'].items():
        require(sources.get(path)==digest,'Qualified numerical source absent from runtime packet: '+path)
    result={'head':links['head'],'geometry':links['geometry'],'arithmetic_mode':ARITHMETIC,
        'whole_model_backward_qualified':False,'quality_qualified':False,
        'scope':'Head M1/M32 and two synthetic attention geometries only; strict failures preserved separately.'}
    evidence={**geometry['evidence_sha256'],str(head_path):links['head']['sha256'],
        str(head_path.with_name('head-proof.safetensors')):head['proof_sha256'],
        str(Path(links['geometry']['path'])):links['geometry']['sha256']}
    _NUMERICAL=(cache_key,copy.deepcopy(result),evidence);return result


def preflight(packet,document):
    global _BEHAVIOR
    identity=packet['identity']
    require(packet.get('optimization_protocol')==identity.get('optimization_protocol')==PROTOCOL,
        'Explicit NEW provisional actual-q clipped-token protocol required before framework/HTTP')
    require(identity.get('arithmetic_mode')==ARITHMETIC and identity.get('sampler_contract')=='e2b_observed_neutral_distribution_v2'
        and identity.get('head_dtype')=='float32','New arithmetic/actual neutral actor identity required')
    require(document['actor_identity']==identity and document['cycle_id']==packet['cycle_id']
        and packet['learner_sequence_max']==8192,'Exact current actor epoch and bounded8192 learner required')
    require(all(len(segment['input_ids'])<=8192 for row in document['rollouts'] for segment in row['segments']),
        'Learner input exceeds diagnostic8192 ceiling')
    sources=packet['source_sha256'];reader=packet['density_reader']
    require(Path(reader['path'])==READER and reader['sha256']==sources.get(str(READER))==sha(READER),
        'Pinned independent saved actual-q reader V2 required')
    proof=pinned(packet['density_qualification']);proof_path=Path(packet['density_qualification']['path'])
    require(proof_path.name=='independent-adapter-offpolicy-readout-v2.json'
        and proof['schema']=='e2b_saved_two_case_offpolicy_independent_readout_v2'
        and proof['status']=='saved_two_case_behavior_mechanics_valid','Genuine completed adapter diagnostic required')
    behavior_key=(str(proof_path),packet['density_qualification']['sha256'],reader['sha256'])
    if _BEHAVIOR is None or _BEHAVIOR[0]!=behavior_key:
        reviewed=load(READER,'_e2b_actual_q_admission_reader').detailed(proof_path.parent)
        require(same_proof(reviewed,proof),'Independent raw behavior reconstruction differs from retained proof')
        _BEHAVIOR=(behavior_key,copy.deepcopy(reviewed))
    reviewed=_BEHAVIOR[1]
    for path,digest in proof['evidence_sha256'].items():require(sha(path)==digest,'Original behavior evidence changed')
    require(proof['prospective_optimization_contract']==PROTOCOL and proof['arithmetic_mode']==OLD_ARITHMETIC
        and proof['original_two_chat_density_status']=='FAILED_UNCHANGED' and not proof['old_two_chat_density_pass']
        and proof['raw_correspondence_thresholds']=={'mean_abs_logprob_error':.02,'max_abs_logprob_error':.10},
        'Original correspondence failures/limits must remain diagnostic and unchanged')
    require(all(proof[k] is True for k in ('all_actions_captured','engine_terminal_verified','resident_adapter_verified',
        'owned_cleanup_verified','all_numerical_scores_finite','body_flags_and_attention_geometry_restored',
        'no_logratio_clamp_saturation')) and proof['coverage']['native_action_tokens']==961,
        'Complete actual-q/resident/head/terminal/mask and finite full-action evidence required')
    require(packet['qualified_actor_recipe']==proof['actor_recipe']
        and packet['actor_recipe_sha256']==proof['actor_recipe_sha256']
        and identity['adapter_sha256']==proof['adapter_sha256']
        and packet['checkpoint_identity']==proof['checkpoint_identity']
        and packet['full_checkpoint_sha256']==proof['full_checkpoint_sha256'],
        'Exact tested actor recipe/full checkpoint/adapter identity required')
    checkpoint=packet['checkpoint_identity'];checkpoint_path=Path(checkpoint['path']);stat=checkpoint_path.stat()
    require([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==checkpoint['stat'],
        'Frozen full-checkpoint represented identity changed')
    with checkpoint_path.open('rb') as stream:
        size=int.from_bytes(stream.read(8),'little')
        require(hashlib.sha256(stream.read(size)).hexdigest()==checkpoint['header_sha256'],
            'Frozen checkpoint topology/header changed')
    require(isinstance(packet.get('graphics_session'),dict) and bool(packet['graphics_session'])
        and packet['graphics_session']==proof['qualified_graphics_session'],'Exact qualified graphics envelope required')
    require(sha(packet['initial_adapter']['path'])==proof['adapter_sha256']
        and sha(proof['native_full_adapter_source'])==proof['native_full_adapter_sha256']
        ==proof['adapter_export_source_sha256'],'Actual initial/native full adapter bytes changed')
    require(sha(CORE)==CORE_SHA and sha(NATIVE)==NATIVE_SHA,'New qualified core/native source changed')
    mandatory=(Path(__file__).resolve(),HERE/'e2b_offpolicy_learner_v1.py',CORE,NATIVE,READER,
        HERE/'e2b_full_cycle_learner_v3.py',HERE/'e2b_offpolicy_cycle_core_v1.py',
        HERE/'e2b_grpo_native_v4.py',HERE/'e2b_grpo_native_v3.py',HERE/'e2b_grpo_native_v2.py',
        HERE/'e2b_attention_candidate_v2_integration.py',ROOT/'benchmarks/resum_training.py')
    require(all(sources.get(str(path))==sha(path) for path in mandatory),'Complete runtime/native/objective fingerprints required')
    require(all(sources.get(path)==digest for path,digest in proof['runtime_source_sha256'].items()),
        'Original actor/native evidence sources absent from runtime packet')
    numerical_proof=numerical(packet)
    for path,digest in sources.items():require(sha(path)==digest,'Runtime source changed: '+path)
    return {**reviewed,'behavior_reference_arithmetic':OLD_ARITHMETIC,'arithmetic_mode':ARITHMETIC,
        'optimization_protocol':PROTOCOL,'numerical_qualification':numerical_proof,
        'admission_mode':'explicit_provisional_offpolicy_mechanics','whole_model_backward_qualified':False,
        'training_quality_qualified':False}
