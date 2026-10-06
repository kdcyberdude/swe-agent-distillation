"""Registered prompt/decode projection geometry on the two genuine fresh93 cases."""
from pathlib import Path
from types import FunctionType

import matched_cast_native_marlin_two_case_world3_5090_v1 as frozen
import qat_bf16_recomputed_policy_v21 as factory21
import qat_actor_native_marlin_linear_v3 as geometry

ROOT,LAB=frozen.ROOT,frozen.LAB
IDENT='MATCHEDCASTNATIVEMARLINGEOMETRYTWOCASEWORLD35090V2'
UNIT='grpo-lab-matchedcastnativemarlingeometrytwocaseworld35090v2.service'
PHASE='actor93_registered_native_marlin_geometry_M8_421'
ARMS=((PHASE,True),)
require,digest,read_json=frozen.require,frozen.digest,frozen.read_json
cases,binding,norm,native=frozen.cases,frozen.binding,frozen.norm,frozen.native
_base_preflight=FunctionType(frozen._base_preflight.__code__,
    {**frozen._base_preflight.__globals__,'IDENT':IDENT,'UNIT':UNIT,'__file__':__file__})
make_policy=factory21.make_policy


def preflight(path):
    manifest,evidence,segments=_base_preflight(path)
    require(manifest.get('norm_arms')==[PHASE] and manifest.get('segment_indices')==[0,13]
        and manifest.get('policy_overlay_factory')=='qat_bf16_recomputed_policy_v21'
        and manifest.get('native_base_linear_count')==410,
        'Exact registered factory21 native410/weighted361/V60 two-case scope required')
    for source in (frozen.__file__,factory21.__file__,geometry.__file__,native.__file__,norm.__file__,factory21.REGISTRY):
        cases.pinned(source,manifest['source_sha256'])
    require(manifest.get('segment_geometry_registry')==
        {'path':str(factory21.REGISTRY),'sha256':digest(factory21.REGISTRY)},
        'Exact frozen actual input geometry registry required')
    registry=read_json(factory21.REGISTRY)
    require(registry['kind']=='k6_native_marlin_actual_segment_registry_v2'
        and len(registry['rows'])==262,'Exact130full/trim plus2padding variants required')
    request=manifest['resource_request']
    require(request['physical_gpu_indices']==[0,1,5]
        and request['gpu_uuids']==[row[1] for row in frozen.frozen.hardware.EXPECTED_GPUS]
        and request['host_ram_peak_gib_estimate']==112 and request['host_ram_reserve_gib']==16
        and request['docker_slots']==0,'Exact geometry world3 RAM and5090 identities required')
    require(len(manifest.get('native_baseline_references',[]))==3,
        'All3 immutable same-hardware nativefactory19 baseline references required')
    for rank,spec in enumerate(manifest['native_baseline_references']):
        reference=read_json(cases.pinned(spec['path'],manifest['source_sha256']))
        require(digest(spec['path'])==spec['sha256'] and reference['rank']==rank
            and reference['status']=='matched_cast_native_marlin_two_case_world3_5090_v1_complete'
            and reference['uuid']==frozen.frozen.hardware.EXPECTED_GPUS[rank][1]
            and reference['allow_bf16_reduced_precision_reduction'] is False
            and reference['head_chunk_size']==128,'Matching immutable native5090 baseline differs')
    return manifest,evidence,[segments[i] for i in (0,13)]


def compare_native_baseline(phases,manifest,rank):
    reference=read_json(manifest['native_baseline_references'][rank]['path'])
    old={row['segment_index']:row for row in reference['phases'][frozen.PHASE]['segments']}
    return {'cases':[{'segment_index':row['segment_index'],
        'all_geometry_scores_exact_native_baseline':row['learner_scores']==old[row['segment_index']]['learner_scores'],
        'geometry_vs_native_baseline':cases.parity_metrics(row['learner_scores'],old[row['segment_index']]['learner_scores'])}
        for row in phases[PHASE]['segments']],
        'native_backend':native.cache_readout(),'geometry_backend':geometry.geometry_readout()}


def mapped_constant(value):
    if isinstance(value,tuple):return tuple(mapped_constant(item) for item in value)
    if value=='matched_cast_native_marlin_two_case_world3_5090_v1_complete':
        return 'matched_cast_native_marlin_geometry_two_case_world3_5090_v2_complete'
    if value=='full_episode_execution_comparison':return 'geometry_vs_native_factory19_comparison'
    if isinstance(value,str) and value.startswith('One factory19 native410 frozen base arm'):
        return 'One factory21 registered prompt/decodeM8 native410 geometry M8 arm, genuine fresh93 cases0/13/all251actions on5090s. Unchanged361weighted/60V/head128/False/loader; save44/7headrows and compare immutable native19baseline. Logicalprompt geometry is a diagnostic hypothesis until actualworkerM is bound; no optimizer or fullpolicy admission.'
    return value


_code=frozen.run.__code__.replace(
    co_names=tuple('compare_native_baseline' if item=='compare_dense_baseline' else item
        for item in frozen.run.__code__.co_names),
    co_consts=tuple(mapped_constant(item) for item in frozen.run.__code__.co_consts))
run=FunctionType(_code,{**frozen.run.__globals__,**globals()})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True)
    parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    if args.preflight_only:preflight(args.manifest)
    else:run(args.manifest)
