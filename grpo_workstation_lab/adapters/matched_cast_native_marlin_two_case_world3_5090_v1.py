"""One native-Marlin load, genuine cases0/13, against immutable dense5090 scores."""
from pathlib import Path
from types import FunctionType

import matched_cast_norm_two_case_world3_5090_v4 as frozen
import qat_bf16_recomputed_policy_v19 as factory19
import qat_actor_native_marlin_linear_v1 as native

ROOT,LAB=frozen.ROOT,frozen.LAB
IDENT='MATCHEDCASTNATIVEMARLINTWOCASEWORLD35090V1'
UNIT='grpo-lab-matchedcastnativemarlintwocaseworld35090v1.service'
PHASE='actor93_native_marlin421'
ARMS=((PHASE,True),)
require,digest,read_json=frozen.require,frozen.digest,frozen.read_json
cases,binding,norm=frozen.cases,frozen.binding,frozen.norm
_base_preflight=FunctionType(frozen._base_preflight.__code__,
    {**frozen._base_preflight.__globals__,'IDENT':IDENT,'UNIT':UNIT,'__file__':__file__})
make_policy=factory19.make_policy


def preflight(path):
    manifest,evidence,segments=_base_preflight(path)
    require(manifest.get('norm_arms')==[PHASE]
        and manifest.get('segment_indices')==[0,13]
        and manifest.get('policy_overlay_factory')=='qat_bf16_recomputed_policy_v19'
        and manifest.get('native_base_linear_count')==410,
        'Exact factory19 native410/weighted361/V60 two-case scope required')
    for source in (frozen.__file__,frozen.frozen.__file__,frozen.hardware.__file__,
                   factory19.__file__,native.__file__,norm.__file__):
        cases.pinned(source,manifest['source_sha256'])
    request=manifest['resource_request']
    require(request['physical_gpu_indices']==[0,1,5]
        and request['gpu_uuids']==[row[1] for row in frozen.hardware.EXPECTED_GPUS]
        and request['host_ram_peak_gib_estimate']==112
        and request['host_ram_reserve_gib']==16
        and request['docker_slots']==0,'Exact native world3 RAM and5090 identities required')
    require(len(manifest.get('dense_baseline_references',[]))==3,
        'All3 immutable same-hardware factory18 baseline references required')
    for rank,spec in enumerate(manifest['dense_baseline_references']):
        reference=read_json(cases.pinned(spec['path'],manifest['source_sha256']))
        require(digest(spec['path'])==spec['sha256'] and reference['rank']==rank
            and reference['status']=='matched_cast_norm_two_case_world3_5090_v4_complete'
            and reference['uuid']==frozen.hardware.EXPECTED_GPUS[rank][1]
            and reference['allow_bf16_reduced_precision_reduction'] is False
            and reference['head_chunk_size']==128,
            'Matching immutable dense5090 baseline differs')
    return manifest,evidence,[segments[i] for i in (0,13)]


def compare_dense_baseline(phases,manifest,rank):
    reference=read_json(manifest['dense_baseline_references'][rank]['path'])
    old={row['segment_index']:row for row in
        reference['phases']['actor93_all421_native_rsqrt']['segments']}
    compared=[{'segment_index':row['segment_index'],
        'all_native_scores_exact_dense_baseline':row['learner_scores']==old[row['segment_index']]['learner_scores'],
        'native_vs_dense_baseline':cases.parity_metrics(
            row['learner_scores'],old[row['segment_index']]['learner_scores'])}
        for row in phases[PHASE]['segments']]
    return {'cases':compared,'native_backend':native.cache_readout()}


# Keep the frozen V4 loader/forward/scorer/head-capture/error-cleanup bytecode.
_constants={
    'matched_cast_norm_two_case_world3_5090_v4_complete':
        'matched_cast_native_marlin_two_case_world3_5090_v1_complete',
    'full_episode_execution_comparison':'native_vs_dense_factory18_comparison',
}
_code=frozen.run.__code__.replace(
    co_names=tuple('compare_dense_baseline' if item=='compare_full_episode' else item
        for item in frozen.run.__code__.co_names),
    co_consts=tuple(
        'One factory19 native410 frozen base arm on genuine fresh93 cases0/13, all251actions on5090s. Factory18 weighted361/V60 and frozen world3 loader/head128 remain. Save headrows44/7; compare immutable dense5090 baseline. No optimizer or whole-policy admission.'
        if isinstance(item,str) and item.startswith('One factory18 arm on two genuine fresh93')
        else _constants.get(item,item) if isinstance(item,str) else item
        for item in frozen.run.__code__.co_consts))
run=FunctionType(_code,{**frozen.run.__globals__,**globals()})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True)
    parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    if args.preflight_only:preflight(args.manifest)
    else:run(args.manifest)
