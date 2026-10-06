"""Factory18 cases0/13 on5090s: isolate hardware versus full-episode execution."""
import ast
import inspect
from pathlib import Path
from types import FunctionType

import matched_cast_norm_two_case_world3_v3 as frozen
import matched_cast_factory18_episode00_world3_5090_v1 as hardware

ROOT,LAB=frozen.ROOT,frozen.LAB
IDENT='MATCHEDCASTNORMTWOCASEWORLD35090V4'
UNIT='grpo-lab-matchedcastnormtwocaseworld35090v4.service'
ARMS=(('actor93_all421_native_rsqrt',True),)
require,digest,read_json=frozen.require,frozen.digest,frozen.read_json
cases,binding,norm=frozen.cases,frozen.binding,frozen.norm
_base_preflight=FunctionType(frozen._base_preflight.__code__,
    {**frozen.prior.__dict__,'IDENT':IDENT,'UNIT':UNIT,'__file__':__file__})
make_policy=hardware.make_policy


def preflight(path):
    manifest,evidence,segments=_base_preflight(path)
    require(manifest.get('norm_arms')==[name for name,_ in ARMS]
        and manifest.get('segment_indices')==[0,13]
        and manifest.get('policy_overlay_factory')=='qat_bf16_recomputed_policy_v18',
        'Only factory18 one-arm two-case5090 control required')
    for source in (frozen.__file__,hardware.__file__,norm.__file__,LAB/'adapters/qat_bf16_recomputed_policy_v18.py'):
        cases.pinned(source,manifest['source_sha256'])
    require(len(manifest.get('full_episode_references',[]))==3,'Exact all3 matching5090 full24 references required')
    for rank,spec in enumerate(manifest['full_episode_references']):
        reference=read_json(cases.pinned(spec['path'],manifest['source_sha256']))
        require(digest(spec['path'])==spec['sha256'] and reference['rank']==rank
            and reference['status']=='matched_cast_complete_episode_world3_complete'
            and reference['factory']=='qat_bf16_recomputed_policy_v18'
            and reference['uuid']==hardware.EXPECTED_GPUS[rank][1]
            and reference['allow_bf16_reduced_precision_reduction'] is False
            and reference['head_chunk_size']==128,'Immutable matching5090 full24 reference differs')
    return manifest,evidence,[segments[i] for i in (0,13)]


def compare_full_episode(phases,manifest,rank):
    reference=read_json(manifest['full_episode_references'][rank]['path'])
    prior={row['segment_index']:row for row in reference['segments']}
    return [{'segment_index':row['segment_index'],
        'all_focused_scores_exact_full_episode':row['learner_scores']==prior[row['segment_index']]['learner_scores'],
        'focused_vs_full_episode':cases.parity_metrics(row['learner_scores'],prior[row['segment_index']]['learner_scores'])}
        for row in phases['actor93_all421_native_rsqrt']['segments']]


# Preserve V3 backbone/scorer/head capture, with one arm and private5090 loader.
_tree=ast.parse(inspect.getsource(frozen.run))
for _node in ast.walk(_tree):
    if isinstance(_node,ast.Import) and any(a.name=='natural17_operation_trace_world3_v1' for a in _node.names):
        _node.names[0].name='matched_cast_factory18_episode00_world3_5090_v1'
    if isinstance(_node,ast.Constant) and _node.value==(2,3,4):_node.value=(0,1,5)
    if isinstance(_node,ast.Constant) and _node.value=='Exact4090 mapping required':_node.value='Exact5090 mapping required'
    if isinstance(_node,ast.List) and all(isinstance(v,ast.Constant) for v in _node.elts) \
            and [v.value for v in _node.elts]==[2,3,4]:
        _node.elts=[ast.Constant(value=v) for v in (0,1,5)]
    if isinstance(_node,ast.Dict):
        for _i,_key in enumerate(_node.keys):
            if isinstance(_key,ast.Constant) and _key.value=='scope':
                _node.values[_i]=ast.Constant(value='One factory18 arm on two genuine fresh93 cases0/13, all251actions on5090s. Same V3 scorer/selectedheadrows44/7 and private frozen world3 loader. Compare same-hardware full24 execution; no numerical equality assumed, new math or optimizer admission.')
            if isinstance(_key,ast.Constant) and _key.value=='backbone_forwards':_node.values[_i]=ast.Constant(value=2)
            if isinstance(_key,ast.Constant) and _key.value=='status':
                if isinstance(_node.values[_i],ast.Constant) and _node.values[_i].value=='matched_cast_norm_two_case_world3_v3_complete':
                    _node.values[_i]=ast.Constant(value='matched_cast_norm_two_case_world3_5090_v4_complete')
        if any(isinstance(k,ast.Constant) and k.value=='backbone_forwards' for k in _node.keys):
            _node.keys.append(ast.Constant(value='full_episode_execution_comparison'))
            _node.values.append(ast.Call(func=ast.Name(id='compare_full_episode',ctx=ast.Load()),
                args=[ast.Name(id=x,ctx=ast.Load()) for x in ('phases','manifest','rank')],keywords=[]))
_namespace={**frozen.__dict__,**globals()}
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),_namespace)
run=_namespace['run']


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True)
    parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    if args.preflight_only:preflight(args.manifest)
    else:run(args.manifest)
