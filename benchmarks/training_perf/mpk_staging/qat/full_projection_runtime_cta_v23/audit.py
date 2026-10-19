"""V23 actual graph metadata/variant check plus unchanged V11 structural audit."""
import copy,importlib.util
from pathlib import Path
from metadata import expected_bindings
p=Path(__file__).parent.parent/'full_projection_integration_v11/codegen_cpu/audit.py';spec=importlib.util.spec_from_file_location('native_QAT_v11_structural_audit',p);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def audit(graph,plan):
    expected=expected_bindings(plan);seen=set();variants={};normal=copy.deepcopy(graph)
    for original,canonical in zip(graph['all_tasks'],normal['all_tasks']):
        if original['task_type']!=133:continue
        cta=original['task_offset']
        if cta not in expected or cta in seen:raise ValueError('Missing/duplicate/unverified original virtualCTA metadata')
        seen.add(cta);row=expected[cta]
        if any(original[k]!=v for k,v in row['metadata'].items()) or original['expert_offset']!=cta:raise ValueError('Native task64bit metadata union differs')
        cap=plan['partials']['shape'][1]
        if [o['offset']//(cap*4) for o in original['outputs']]!=row['output_rows']:raise ValueError('VirtualCTA metadata doesnotmatch exact native output rows')
        group=len(original['outputs']);variants.setdefault(group,set()).add(original['variant_id'])
        for name in ('task_offset','request_id','expert_offset','kv_idx','merge_task_offset'):canonical[name]=0
    if seen!=set(expected):raise ValueError('Missing original virtualCTA task')
    if any(len(ids)!=1 for ids in variants.values()) or len(set.union(*variants.values()))!=len(variants):raise ValueError('Nativecallback must share one variant per outputcount/config')
    result=old.audit(normal,plan);result.update(verified_runtime_CTA_metadata=True,native_callback_variant_counts_by_outputs={k:len(v) for k,v in variants.items()},metadata_normalization_scope='Onlyverified133unionwords zeroed in CPUmemorycopy to reuse unchanged V11 row/dependency auditor; actualgraphbytes preserved')
    return result
