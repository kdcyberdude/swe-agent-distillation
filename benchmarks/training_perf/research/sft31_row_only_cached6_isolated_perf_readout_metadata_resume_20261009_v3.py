"""Actual metadata-only guard audit; source/archive and tensor gates stay deferred."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import inspect
import os
from pathlib import Path
import resource
import sys
import time

import sft31_row_only_cached6_isolated_perf_readout_resume_20261009_v3 as r

CHECKS=[]
DEFERRED=[]


def expression(source, global_values, local_values, label):
    values={**global_values,**local_values}
    try:passed=bool(eval(compile(source,'<actual_metadata_predicate>','eval'),values,values));error=None
    except Exception as exc:passed=False;error=type(exc).__name__+': '+str(exc)
    CHECKS.append(dict(label=label,predicate=source,passed=passed,error=error))


def conjuncts(value):
    if isinstance(value,ast.BoolOp) and isinstance(value.op,ast.And):
        return [item for part in value.values for item in conjuncts(part)]
    return [value]


class Metadata(ast.NodeTransformer):
    def visit_For(self,node):
        if ast.unparse(node.iter)=="job['source_sha256'].items()":
            DEFERRED.append('Every actual current/archived GPU source byte hash');return ast.Pass()
        return self.generic_visit(node)

    def visit_Assign(self,node):
        value=ast.unparse(node.value)
        if value=='gpu.admission(gpu.AP)':node.value=ast.parse('read(gpu.AP)',mode='eval').body
        elif value=='export(item)':
            DEFERRED.append('Full adapter/Adam geometry, scalar steps and tensor digests');node.value=ast.Constant(None)
        elif value.startswith('stats.safetensors_header('):
            DEFERRED.append('Actual gradient tensor headers/dtypes/shapes');return ast.Pass()
        return self.generic_visit(node)

    def visit_Expr(self,node):
        call=node.value
        if not isinstance(call,ast.Call) or not isinstance(call.func,ast.Name) or call.func.id!='require':return self.generic_visit(node)
        label=ast.literal_eval(call.args[1]) if isinstance(call.args[1],ast.Constant) else ast.unparse(call.args[1])
        output=[]
        for part in conjuncts(call.args[0]):
            if any(isinstance(value,ast.Name) and value.id=='header' for value in ast.walk(part)):
                DEFERRED.append('Tensor-header predicate: '+ast.unparse(part));continue
            output.append(ast.Expr(ast.Call(ast.Name('expression',ast.Load()),[
                ast.Constant(ast.unparse(part)),ast.Call(ast.Name('globals',ast.Load()),[],[]),
                ast.Call(ast.Name('locals',ast.Load()),[],[]),ast.Constant(label)],[])))
        return output or ast.Pass()


def source_from(function, proof_name=None, seam_count=None):
    source=inspect.getsource(function)
    if proof_name:
        proof=next(p for p in reversed(r.ADAPTER_PROOFS) if p['function']==proof_name and len(p['seams'])==seam_count)
        for seam in proof['seams']:
            r.require(source.count(seam['before'])==1,'Actual inherited source projection seam')
            source=source.replace(seam['before'],seam['after'],1)
        r.require(hashlib.sha256(source.encode()).hexdigest()==proof['adapted_sha256'],'Exact actual reader source body before metadata projection')
    return source


def project(source, namespace, **overrides):
    tree=Metadata().visit(ast.parse(source));ast.fix_missing_locations(tree)
    values={**namespace,**overrides,'expression':expression}
    exec(compile(tree,__file__+':metadata_only','exec'),values)
    return values[tree.body[0].name]


def main():
    began=time.monotonic();r.require(sorted(os.sched_getaffinity(0))==[44] and not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU44 metadata only')
    plan,prep=r.read(r.gpu.AP),r.read(r.gpu.PREP)
    root=plan['root_source_admission']
    expression("set(plan)==set(prep)|{'root_source_admission'}",globals(),locals(),'GPU admitted plan exact keys')
    expression("all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256'))",globals(),locals(),'Protected immutable GPU preparation')
    expression("plan['default_off'] is False and plan['dispatch_allowed'] is True",globals(),locals(),'Actual GPU admission flags')
    expression("plan['source_sha256']=={**prep['source_sha256'],str(r.gpu.PREP):r.sha(r.gpu.PREP),root['path']:root['sha256']}",globals(),locals(),'Actual root source closure declaration')
    expression("r.sha(root['path'])==root['sha256']",globals(),locals(),'Actual compact signed root review hash')
    # This is a real current pinned JSON fixture check, not a source-hash stub or
    # an archive claim. The admitted terminal reader still reads actual archives.
    protocol_source=source_from(r.stats.derive_protocol,'derive_protocol',2)
    before='archive = item["archive_root"] / "sources" / pins[path]'
    r.require(protocol_source.count(before)==1,'Only current-fixture storage location for metadata audit')
    protocol_source=protocol_source.replace(before,'archive = Path(path)',1)
    r.require(protocol_source.replace('archive = Path(path)',before,1)==source_from(r.stats.derive_protocol,'derive_protocol',2),'Full metadata fixture-location inverse')
    current_protocol=project(protocol_source,r.protocol.__globals__)
    outer_body=project(source_from(r.old.outer,'outer',2),r._outer.__globals__)
    outer=project(inspect.getsource(r.first.outer),r.outer.__globals__,_outer=outer_body)
    witness=project(inspect.getsource(r.old.witness),r.witness.__globals__)
    conditioning=project(inspect.getsource(r.old.conditioning),r.old.conditioning.__globals__)
    child=project(source_from(r.old.child,'child',8),r.child.__globals__,protocol=current_protocol,witness=witness,conditioning=conditioning)
    mf=r.HERE/'sft31-row-only-cached6-isolated-perf-resume-20261009-manifest-admitted-v1.json'
    binding=dict(job=str(r.PAIR),admitted_plan=str(r.gpu.AP),manifest=str(mf))
    plan,job,launch,receipt,summary=outer(binding)
    items={arm:child(arm,plan,job,launch) for arm in r.ARMS}
    expression("summary['arm_receipts']==[items[a]['receipt'] for a in r.ARMS]",globals(),locals(),'Actual complete ordered arm receipts')
    a,b=[items[arm]['result'] for arm in ('control','candidate')]
    expression("all(a[k]==b[k] for k in r.old.IDENTITY)",globals(),locals(),'Actual matching fresh result cohort')
    expression("items['control']['protocol']==items['candidate']['protocol']",globals(),locals(),'Real pinned current fixture/six-update masks and denominators')
    expression("all(item['result']['measured_loop']['updates']==6 and item['result']['measured_loop']['input_tokens']==58910 and item['result']['measured_loop']['target_tokens']==2365 for item in items.values())",globals(),locals(),'Exact original matching six-update loop scope')
    previous=r.read(plan['pilot_quality_reuse']['evidence']['path'])
    expression("previous['quality_qualified'] is True and previous['performance_qualified'] is False",globals(),locals(),'Old earned pilot; no old qualified performance')
    for arm,item in items.items():
        old_path=r.old.PAIR/'worker'/arm/'result.json';old_result=r.read(old_path)
        expression("previous['evidence_SHA256'][str(old_path)]==r.sha(old_path)",globals(),locals(),'Old actual result/readout pin')
        expression("all(old_result[k]==item['result'][k] for k in r.old.IDENTITY)",globals(),locals(),'Unchanged old/new represented result identity')
    failures=[value for value in CHECKS if not value['passed']]
    value=dict(schema='actual_isolated_cached6_full_metadata_guard_audit_v3',created_utc=datetime.now(timezone.utc).isoformat(),
        status='PASS_METADATA_GUARDS_ONLY' if not failures else 'FAIL_METADATA_GUARDS_RETAINED',checks=CHECKS,failures=failures,
        metadata_predicates=len(CHECKS),deferred=sorted(set(DEFERRED)),
        qualification=dict(performance=False,pilot_reuse=False,numerical=False,broader_quality=False),
        scope='Actual reader predicate AST projected onto real current metadata. All conjuncts recorded independently; no SHA implementation replaced, no fictitious hashes/metadata. Current pinned training JSON validates schedule; its archived copy and all current/source archive byte hashes remain required by admitted reader. Tensor headers/payloads/Adam exports remain unknown.',
        resources=dict(CPU_affinity=[44],math_threads=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            framework_imports=0,GPU_calls=0,source_archive_or_tensor_or_model_reads=0),source=dict(path=str(Path(__file__).resolve()),sha256=r.sha(__file__)))
    r.require(not any(x in sys.modules for x in ('torch','vllm','transformers')),'No frameworks')
    output=r.HERE/(r.STEM+'metadata-guard-audit-v3-r2.json');r.write(output,value)
    print(value['status'],len(CHECKS),failures)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true');a=p.parse_args()
    if a.audit:main()
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
