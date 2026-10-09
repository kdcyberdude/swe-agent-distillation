"""Focused stdlib synthetic archive and raw-byte parser proof; no real fixtures."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import resource
import struct
import tempfile
import time

import e2b_softmax_resource_readout_v3_resume_20261008 as reader


def dump(path,value):path.write_text(json.dumps(value,indent=2)+'\n');return reader.sha(path)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();began=time.monotonic();checks=[]
    def rejected(fn,label):
        try:fn()
        except (ValueError,KeyError):checks.append(label)
        else:raise AssertionError('Unsafe mutation accepted: '+label)
    with tempfile.TemporaryDirectory(prefix='softmax-synthetic-') as directory:
        base=Path(directory);job=base/reader.LABEL;worker=job/'worker';sources=job/'sources';worker.mkdir(parents=True);sources.mkdir()
        closure={}
        def archive(path,value):
            content=json.dumps(value,indent=2).encode() if isinstance(value,dict) else value
            digest=hashlib.sha256(content).hexdigest();(sources/digest).write_bytes(content);closure[str(path)]=digest;return dict(path=str(path),sha256=digest)
        python='/stdlib-only-synthetic-python';entry=str(base/'fake-worker.py');header=str(base/'fake-original-header.cuh')
        archive(entry,b'no real source execution');archive(header,b'no real CUDA header')
        native=archive(base/'native.so',b'fake native binary');candidate=archive(base/'candidate.so',b'fake candidate binary');fixture=archive(base/'fake-fixture.safetensors',b'no real tensor payload');metadata=archive(base/'fake-fixture.json',{})
        review=archive(base/'root-review.json',{'synthetic':True})
        dump_text='arch = sm_120\nFunction fused_forward:\nREG:39 STACK:0 SHARED:1024 LOCAL:0\nFunction recompute_vjp:\nREG:48 STACK:0 SHARED:1024 LOCAL:0\n'
        compiled_resources={'fused_forward':dict(registers=39,stack_bytes=0,static_shared_bytes=1024,local_bytes=0),'recompute_vjp':dict(registers=48,stack_bytes=0,static_shared_bytes=1024,local_bytes=0)}
        resource_dump=archive(base/'resource.txt',dump_text.encode())
        compiled=archive(base/'compile.json',dict(status='CPU_SM120_COMPILE_COMPLETED',compiled_library=candidate,CUDA_arch_list='12.0',NVCC_math_flags=['-O3','-lineinfo'],CUDA_context_initialized=False,GPU_calls=0,wall_seconds=1,peak_RSS_bytes=100000,CPU_affinity=[46,47],compiled_kernel_resources=compiled_resources,resource_dump=resource_dump,source_sha256={header:closure[header]}))
        prepared=dict(schema='synthetic-only',dispatch_admitted=False,default_off=True,source_sha256={entry:closure[entry],header:closure[header]},native_library=native,candidate_library=None,compile_receipt=None,fixture=dict(path=fixture['path'],sha256=None),fixture_metadata=metadata,selected_rows=[0],scope='synthetic only; no actual errors evaluated')
        prepared_pin=archive(reader.PREP,prepared)
        plan=copy.deepcopy(prepared);plan.update(dispatch_admitted=True,default_off=False,candidate_library=candidate,compile_receipt=compiled,fixture=fixture,root_source_admission=review,source_sha256=dict(closure))
        plan_pin=archive(reader.GPU_PLAN,plan)
        command=[python,entry,'--run','--plan',str(reader.GPU_PLAN),'--output','{output}']
        manifest=dict(label=reader.LABEL,kind='diagnostic',diagnostic_timing=True,dispatch_allowed=True,automatic_promotion=False,gpus=[5],cpu_threads=1,worker_threads=1,max_ram_gib=8,timeout_seconds=120,max_gpu_memory_mib={'5':8192},source_sha256=dict(closure),command=command,decision='Synthetic archive proof')
        manifest_sha=dump(job/'job.json',manifest);actual=[v.replace('{output}',str(worker)) for v in command]
        launch=dict(job_sha256=manifest_sha,source_sha256=dict(closure),cores=[46],uuids=[reader.UUID],environment=dict(CUDA_VISIBLE_DEVICES=reader.UUID,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),command=actual,decision=manifest['decision'],gpus=[5],pid=123)
        dump(job/'launch.json',launch);receipt=dict(label=reader.LABEL,reason='completed',exit_code=0,timed_out=False,resource_violation=None,wall_seconds=5,gpus=[5],command=actual,decision=manifest['decision']);dump(job/'receipt.json',receipt)
        names=['scores','mask','dP','expected_FW','expected_BW','native_FW','native_BW','candidate_FW','candidate_BW'];proof_header={};payload=bytearray()
        for name in names:
            shape=[1,7436] if name=='mask' else [8,1,7436];length=2
            for x in shape:length*=x
            start=len(payload);payload.extend(bytes(length));proof_header[name]=dict(dtype='BF16',shape=shape,data_offsets=[start,len(payload)])
        encoded=json.dumps(proof_header).encode();proof_path=worker/'selected-rows.safetensors';proof_path.write_bytes(struct.pack('<Q',len(encoded))+encoded+payload)
        blocks=[dict(cycle=i//4,arm=('native','candidate','candidate','native')[i%4],calls=16,CUDA_event_ms_per_call=2 if i%4 in (0,3) else 1,synchronized_wall_ms_per_call=2 if i%4 in (0,3) else 1) for i in range(12)]
        summary={k:dict(native_median=2,candidate_median=1,native_over_candidate=2) for k in ('CUDA_event_ms_per_call','synchronized_wall_ms_per_call')}
        numerical=dict(full_elements=8*7436*7436,mismatched_raw_BF16_elements=0,full_BF16_bytes_exact=True,native_finite=True,candidate_finite=True,selected_native_equals_expected_bytes=True,selected_candidate_equals_expected_bytes=True,selected_rows=[0])
        result=dict(schema='e2b_softmax_resource_operation_v1',status='EXACT_ROW_SCHEDULING_SCREEN_COMPLETED',plan_sha256=plan_pin['sha256'],source_sha256=plan['source_sha256'],tokens=7436,heads=8,native_library=native,candidate_library=candidate,compile_receipt=compiled,fixture=fixture,fixture_metadata=metadata,
            resources=dict(CPU_affinity=[46],torch_threads=1,torch_interop_threads=1,visible_UUID=reader.UUID,GPU_capability=[12,0],current_compute_owners=[123],math_flags=dict(allow_tf32=False,allow_bf16_reduced_precision_reduction=False,allow_fp16_reduced_precision_reduction=False),peak_allocated_GPU_bytes=100000,peak_reserved_GPU_bytes=100000,peak_RSS_bytes=100000),wall_seconds=4,
            training_qualified=False,quality_qualified=False,performance_qualified=False,automatic_promotion=False,eligible_for_operation_timing=True,native_vs_candidate_numerical={k:copy.deepcopy(numerical) for k in ('FW','BW')},proof=dict(path=str(proof_path),sha256=reader.sha(proof_path)),timing={k:dict(blocks=copy.deepcopy(blocks),summary=summary,early_stop_more_than20pct_slower=False) for k in ('FW','BW')})
        result_path=worker/'operation.json';dump(result_path,result);expected=dict(manifest_sha256=manifest_sha,GPU_plan_sha256=plan_pin['sha256'],preparation_sha256=prepared_pin['sha256'],worker_sha256=closure[entry],python=python,worker=entry)
        admitted=reader.analyze(job,expected);assert admitted['both_APIs_consistent_diagnostic_gain'] and not admitted['performance_qualified'];checks.append('Complete synthetic actual archive/receipt/source/compiled/selected-byte/timing admission PASS; no actual source/model outputs read.')
        for label,change in [('full BF16 mismatch',lambda x:x['native_vs_candidate_numerical']['BW'].update(mismatched_raw_BF16_elements=1)),('foreign compute owner',lambda x:x['resources'].update(current_compute_owners=[456])),('TF32 enabled',lambda x:x['resources']['math_flags'].update(allow_tf32=True)),('original worker90s bound exceeded',lambda x:x.update(wall_seconds=91)),('wrong architecture',lambda x:x['resources'].update(GPU_capability=[8,9])),('unearned performance promotion',lambda x:x.update(performance_qualified=True)),('forged timing summary',lambda x:x['timing']['FW']['summary']['CUDA_event_ms_per_call'].update(native_median=3))]:
            altered=copy.deepcopy(result);change(altered);dump(result_path,altered);rejected(lambda:reader.analyze(job,expected),'Reject '+label)
        dump(result_path,result)
        bad=bytearray(payload);bad[0:2]=struct.pack('<H',0x7f80);proof_path.write_bytes(struct.pack('<Q',len(encoded))+encoded+bad);rejected(lambda:reader.proof(proof_path,[0]),'Reject nonfinite BF16 retained proof')
        bad=bytearray(payload);offset=proof_header['candidate_FW']['data_offsets'][0];bad[offset:offset+2]=struct.pack('<H',0x8000);proof_path.write_bytes(struct.pack('<Q',len(encoded))+encoded+bad);rejected(lambda:reader.proof(proof_path,[0]),'Reject signed-zero raw-byte disagreement')
        bad=copy.deepcopy(blocks);bad[0]['calls']=15;rejected(lambda:reader.blocks(dict(blocks=bad,summary=summary,early_stop_more_than20pct_slower=False)),'Reject changed complete-call count')
    # New provenance-only seams: source inverse and focused alias negatives.
    restored=copy.deepcopy(reader.single.body[0]);restored_calls=[]
    class Restore(ast.NodeTransformer):
        def visit_Call(self,node):
            if isinstance(node.func,ast.Name) and node.func.id=='provenance_digest':
                assert [ast.dump(n) for n in node.args]==[ast.dump(ast.Name(id=n,ctx=ast.Load())) for n in ('manifest','plan','path')]
                restored_calls.append(1);return ast.copy_location(ast.parse("manifest['source_sha256'][path]",mode='eval').body,node)
            return self.generic_visit(node)
    Restore().visit(restored)
    original=next(n for n in ast.parse(reader.BASIS.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='analyze')
    assert len(restored_calls)==1 and ast.dump(restored)==ast.dump(original)
    checks.append('One lookup inverseAST exact original admission/numerical/timing helper; all math/gates unchanged.')
    alias=str(reader.HERE/'e2b_softmax_resource_provenance_resume_20261008'/'synthetic-tool');digest='a'*64;original_path='/usr/local/cuda-13/synthetic-tool'
    alias_manifest={'source_sha256':{alias:digest}};alias_plan={'external_source_archive':{original_path:{'path':alias,'sha256':digest}}}
    assert reader.provenance_digest(alias_manifest,alias_plan,original_path)==digest
    checks.append('External original path binds exact project-local digest alias without importing compiler/framework.')
    changed=copy.deepcopy(alias_plan);changed['external_source_archive'][original_path]['sha256']='b'*64
    rejected(lambda:reader.provenance_digest(alias_manifest,changed,original_path),'Reject mismatched original/alias digest')
    changed=copy.deepcopy(alias_plan);changed['external_source_archive'][original_path]['path']='/tmp/foreign-alias'
    rejected(lambda:reader.provenance_digest(alias_manifest,changed,original_path),'Reject alias outside owned project provenance directory')
    rejected(lambda:reader.provenance_digest(alias_manifest,{'external_source_archive':{}},original_path),'Reject missing original provenance alias')
    report=dict(schema='e2b_softmax_resource_readout_CPU_proof_v1',status='PASS',checks=checks,source_sha256={str(Path(__file__).resolve()):reader.sha(__file__),str(Path(reader.__file__).resolve()):reader.sha(reader.__file__)},scope='Synthetic arrays/archives only. No framework/GPU/actual fixture or numerical/performance outcome reads.',framework_imports=0,GPU_calls=0,actual_result_reads=0,wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    with args.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=report['status'],checks=len(checks),wall_seconds=report['wall_seconds'],peak_RSS_bytes=report['peak_RSS_bytes'])))


if __name__=='__main__':main()
