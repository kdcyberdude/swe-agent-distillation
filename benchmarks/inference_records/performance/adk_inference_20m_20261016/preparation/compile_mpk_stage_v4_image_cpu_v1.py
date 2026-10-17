"""Reuse exact image compiler commands for reviewed stage4; no GPU access."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
PREP=Path(__file__).resolve().parent
STAGE=ART/'mpk_staging_v4/source'
GENERATED=STAGE.parent/'CPU_image_checks_v1/generated_full_e2b_v1'
OUT=STAGE.parent/'full_e2b_scheduler_compile_image_v1'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=False)
    prior=json.loads((PREP/'mpk_cpu/staging_v3_full_resource_audit_v2.json').read_text())
    receipt={'completed':False,'GPU_admission_allowed':False,'image':prior['image'],
             'stage_root':str(STAGE),'generated_source_path':str(GENERATED/'full_e2b.cu'),
             'compiler_version':prior['compiler_version'],'GPU_runtime_calls':0,
             'model_startups':0,'results':[],'source_sha256':{}}
    for row in prior['results']:
        arch=row['arch']
        cmd=[x.replace('mpk_staging_v3','mpk_staging_v4')
             .replace('generated_full_e2b_fixed_view_v1','CPU_image_checks_v1/generated_full_e2b_v1')
             for x in row['command']]
        start=time.monotonic();r=subprocess.run(cmd,capture_output=True,text=True,timeout=140)
        (OUT/f'sm{arch}.stdout').write_text(r.stdout);(OUT/f'sm{arch}.stderr').write_text(r.stderr)
        result={'arch':arch,'command':cmd,'returncode':r.returncode,
                'wall_seconds':time.monotonic()-start,'current_resource_gate_passed':False}
        if r.returncode==0:
            resource_cmd=cmd[:cmd.index('--entrypoint')]+['--entrypoint','/usr/local/cuda/bin/cuobjdump',
                prior['image'],'--dump-resource-usage',str(OUT/f'chain_sm{arch}.so')]
            usage=subprocess.run(resource_cmd,capture_output=True,text=True,timeout=30)
            assert usage.returncode==0,usage.stderr
            (OUT/f'sm{arch}.resources').write_text(usage.stdout)
            match=re.search(r'Function _Z13worker_kernel[^\n]*:\n\s*([^\n]+)',usage.stdout)
            assert match,usage.stdout
            static=int(re.search(r'SHARED:(\d+)',match[1])[1]);reserved=(4 if arch==89 else 5)*1024
            result.update(binary_sha256=sha(OUT/f'chain_sm{arch}.so'),worker_static_shared_bytes=static,
                current_reserved_static_bytes=reserved,current_dynamic_bytes=99*1024-reserved,
                current_per_block_total=static+99*1024-reserved,actual_arch_per_block_limit=99*1024,
                current_resource_gate_passed=static<=reserved)
        receipt['results'].append(result)
        (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='command'}),flush=True)
        if r.returncode:print(r.stderr[-5000:],flush=True);break
    receipt['completed']=len(receipt['results'])==2
    receipt['GPU_admission_allowed']=receipt['completed'] and all(r['returncode']==0 and r['current_resource_gate_passed'] for r in receipt['results'])
    paths=[GENERATED/'full_e2b.cu',STAGE/'src/kernel/runtime.cc',STAGE/'include/mirage/persistent_kernel/persistent_kernel.cuh',
           STAGE/'include/mirage/persistent_kernel/runtime_header.h',STAGE/'include/mirage/persistent_kernel/tasks/gemma4/gemma4_attention.cuh',
           STAGE/'python/mirage/mpk/persistent_kernel.py']
    receipt['source_sha256']={str(p):sha(p) for p in paths}
    receipt['scope']='Actual image whole-worker resource gate only; runtime numerical, dispatch, scheduling and quality gates remain mandatory.'
    for p in [OUT/'receipt.json',PREP/'mpk_cpu/staging_v4_full_resource_audit_v1.json']:
        p.write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':main()
