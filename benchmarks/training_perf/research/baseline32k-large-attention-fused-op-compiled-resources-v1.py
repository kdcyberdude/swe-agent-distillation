"""Read only this closed job's retained Triton artifacts; never load CUDA."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[3]
LABEL='baseline32k-large-attention-fused-op-numerical-AD102-v2'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
TOOL=Path('/usr/local/cuda-13.2/bin/cuobjdump')


def ref(path,limit):
    if path.is_symlink() or not path.is_file() or path.stat().st_size>limit:
        raise ValueError('Bounded retained regular artifact required')
    data=path.read_bytes()
    return data,dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))


def run():
    receipt,receipt_ref=ref(JOB/'receipt.json',2**20)
    receipt=json.loads(receipt)
    if receipt['label']!=LABEL or not receipt['finished_utc']:
        raise ValueError('Actual closed outer receipt required')
    cache=JOB/'worker/triton-cache'
    result=dict(schema='baseline32k_retained_Triton_resources_v1',queue_receipt=receipt_ref,
        source='Actual job-owned retained compilation artifacts; CPU inspection only',kernels=[],
        runtime_n_regs=None,runtime_n_spills=None,measured_occupancy=None,
        measured_spill_traffic=None,tensor_instruction_execution_verified=False,
        full_tail_specialization_mapping=None)
    if not cache.is_dir():
        result['unknown']='No job-owned compiled artifacts retained';return result
    files=list(cache.rglob('*'))
    if len(files)>256 or sum(p.stat().st_size for p in files if p.is_file())>64*2**20:
        raise ValueError('Bounded64MiB/256-entry job compilation cache')
    metadata=sorted(p for p in files if p.name=='_kernel.json')
    if len(metadata)>4:raise ValueError('Only actual full/tail operation specializations')
    _,tool_ref=ref(TOOL,32*2**20)
    result['CPU_resource_tool']=tool_ref
    for path in metadata:
        data,metadata_ref=ref(path,2**20);value=json.loads(data)
        if value['name']!='_kernel' or value['target']['backend']!='cuda' or value['target']['arch']!=89:
            raise ValueError('Actual SM89 fused-kernel artifact identity')
        row=dict(metadata=metadata_ref,shared_bytes=value.get('shared'),num_warps=value.get('num_warps'),
            num_ctas=value.get('num_ctas'),target=value['target'],triton_version=value.get('triton_version'),
            compiler_reported_n_regs=value.get('n_regs'),compiler_reported_n_spills=value.get('n_spills'))
        ptx,ptx_ref=ref(path.with_suffix('.ptx'),4*2**20)
        text=ptx.decode();cubin,cubin_ref=ref(path.with_suffix('.cubin'),4*2**20)
        row.update(PTX=ptx_ref,cubin=cubin_ref,
            PTX_mma_instructions_static=len(re.findall(r'\bmma\.sync\.',text)),
            PTX_local_loads_static=len(re.findall(r'\bld\.local\.',text)),
            PTX_local_stores_static=len(re.findall(r'\bst\.local\.',text)),
            PTX_virtual_register_declarations=re.findall(r'^\s*\.reg\s+[^;]+;',text,re.MULTILINE)[:16])
        process=subprocess.run([str(TOOL),'--dump-resource-usage',str(path.with_suffix('.cubin'))],
            capture_output=True,text=True,timeout=10,check=False)
        if len(process.stdout)+len(process.stderr)>65536:raise ValueError('Bounded CPU tool output')
        row['CPU_resource_inspection']=dict(exit_code=process.returncode,stdout=process.stdout,stderr=process.stderr)
        if process.returncode==0:
            for name in ('REG','STACK','SHARED','LOCAL','CONSTANT'):
                found=re.search(r'\b'+name+r':(\d+)',process.stdout)
                row['cubin_'+name.lower()]=int(found.group(1)) if found else None
        result['kernels'].append(row)
    result['resource_scope']='CUBIN register/local/shared declarations and static PTX opcodes, not runtime occupancy, spill bandwidth, executed tensor instructions or profiled launch counts. Triton3.7 runtime n_regs/n_spills are set by CUDA load_binary and were not retained.'
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.output is None:print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
    else:
        value=run()
        with args.output.open('x') as handle:json.dump(value,handle,indent=2,allow_nan=False);handle.write('\n')
        print(json.dumps(dict(kernels=len(value['kernels']),GPU_calls=0,path=str(args.output))))
