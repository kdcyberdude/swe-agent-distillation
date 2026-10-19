"""CPU-only pinned-image Nsight help/version and dynamic-loader inspection.

Never profiles, exports a report, loads Torch or invokes any CUDA API.
"""
import argparse,hashlib,json,os,subprocess
from pathlib import Path

def inspect(tool_root,image_id):
    root=Path(tool_root).resolve();binary=root/'bin/nsys';target=root/'target-linux-x64'
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only preflight requires explicitly empty CVD')
    env=dict(os.environ,LD_LIBRARY_PATH=str(target)+':'+os.environ.get('LD_LIBRARY_PATH',''),OMP_NUM_THREADS='1')
    invocations=[['--version'],['profile','--help'],['export','--help']];records=[]
    for arguments in invocations:
        command=[str(binary),*arguments];reply=subprocess.run(command,env=env,text=True,capture_output=True,timeout=15)
        records.append({'argv':command,'returncode':reply.returncode,'stdout':reply.stdout,'stderr':reply.stderr})
    libraries=[binary.resolve(),target/'libToolsInjection64.so',target/'libToolsInjectionProxy64.so',target/'libcupti.so.13.4']
    hashes={};ldd=[]
    for path in libraries:
        hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        reply=subprocess.run(['/usr/bin/ldd',str(path)],env=env,text=True,capture_output=True,timeout=10)
        ldd.append({'path':str(path),'returncode':reply.returncode,'stdout':reply.stdout,'stderr':reply.stderr})
    profile=(records[1]['stdout']+records[1]['stderr']).lower();export=(records[2]['stdout']+records[2]['stderr']).lower()
    capture=all(s in profile for s in ('cudaprofilerapi','capture-range','capture-range-end','stop'))
    grammar=all(s in profile for s in ('--trace','--sample','--cpuctxsw','--output')) and capture
    sqlite='sqlite' in export and '--type' in export and '--output' in export
    dynamic=all(r['returncode']==0 and 'not found' not in (r['stdout']+r['stderr']).lower() for r in ldd)
    return {'passed':all(r['returncode']==0 for r in records) and capture and grammar and sqlite and dynamic,'image_id':image_id,'binary':str(binary),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'tool_root':str(root),'tool_files_sha256':hashes,'cudaProfilerApi_capture_supported':capture,'profile_argv_validated':grammar,'sqlite_export_supported':sqlite,'dynamic_libraries_available':dynamic,'commands':records,'ldd':ldd,'CUDA_VISIBLE_DEVICES':'','profiles_executed':0,'CUDA_API_calls':0,'scope':'CPU help/loader support only; CUPTI GPU collection still unverified'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tool-root',required=True);p.add_argument('--image-id',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    try:report=inspect(a.tool_root,a.image_id)
    except Exception as error:report={'passed':False,'error_type':type(error).__name__,'error':str(error),'profiles_executed':0}
    output=Path(a.output)
    if output.exists():raise ValueError('never overwrite preflight')
    output.write_text(json.dumps(report,indent=2)+'\n');raise SystemExit(0 if report['passed'] else 1)
