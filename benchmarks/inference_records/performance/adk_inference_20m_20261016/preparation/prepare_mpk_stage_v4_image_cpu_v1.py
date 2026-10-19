"""Check exact stage4 linker/import and real graph generation without GPUs."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
STAGE=ART/'mpk_staging_v4/source'
PREP=Path(__file__).resolve().parent
OUT=STAGE.parent/'CPU_image_checks_v1'
IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=False)
    cmd=['docker','run','--rm','--network','none','--cpuset-cpus','31','--cpus','1',
         '--memory','2g','-e','CUDA_VISIBLE_DEVICES=','-e','PYTHONDONTWRITEBYTECODE=1',
         '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
         '-e','PYTHONPATH='+str(STAGE/'python')+':'+str(ART/'runtime_dependencies_v2/python_deps')]
    for p in (STAGE,ART/'runtime_dependencies_v2/python_deps'):
        cmd+=['--mount',f'type=bind,source={p},target={p},readonly']
    code='import hashlib,json,pathlib,torch; denied=lambda *a,**kw: (_ for _ in ()).throw(RuntimeError("CPU import attempted CUDA access")); [(setattr(torch.cuda,n,denied)) for n in ["_lazy_init","init","is_available","device_count","current_device","get_device_capability","get_device_properties","set_device"]]; import mirage; import mirage.core; print(json.dumps({"mirage":mirage.__file__,"extension":mirage.core.__file__,"extension_sha256":hashlib.sha256(pathlib.Path(mirage.core.__file__).read_bytes()).hexdigest(),"CUDA_calls":0,"scope":"CPU import/linker compatibility only"}))'
    import_cmd=cmd+['--entrypoint','/usr/bin/timeout',IMAGE,'45s','/usr/bin/python3','-c',code]
    start=time.monotonic();r=subprocess.run(import_cmd,capture_output=True,text=True,timeout=60)
    receipt={'returncode':r.returncode,'wall_seconds':time.monotonic()-start,'command':import_cmd,
             'stdout':r.stdout,'stderr':r.stderr,'GPU_jobs':0,'model_startups':0}
    for p in (OUT/'import.json',PREP/'mpk_cpu/staging_v4_CPU_image_import_v1.json'):
        p.write_text(json.dumps(receipt,indent=2)+'\n')
    assert r.returncode==0,r.stderr
    state=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-32k-native-state-control-native030-20261017-v2/worker/generation/state/state.json'
    config=ROOT/'models/gemma-4-E2B-it/config.json'
    helper=ROOT/'benchmarks/training_perf/mpk_staging/e2b/integration_v4/prepare_full_graph_cpu.py'
    for p in (state,config,helper,helper.parent.parent/'device_v3'):
        cmd+=['--mount',f'type=bind,source={p.resolve()},target={p},readonly']
    cmd+=['--mount',f'type=bind,source={OUT},target={OUT}']
    graph_cmd=cmd+['--entrypoint','/usr/bin/timeout',IMAGE,'45s','/usr/bin/python3','-B',str(helper),
                   '--stage',str(STAGE),'--root',str(ROOT),'--state',str(state),
                   '--output',str(OUT/'generated_full_e2b_v1'),'--target','120']
    start=time.monotonic();r=subprocess.run(graph_cmd,capture_output=True,text=True,timeout=60)
    (OUT/'graph.stdout').write_text(r.stdout);(OUT/'graph.stderr').write_text(r.stderr)
    receipt={'returncode':r.returncode,'wall_seconds':time.monotonic()-start,'command':graph_cmd,
             'GPU_jobs':0,'model_startups':0,'helper_sha256':sha(helper),
             'scope':'Actual complete CPU graph codegen using native tensor metadata, not weight bytes or execution.'}
    for p in (OUT/'graph.json',PREP/'mpk_cpu/staging_v4_full_graph_image_v1.json'):
        p.write_text(json.dumps(receipt,indent=2)+'\n')
    assert r.returncode==0,r.stderr[-5000:]
    print(json.dumps({'CPU_import':'passed','full_graph':'passed','output':str(OUT)}))


if __name__=='__main__':main()
