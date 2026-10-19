"""Exact primary-only command preparation; does not run Docker/nsys/GPU work."""
def nsys_profile(spec,spec_path,spec_sha):
    return [spec['nsys_binary'],'profile','--trace=cuda','--sample=none','--cpuctxsw=none','--capture-range=cudaProfilerApi','--capture-range-end=stop','--output='+spec['output_dir']+'/resident_lifetime','/usr/bin/python3',spec['runner_path'],'--spec',str(spec_path),'--spec-sha256',spec_sha]
def nsys_export(spec):
    return [spec['nsys_binary'],'export','--type=sqlite','--output='+spec['output_dir']+'/resident_lifetime.sqlite',spec['output_dir']+'/resident_lifetime.nsys-rep']
def docker_command(spec,spec_path,spec_sha):
    uuid='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
    if spec['GPU_uuid']!=uuid:raise ValueError('physicalGPU1 only')
    cmd=['docker','run','--rm','--name',spec['container_name'],'--network','none','--gpus','device='+uuid,'--cpus','8','--memory','32g','--shm-size','8g']
    env={'CUDA_VISIBLE_DEVICES':uuid,'ADK_MPK_ADMITTED':spec['queue_label'],'ADK_NSYS_CAPTURE_ADMITTED':'1','VLLM_ENABLE_V1_MULTIPROCESSING':'0','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MAX_JOBS':'1','TORCHINDUCTOR_COMPILE_THREADS':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONPATH':':'.join(spec['python_paths'])}
    for k,v in spec.get('runtime_environment',{}).items():
        if k not in ('LD_PRELOAD','LD_LIBRARY_PATH'):raise ValueError('unapproved runtime environment override')
        env[k]=v
    for k,v in env.items():cmd+=['-e',k+'='+v]
    for entry in spec['readonly_mounts']:
        cmd+=['--mount','type=bind,source='+entry['source']+',target='+entry['target']+',readonly']
    cmd+=['--mount','type=bind,source='+spec['output_dir']+',target='+spec['output_dir'],'--mount','type=bind,source='+spec['output_dir']+',target=/out']
    cmd+=['--entrypoint','/usr/bin/timeout',spec['image_id'],'--signal=TERM','--kill-after=15s','900s',*nsys_profile(spec,spec_path,spec_sha)]
    return cmd
