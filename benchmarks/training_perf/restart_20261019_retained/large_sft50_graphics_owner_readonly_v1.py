"""Preserve sanitized, read-only evidence for the rejected graphics owner."""
from collections import Counter
from datetime import datetime,timezone
import hashlib,json,os,subprocess
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
process=Path('/proc/7872');env=dict(item.split(b'=',1) for item in (process/'environ').read_bytes().split(b'\0') if b'=' in item)
keys=(b'CUDA_VISIBLE_DEVICES',b'CUDA_DEVICE_ORDER',b'DISPLAY',b'PYOPENGL_PLATFORM',b'EGL_DEVICE_ID',b'NVIDIA_VISIBLE_DEVICES')
selected={key.decode():env[key].decode(errors='replace') for key in keys if key in env};assert selected['CUDA_VISIBLE_DEVICES']=='6'
libraries=sorted({line.split()[-1] for line in (process/'maps').read_text().splitlines() if any(name in line for name in ('libEGL','libGLX','libGLdispatch','libvulkan','libOpenGL'))})
devices=Counter()
for descriptor in (process/'fd').iterdir():
    try:target=os.readlink(descriptor)
    except OSError:continue
    if target.startswith(('/dev/nvidia','/dev/dri/')):devices[target]+=1
command=(process/'cmdline').read_bytes().replace(b'\0',b' ').decode().strip();assert command.startswith('python3 -s main.py ')
report=dict(schema='large_sft_unexpected_graphics_owner_readonly_v1',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),
    first_counter_failure=ref(A/'async_sustained_seed7_first_failure_v1.json'),PID=7872,start_ticks=int((process/'stat').read_text().split()[21]),
    command=command,cgroup=(process/'cgroup').read_text(),selected_environment=selected,loaded_graphics_libraries=libraries,device_fd_counts=dict(devices),
    systemd_properties=subprocess.check_output(['systemctl','show','start_luxe_gpu_stack.service','-p','DevicePolicy','-p','DeviceAllow','-p','FragmentPath','-p','DropInPaths','-p','MainPID','-p','ControlGroup','-p','KillMode','-p','Type','-p','RemainAfterExit','-p','SubState'],text=True),
    interpretation='ProcesswithCUDA_VISIBLE_DEVICES=6hasMediaPipeEGLlibrariesandopenNVIDIA/DRIdevicesacrossallphysicalcards. OpenFDsandloadedlibrariesdonotprovenewGPU0CUDAcomputeoridentifywhichlibrarycreatedthegraphicscontext. OriginalGPU0counterguardrejectedthisPIDasanewGowner. CUDAvisibilityalonestilldoesnotestablishdevicecounterisolation.',
    services_modified=False,signals_sent=False,CUDA_or_graphics_compute_run=False,physical_GPU6_compute_run=False,
    future_qualification='Keeporiginalstrictcounterownershipguardandallfailurebytes. Prepareareviewablescopedisolationremedybeforethenextsustainedattempt;unrelatedservicerestart/reconfigurationrequiresuserauthorization. Noautomaticservicechangeisadmittedbythisread-onlyinspection.',
    MFU_qualified=False)
path=A/'graphics_owner_readonly_inspection_v1.json'
with path.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(inspection=ref(path),services_modified=False,signals_sent=False,device_nodes=len(devices))))
