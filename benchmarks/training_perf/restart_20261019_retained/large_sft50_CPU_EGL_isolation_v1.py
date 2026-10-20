"""Bounded CPU software-EGL context check using MediaPipe's bundled dispatcher.

No Torch/CUDA/MediaPipe graph import, GPU workload, process signal or service
change. The pbuffer-only case is diagnostic if the upstream window case fails.
"""
import ctypes as C
from datetime import datetime,timezone
import hashlib,json,os,resource,signal,time,traceback
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
L=Path('/home/kd/anaconda3/envs/fx11/lib/python3.11/site-packages/mediapipe.libs')
E=L/'libEGL-48f73270.so.1.1.0';G=L/'libGLdispatch-64b28464.so.0.0.0';V=Path('/usr/share/glvnd/egl_vendor.d/50_mesa.json')
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
def write(p,value):
    with Path(p).open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
env=dict(CUDA_VISIBLE_DEVICES='',__EGL_VENDOR_LIBRARY_FILENAMES=str(V),LIBGL_ALWAYS_SOFTWARE='true',
    GALLIUM_DRIVER='llvmpipe',LP_NUM_THREADS='1',EGL_PLATFORM='surfaceless',MESA_SHADER_CACHE_DISABLE='true')
write(A/'CPU_EGL_isolation_cost_review_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),
    libraries=[ref(E),ref(G),ref(V)],environment=env,CPU_seconds=2,wall_seconds=10,address_space_bytes=2*2**30,
    CPU_affinity=sorted(os.sched_getaffinity(0)),services_modified=False,signals_sent=False,GPU_or_CUDA_work=False,
    decision='Earlier600collectorfailedonunexpectedComfyUIgraphicsownerwhileCUDA_VISIBLE_DEVICESwas6. VerifyMesa-onlysoftwareEGLwiththeactualbundledGLVNDdispatcherbeforeproposinganyservicechange. ExplicitvendorlistpreventsNVIDIA-vendorselection;LPoneCPUthread/software/surfaceless/noTorch/noCUDA/noGPUdraw.Noapplicationcompatibilityclaimfromthiscontext-onlycanary. Testupstreamwindow+pbufferattributesandreportpbuffer-onlydiagnosticseparately. CheapCPUworkdoesnotconsumeaGPUleaseorchangeFIFO. RejectNVIDIAlibraries/deviceFDs;keepfailures.'))
assert json.loads(V.read_text())['ICD']['library_path']=='libEGL_mesa.so.0'
assert all(Path(p).is_file() for p in (E,G))
assert int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024>=8*2**30
os.environ.update(env)
resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));resource.setrlimit(resource.RLIMIT_CPU,(2,3))
def timeout(*args):raise TimeoutError('Bounded CPU software-EGL context check')
signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGXCPU,timeout);signal.alarm(10)
began=time.monotonic();report=dict(schema='large_sft_CPU_EGL_isolation_v1',complete=False,passed=False,records=[],
    source=ref(archive),cost_review=ref(A/'CPU_EGL_isolation_cost_review_v1.json'),environment=env,
    services_modified=False,signals_sent=False,CUDA_calls=0,GPU_render_or_compute_calls=0,application_compatibility_qualified=False,MFU_qualified=False)
def mapped():
    return sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if '.so' in line})
def devices():
    found=[]
    for path in Path('/proc/self/fd').iterdir():
        try:target=os.readlink(path)
        except FileNotFoundError:continue
        if target.startswith(('/dev/nvidia','/dev/dri/')):found.append(target)
    return sorted(set(found))
def isolated():
    assert not any('libnvidia' in path.lower() or 'libcuda.' in path.lower() for path in mapped())
    assert not devices(),'CPU-only EGL must not open a GPU device'
def function(name,result,*arguments):
    value=getattr(egl,name);value.restype=result;value.argtypes=list(arguments);return value
try:
    isolated();C.CDLL(str(G),mode=C.RTLD_GLOBAL);egl=C.CDLL(str(E),mode=C.RTLD_GLOBAL)
    ptr=C.c_void_p;integer=C.c_int;uint=C.c_uint
    display=function('eglGetDisplay',ptr,ptr)(None);assert display
    major,minor=integer(),integer();assert function('eglInitialize',uint,ptr,C.POINTER(integer),C.POINTER(integer))(display,C.byref(major),C.byref(minor))
    isolated();report['EGL_version']=[major.value,minor.value]
    assert function('eglBindAPI',uint,uint)(0x30A0)
    choose=function('eglChooseConfig',uint,ptr,C.POINTER(integer),C.POINTER(ptr),integer,C.POINTER(integer))
    create=function('eglCreateContext',ptr,ptr,ptr,ptr,C.POINTER(integer))
    surface=function('eglCreatePbufferSurface',ptr,ptr,ptr,C.POINTER(integer))
    current=function('eglMakeCurrent',uint,ptr,ptr,ptr,ptr)
    for label,bits in (('upstream_window_and_pbuffer',5),('pbuffer_only_diagnostic',1)):
        # Same upstream v0.10.21 GLES3/config attributes, changing only the
        # declared window bit in the separately labeled diagnostic case.
        attributes=(integer*15)(0x3040,0x40,0x3033,bits,0x3024,8,0x3023,8,0x3022,8,0x3021,8,0x3025,16,0x3038)
        config,count=ptr(),integer();assert choose(display,attributes,C.byref(config),1,C.byref(count))
        row=dict(case=label,surface_bits=bits,matching_configs=count.value,context_created=False);report['records'].append(row)
        if not count.value:continue
        context=create(display,config,None,(integer*3)(0x3098,3,0x3038));assert context
        image=surface(display,config,(integer*5)(0x3057,1,0x3056,1,0x3038));assert image
        assert current(display,image,image,context)
        address=function('eglGetProcAddress',ptr,C.c_char_p)(b'glGetString');assert address
        get=C.CFUNCTYPE(C.c_char_p,uint)(address)
        row.update(context_created=True,vendor=get(0x1F00).decode(),renderer=get(0x1F01).decode(),version=get(0x1F02).decode())
        assert 'llvmpipe' in row['renderer'].lower();isolated()
        assert current(display,None,None,None)
        assert function('eglDestroySurface',uint,ptr,ptr)(display,image)
        assert function('eglDestroyContext',uint,ptr,ptr)(display,context)
    report['passed']=report['records'][0]['context_created']
    assert function('eglTerminate',uint,ptr)(display);report['complete']=True
except BaseException:
    report['error']=traceback.format_exc()
finally:
    signal.alarm(0);report.update(seconds=time.monotonic()-began,CPU_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_device_FDs=devices(),loaded_libraries=mapped())
    write(A/'CPU_EGL_isolation_v1.json',report)
print(json.dumps(dict(complete=report['complete'],passed=report['passed'],records=report['records'],error=report.get('error'),seconds=report['seconds'],peak_RSS_bytes=report['peak_RSS_bytes'])))
