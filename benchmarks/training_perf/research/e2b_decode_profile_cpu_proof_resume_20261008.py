"""Tiny source/config/trace proof; original observer numerical proofs reused."""
import abc
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import types
import e2b_decode_profile_resume_20261008 as worker
import e2b_decode_profile_readout_resume_20261008 as reader


def main():
    began=time.monotonic();checks=[]
    def check(ok,name):
        if not ok:raise AssertionError(name)
        checks.append(name)
    def reject(fn,name):
        try:fn()
        except (ValueError,KeyError):checks.append(name);return
        raise AssertionError(name)
    for current,seamfile in [(Path(worker.__file__),'e2b-decode-profile-resume-20261008-source-seams-v1.json'),
        (Path(reader.__file__),'e2b-decode-profile-readout-resume-20261008-source-seams-v1.json')]:
        definition=json.loads((worker.HERE/seamfile).read_text());source=current.read_text()
        for seam in reversed(definition['seams']):
            count=seam.get('count',1);check(source.count(seam['after'])==count,current.stem+'_unique_inverse_'+str(len(checks)))
            source=source.replace(seam['after'],seam['before'])
        check(source==Path(definition['basis']).read_text(),current.stem+'_all_original_bytes_exact_after_inverse')
    check(worker.ARMS==reader.ARMS==['original'],'single_original_arm_only')
    config=worker.PROFILER_CONFIG
    check(config=={'profiler':'torch','ignore_frontend':True,'delay_iterations':8,'max_iterations':16,
        'torch_profiler_with_stack':False,'torch_profiler_with_flops':False,'torch_profiler_with_memory':False,
        'torch_profiler_use_gzip':False,'torch_profiler_dump_cuda_time_total':False,'torch_profiler_record_shapes':True},'exact_installed_bounded_profiler_flags')
    installed=worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    config_ast=ast.parse((installed/'config/profiler.py').read_text());declared={n.target.id for c in config_ast.body if isinstance(c,ast.ClassDef)
        and c.name=='ProfilerConfig' for n in c.body if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name)}
    check(set(worker.profile_config(Path('/tmp/fresh'))).issubset(declared),'all_installed_profiler_fields_exist')
    wrapper=ast.parse((installed/'profiler/wrapper.py').read_text());cls=next(c for c in wrapper.body if isinstance(c,ast.ClassDef) and c.name=='WorkerProfiler')
    namespace={'ABC':abc.ABC,'abstractmethod':abc.abstractmethod,'ProfilerConfig':object,
        'AbstractContextManager':object,'nullcontext':lambda:None,'logger':types.SimpleNamespace(info_once=lambda *_:None,debug=lambda *_:None,warning=lambda *_:None)}
    # Runtime annotation subscripting is suppressed without loading installed Torch/vLLM.
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),cls],type_ignores=[])
    exec(compile(ast.fix_missing_locations(module),'<installed WorkerProfiler>','exec'),namespace)
    class Fake(namespace['WorkerProfiler']):
        def _start(self):self.starts=getattr(self,'starts',0)+1
        def _stop(self):self.stops=getattr(self,'stops',0)+1
    fake=Fake(types.SimpleNamespace(delay_iterations=8,max_iterations=16));fake.start();observed=[]
    for i in range(1,30):fake.step();observed.append((i,fake.is_running))
    check([i for i,running in observed if running]==list(range(8,24)) and fake.starts==fake.stops==1,'installed_delay8_records16_worker_iteration_annotations')
    packet=json.loads((worker.HERE/'e2b-grpo-eight-request-resume-20261008-packet-v1.json').read_text())
    old=__import__('e2b_observer_actor_screen_v2_resume_20261008').actor_command(packet)
    argv=worker.actor_command(packet,Path('/tmp/fresh'))
    check(argv[:-2]==old and argv[-2]=='--profiler-config' and json.loads(argv[-1])==worker.profile_config(Path('/tmp/fresh')),
        'actor_native_argv_exact_plus_one_public_profiler_option')
    trace={'deviceProperties':[{'computeMajor':12,'computeMinor':0,'name':'synthetic'}],
        'traceEvents':[{'cat':'cpu_op','pid':123,'name':'aten::mm','ts':10,'dur':20,'args':{'Input Dims':[[1,1536],[1536,6144]]}},
            {'cat':'kernel','pid':0,'name':'synthetic_kernel','ts':12,'dur':4,'args':{'device':0}},
            {'cat':'kernel','pid':0,'name':'synthetic_kernel','ts':14,'dur':4,'args':{'device':0}}]}
    with tempfile.TemporaryDirectory() as temporary:
        output=Path(temporary);directory=output/'torch-profile';directory.mkdir();path=directory/'E2B_SMALL_GRPO_DECODE.pt.trace.json'
        def emit(v):path.write_text(json.dumps(v))
        emit(trace);inventory=worker.trace_inventory(output,123)
        check(inventory['visible_CUDA_devices']==[0] and inventory['kernel_count']==2,'one_SM120_actual_worker_CPU_PID_trace_admission')
        summary=reader.trace_summary(trace)
        check(summary['kernel_duration_sum_us']==8 and summary['kernel_interval_union_us']==6
            and summary['actual_CPU_Input_Dims_groups'][0]['Input_Dims']==[[1,1536],[1536,6144]],'raw_union_and_actual_InputDims_no_M1_guess')
        for label,fn in [('wrong_arch',lambda v:v['deviceProperties'][0].update(computeMajor=8)),
            ('second_device',lambda v:v['deviceProperties'].append({'computeMajor':12,'computeMinor':0})),
            ('wrong_worker_PID',lambda v:v['traceEvents'][0].update(pid=124)),
            ('foreign_GPU_event',lambda v:v['traceEvents'][1]['args'].update(device=1)),
            ('second_CUDA_PID',lambda v:v['traceEvents'][2].update(pid=1))]:
            bad=copy.deepcopy(trace);fn(bad);emit(bad);reject(lambda:worker.trace_inventory(output,123),'raw_trace_'+label+'_reject')
        emit(trace);second=directory/'second.pt.trace.json';second.write_text(json.dumps(trace));reject(lambda:worker.trace_inventory(output,123),'second_trace_reject');second.unlink()
        path.unlink();path.symlink_to(worker.HERE/'e2b-decode-profile-resume-20261008-source-seams-v1.json')
        reject(lambda:worker.trace_inventory(output,123),'symlink_trace_reject');path.unlink()
        with path.open('wb') as f:f.truncate(64*2**20+1)
        reject(lambda:worker.trace_inventory(output,123),'64MiB_trace_cap_reject')
        bad=copy.deepcopy(trace);bad['traceEvents'][1]['dur']=float('nan');reject(lambda:reader.trace_summary(bad),'nonfinite_trace_duration_reject')
    for entry in (worker,reader):
        value=subprocess.run([sys.executable,entry.__file__],capture_output=True,text=True,check=True)
        parsed=json.loads(value.stdout);check(parsed['dispatch_admitted'] is False and parsed['GPU_calls']==parsed['framework_imports']==0,entry.__name__+'_defaultoff_zero')
    check({'torch','triton','numpy','vllm'}.isdisjoint(sys.modules),'no_framework_or_array_imports')
    report={'schema':'e2b_decode_profile_CPU_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
        'source_sha256':{str(Path(m.__file__)):worker.sha(m.__file__) for m in (worker,reader)},
        'proof_source_sha256':worker.sha(__file__),'CPU':{'seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'affinity':sorted(os.sched_getaffinity(0))},'original_callback_and_owner_numeric_proofs_reused':True,
        'actual_new_trace_or_GPU_outputs_read':False,'GPU_calls':0,'framework_imports':0,
        'scope':'Installed profiler source class only under fake namespace; native argv inverse, source inverse, tiny raw trace/config/PID/arch/resource negatives. No model or actual new profile.'}
    with (worker.HERE/'e2b-decode-profile-resume-20261008-CPU-proof-v1.json').open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'CPU':report['CPU']}))


if __name__=='__main__':main()
