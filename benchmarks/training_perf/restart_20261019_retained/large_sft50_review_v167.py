"""Close expanded-storage results without promotion; bound the missing GPU0 evidence."""
from collections import Counter
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
path=A/'decode_expand_readout_v1.json';expanded=read(path);best=A/'decode_reuse_readout_v1.json';control=read(best)
assert expanded['passed'] and expanded['all18_owned_gradient_words_exact'] and expanded['all880_endpoint_words_exact']
assert expanded['measured_loop_MFU_percent']<control['measured_loop_MFU_percent']
D=Q/'large-sft50-decode-expand-model-20261020-v1';assert read(D/'receipt.json')['exit_code']==0
profiles=[]
for rank in range(6):
    result=read(D/f'worker/rank{rank}.result.json');sums=Counter()
    for row in result['stage_service_profiles'][-1]['samples']:sums[row['phase']]+=row['CUDA_stream_span_seconds']
    profiles.append(dict(rank=rank,packet_span_sums_seconds=dict(sums),sum_seconds=sum(sums.values()),
        peak_allocated_bytes=result['peak_GPU_allocated_bytes'],peak_reserved_bytes=result['peak_GPU_reserved_bytes'],
        frozen_weight_residency=result['prepared_weights_after_close'].get('decoded_weight_residency')))
egl=A/'CPU_EGL_isolation_v1.json';software=read(egl);assert software['complete'] and not software['passed']
assert not software['records'][0]['context_created'] and software['records'][1]['context_created']
assert 'llvmpipe' in software['records'][1]['renderer'].lower() and not software['GPU_device_FDs']
report=dict(schema='large_sft_first_principles_review_v167',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v166.json'),
    goal_status='active',current_goal_turn_classification='progress',
    expanded_storage=dict(readout=ref(path),receipt=ref(D/'receipt.json'),preflight=ref(A/'decode_expand_preflight_v1.json'),watcher=ref(A/'decode_expand_watcher_v1.json'),
        energy_tail=ref(A/'decode_expand_energy_tail_v1.json'),whole_queue_seconds=expanded['whole_queue_job_seconds'],
        measured_loop_MFU_percent=expanded['measured_loop_MFU_percent'],mean_complete_update_seconds=expanded['mean_complete_update_seconds'],
        peak_trainer_RSS_GiB=expanded['peak_trainer_rss_GiB'],all18_gradient_and880_endpoint_words_exact=True,all_original_caps_and_diagnostics_passed=True,
        speed_promoted=False,source_commit='8796bb5231d',CPU_tests='3passed0.34s',
        interpretation='50.68855 vs50.79468 is no demonstrated improvement; two-update difference is too small to establish a causal regression. ExtraGPU0/GPU4memory and all-rank lookahead fit and preserve every actual state word, but do not justify another600 by themselves.'),
    best_short=dict(readout=ref(best),measured_loop_MFU_percent=control['measured_loop_MFU_percent'],all18_gradient_and880_endpoint_words_exact=True),
    current_packet_profiles=profiles,profile_scope='CUDA event spans include enqueue gaps and waits. GPU0 remains a candidate for deeper measurement, not a proven kernel or hardware bottleneck.',
    CPU_software_EGL=dict(readout=ref(egl),cost=ref(A/'CPU_EGL_isolation_cost_review_v1.json'),source=ref(H/'restart_20261019_retained/large_sft50_CPU_EGL_isolation_v1.py'),
        complete=True,original_window_case_passed=False,pbuffer_only_diagnostic_passed=True,renderer=software['records'][1]['renderer'],
        seconds=software['seconds'],peak_RSS_bytes=software['peak_RSS_bytes'],application_compatibility_qualified=False,services_modified=False,signals_sent=False,
        primary_sources=['https://raw.githubusercontent.com/google-ai-edge/mediapipe/v0.10.21/mediapipe/gpu/gl_context_egl.cc',
            'https://raw.githubusercontent.com/google-ai-edge/mediapipe/v0.10.21/setup.py','https://raw.githubusercontent.com/NVIDIA/libglvnd/master/src/EGL/libeglvendor.c','https://docs.mesa3d.org/envvars.html'],
        interpretation='Originalwindow+pbufferprobehasnomatchingconfig;retainitsFalsegate. Pbuffer-onlycontextusesactualbundledEGL/GLdispatchandMesa llvmpipe. UpstreamGPU-enabledPythonsetupdefinesMEDIAPIPE_OMIT_EGL_WINDOW_BIT,soitsconfigurationmatchesthepositivediagnostic,buttheactualapplication/buildflagsremainunverified. Mesa emittedPCI-device-probewarningsduringinitialization;emptyfinalFDsnapshotsdoNOTproveabsenceoftransientdeviceopens. NoCUDAorGPUdrawwasrequested, noNVIDIAvendorlibrarywasmappedatcheckpoints, andnoexistingprocess/servicewaschanged.'),
    longer_CPU_foundation=dict(worker_commit='d47c5a790d6',worker_tests='2passed0.34s',controller_reader_commit='f09555e1375',controller_reader_tests='3passed0.44s',
        original_collector_owner_integrity_energy_cost_and_common600_stopping_code_unchanged=True,GPU_admitted=False),
    next_decision=dict(implemented=True,GPU_admitted=False,
        candidate='Best closed50.79468 recipe, same worker/update bytecode and31 caches. One GPU0-only partial trace:8document2 forward+8backward packets including468-rowtail; bothCPU/CUDA collectiondisabledoutside. Successful selected operations have explicitdevice joins; failures keep original peer cleanup. Capture26actual full1024-row GPU0 gate/up/globalQ derivative inputs only in reset warmup. Keep shapes/stacks/memory/FLOP recordingoff,512MiBtracecap,164GiBtrainer/unchanged22-28GiBdevicecaps and original720-780-810seconds. No frozen-weight export. All18gradients/880statewords must match control. Instrumented timing cannot promote MFU. Actualoperatorcostsandtargetinputsarecheaperthananotherunmodified600orblindarithmetic/native-GEMMchange.',
        CPU_tests='5passed1.97s: original worker/deep reader; all16CPU+CUDA toggles and successful joins; failed-operation path; inherited hook restoration; warm-only exact native-result capture; recipe/cap gates'),
    historical_unique_CPU_tests=1259,sustained_admitted=False,goal_completed=False,MFU_qualified=False,training_quality_qualified=False,
    remaining='Continuous600/alltenminutes/same-windowDRAM-PCIe-energy; matched longer native held-out seeds7/11; whole-job time/energy to equivalent quality. Original strict graphics-owner rejection remains intact.')
output=A/'first_principles_review_v167.json'
with output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(output),best_short_MFU=control['measured_loop_MFU_percent'],expanded_short_MFU=expanded['measured_loop_MFU_percent'],expanded_speed_promoted=False,goal_status='active')))
