"""Default-off CPU preparation: source-only decode bound and bounded600 control delta."""
import argparse
import ast
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

H=Path(__file__).resolve().parent
B=H.parents[1]/'results/training_perf'
OUT=H/'baseline32k-unsloth103-functional-to-sustained-PREP-v1.json'
MODEL_SOURCE=B/'unsloth-large-package-source-v1/transformers/models/gemma4/modeling_gemma4.py'
SMALL=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v7.py'
LARGE=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v8.py'
CONFIGS={'E2B':H/'baseline32k-unsloth-E2B-official-sidecars-v1/config.json',
    'large_QAT':B/'unsloth-large-QAT-model-metadata-v2/config.json'}
HEADER=B/'unsloth-large-QAT-model-metadata-v2/model.safetensors.header.json'

def ref(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def node(text,name):
    return next(n for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)

def decode_inventory(name):
    """Execute actual constructor branches on metadata facades, never import a framework."""
    class Module:
        def __init__(self):pass
    class Linear:
        def __init__(self,k,n,bias=False):self.k=k;self.n=n;assert not bias
    text=MODEL_SOURCE.read_text()
    constructors=[node(text,n) for n in ('Gemma4TextMLP','Gemma4TextAttention')]
    tree=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+constructors,type_ignores=[])
    ast.fix_missing_locations(tree)
    scope=dict(nn=SimpleNamespace(Module=Module,Linear=Linear),Gemma4RMSNorm=lambda *a,**k:None,ACT2FN={'gelu_pytorch_tanh':None})
    exec(compile(tree,str(MODEL_SOURCE)+':actual-constructor-metadata','exec'),scope)
    cfg=json.loads(CONFIGS[name].read_text())['text_config'];c=SimpleNamespace(**cfg);matrices=[]
    for layer in range(c.num_hidden_layers):
        for kind in ('Gemma4TextAttention','Gemma4TextMLP'):
            module=scope[kind](c,layer)
            for projection,value in vars(module).items():
                if isinstance(value,Linear):matrices.append(dict(layer=layer,projection=projection,K=value.k,N=value.n,elements=value.k*value.n))
    decoder=sum(row['elements'] for row in matrices)
    lora=sum(32*(row['K']+row['N']) for row in matrices)
    ple=c.hidden_size_per_layer_input*c.hidden_size*3*c.num_hidden_layers
    head=c.vocab_size*c.hidden_size
    # Decoder PLE gates/projections and the one packed per-layer input projection execute;
    # the very large PLE lookup table is indexed by tokens, not scanned as a dense head.
    packed_bytes=decoder*(.5+2/32) if name=='large_QAT' else decoder*2
    native_header_checked=False
    if name=='large_QAT':
        header=json.loads(HEADER.read_text());total=0
        for row in matrices:
            group='self_attn' if row['projection'] in ('q_proj','k_proj','v_proj','o_proj') else 'mlp'
            stem=f"model.language_model.layers.{row['layer']}.{group}.{row['projection']}"
            p,s=header[stem+'.weight_packed'],header[stem+'.weight_scale']
            assert p['dtype']=='I32' and p['shape']==[row['N'],row['K']//8]
            assert s['dtype']=='BF16' and s['shape']==[row['N'],row['K']//32]
            total+=p['data_offsets'][1]-p['data_offsets'][0]+s['data_offsets'][1]-s['data_offsets'][0]
        assert total==packed_bytes and len(matrices)==410
        assert header['lm_head.weight']['shape']==[c.vocab_size,c.hidden_size]
        native_header_checked=True
    stream_bytes=int(packed_bytes+2*(ple+head));flops=4*(decoder+ple+head)
    intensity=flops/stream_bytes;dram=1792 if name=='large_QAT' else 1008;peak=209.5 if name=='large_QAT' else 165.2
    return dict(active_decoder_projections=len(matrices),active_decoder_weight_elements=decoder,
        PLE_projection_weight_elements=ple,tied_full_vocabulary_head_elements=head,text_active_rank32_LoRA_elements=lora,
        original_QAT_header_all410_shape_scale_storage_joined=native_header_checked,
        E2B_original_header_join_qualified=None if name=='E2B' else 'not_applicable',
        conditional_base_matrix_stream_bytes=stream_bytes,G2_one_token_linear_useful_FLOPs=flops,
        G2_base_linear_FLOP_per_byte=intensity,
        base_plus_FP32_LoRA_once_streamed_FLOP_per_byte=4*(decoder+ple+head+lora)/(stream_bytes+4*lora),
        nominal_single_device_DRAM_GB_s=dram,conditional_linear_TF_s_at_nominal_DRAM=intensity*dram/1000,
        conditional_linear_pct_of_one_device_nominal_BF16_peak=100*intensity*dram/1000/peak,
        scope='Conditional two-active-row one-token matrix sweep, not measured traffic, whole-model MFU or a hardware limit. Tied head counted once; embedding/PLE token lookups, cached vision/audio, inactive adapters excluded from dense scan. Attention/KV/norm/sampling/dequantization/intermediate traffic is separate.',
        runtime_conditions=['Actual represented model and all listed text projection branches execute; effective generation rows<=2 with separate useful/ended/padded row counts.',
            'One DRAM weight sweep per decode step is an assumption; actual L2/cache/reload/bandwidth required. A packed checkpoint alone does not prove fused INT4 execution.',
            'Actual INT4 fast/layout/quant-state.training/grad-enabled branch and BF16 dense dequant temporaries must be recorded. Training path intentionally dequantizes.',
            'Actual tied embedding/head storage identity and active LoRA dtype/cast/caching are runtime outcomes. No double credit for checkpoint duplicate tables.'],
        constructor_AST_sha256={n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest() for n in constructors})

def future_source(text,consumer_seconds):
    """Pure proposed control patch; root must freeze/admit a later actual worker."""
    assert consumer_seconds in (2400,3600)
    pairs=[('SCREEN_STEPS=2','SCREEN_STEPS=100'),('MAX_LOSS_ROWS=400','MAX_LOSS_ROWS=1600'),
        ('MAX_SECONDS=900',f'MAX_SECONDS={consumer_seconds}'),
        ("'Root-owned900s sharded consumer bound'",f"'Root-owned{consumer_seconds}s sustained consumer bound'"),
        ('deadline();assert state.global_step<SCREEN_STEPS;self.step_started=time.monotonic();self.step_UTC=utc()',
         "deadline();assert state.global_step<SCREEN_STEPS;self.step_started=time.monotonic();self.step_UTC=utc()\n                if state.global_step>=10 and 'sustained_window' not in result:\n                    result['sustained_window']=dict(t0=self.step_started,t0_UTC=self.step_UTC,end=self.step_started+600,continuous_seconds=600,start_global_step=int(state.global_step),scope='First predetermined real step boundary after original10-step LRwarmup; every intervening rollout/reward/learner/wait included.')"),
        ('self.audit=first_candidate or state.global_step+1==SCREEN_STEPS',
         "self.terminal=state.global_step+1==SCREEN_STEPS or ('sustained_window' in result and time.monotonic()>=result['sustained_window']['end'])\n                self.audit=first_candidate or self.terminal"),
        ('if self.audit and state.global_step+1<SCREEN_STEPS:assert genuine is True',
         'if self.audit and not self.terminal:assert genuine is True'),
        ('if state.global_step>=SCREEN_STEPS:control.should_training_stop=True','if self.terminal:control.should_training_stop=True'),
        ('assert trainer.state.global_step==SCREEN_STEPS and len(result[\'steps\'])==SCREEN_STEPS',
         "assert 2<=trainer.state.global_step<=SCREEN_STEPS and len(result['steps'])==trainer.state.global_step\n        assert 'sustained_window' in result and time.monotonic()>=result['sustained_window']['end'], 'Original100schedule ended before full600; retain partial without qualification'\n        result['sustained_window'].update(observed_end=time.monotonic(),completed_optimizer_steps=int(trainer.state.global_step),cycle_count_scope='Optimizer steps are not complete-cycle counts; join actual rollout/reward/learner ledgers separately.')")]
    changed=text
    for before,after in pairs:
        assert changed.count(before)==1,before;changed=changed.replace(before,after)
    inverse=changed
    for before,after in reversed(pairs):assert inverse.count(after)==1;inverse=inverse.replace(after,before)
    assert inverse==text
    compile(changed,'<PROPOSED-unadmitted-sustained-source>','exec')
    for name in ('program','activation_guard','functional_cuda_boundary','functional_forward_with_guard','functional_backward_with_guard',
        'bind_computational_guards','bind_head_specialization','head_operation_basis'):
        assert ast.dump(node(changed,name),include_attributes=False)==ast.dump(node(text,name),include_attributes=False)
    return changed,pairs

class EnergyMetadata:
    """Thread-safe passive NVML-reader facade; this preparer never initializes NVML."""
    def __init__(self):self.lock=threading.Lock();self.rows=[]
    def read(self,uuid,counter):
        before=time.monotonic_ns()
        try:value=counter();error=None
        except Exception as exc:value=None;error=type(exc).__name__
        after=time.monotonic_ns()
        row=dict(UUID=uuid,before_ns=before,after_ns=after,millijoules=value,error=error)
        with self.lock:
            assert len(self.rows)<48000;self.rows.append(row)
        return row

def prepare():
    assert os.sched_getaffinity(0)=={43} and not OUT.exists()
    inventory={name:decode_inventory(name) for name in CONFIGS}
    assert inventory['E2B']['active_decoder_projections']==205 and inventory['E2B']['G2_base_linear_FLOP_per_byte']==2
    small,pairs_small=future_source(SMALL.read_text(),2400);large,pairs_large=future_source(LARGE.read_text(),3600)
    energy=EnergyMetadata();assert energy.read('CPU-fixture',lambda:123)['millijoules']==123
    phase=H/'baseline32k-unsloth-GRPO-reference-phase-readout-v6.json';p=json.loads(phase.read_text())
    original=H/'baseline32k-unsloth32K-sustained-measurement-PREP-v1.json';old=json.loads(original.read_text())
    sources=[Path(__file__).resolve(),SMALL,LARGE,MODEL_SOURCE,HEADER,*CONFIGS.values(),phase,original,
        H/'baseline32k-unsloth-GRPO32K-observer-contract-v1.json',H/'baseline32k-unsloth-measurement-accounting-audit-v1.json',
        H/'baseline32k-inference600-observer-v1.py',H/'baseline32k-large-SFT600-observer-query600-binding-v1.py',
        H/'baseline32k-pm20-collector-v1.cpp',H/'sft_pm_prefix_readout_v5.py',H/'pm_pcie_calibration_readout_v1.py',
        H/'baseline32k-pm-preflight-v2.py',H.parents[0]/'energy.py',H.parents[0]/'telemetry.py',
        B/'unsloth-large-package-source-v1/unsloth/kernels/int4_packed.py']
    plan=dict(schema='baseline32k_unsloth103_functional_to_sustained_PREP_v1',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        default_off=True,dispatch_allowed=False,status='CPU_CONTROL_DELTA_PROVED_FUNCTIONAL_AND_STREAM_COUNTER_GATES_HELD',
        decision='After real genuine functional updates, measure one honest fixed600 complete-cycle baseline per matching32K-cap cohort, then profile dominant generation execution. No optimization or baseline promotion from preparation.',
        sources={str(x):ref(x) for x in sources},retained_stock6=dict(source=ref(phase),cohort=p['cohort'],new_steps=67,
            disjoint_host_components=p['disjoint_host_components'],scope=p['scope'],transferable_conclusion='Generation has highest observed time share. Shares are evidence from a separate4K/singleGPU continuation, not predicted32K sharded performance or GPU-time fractions.'),
        conditional_decode_inventory=inventory,
        causal_next_profile=dict(cost='After model functionalPASS, one separate retained-input warm decode diagnostic: <=64 actual calls/30s capture, <=256 passiveevents/16MiB metadata; total source-pinned consumer bound derived from actualstartup, not a whole100-step rerun.',
            identical_contract='Same model precision/scales/r32/G2/nativeSTOPPAD/sampling/inputs/policyepoch; no padded32K or more batch rows. Preserve original forward/return objects.',
            required_trace=['CPU launch/API intervals and actual CUDA kernel activity by GPU/stream to separate host dispatch gaps from dependent device waits.',
                'Actual grouped decoder stage and head spans; kernel route names, INT4 fast/dequant branch, fused/eager/compiled identity and current quant-state flags.',
                'Actual cache class/layer classes returned/stored shapes/storage identity; sharedKV source/copy targets and GPUcopies. No .item() perdecode.',
                'Join devicewide DRAM/PCIe endpoints to same validwindows; wire/P2P attribution requires copytrace/sourcebytes and peerdriver path, not raw NVMLbusy.'],
            decision_rule='Measured near-DRAM decode with G2 lowintensity prioritizes weighttraffic/representation and scheduling; large host/device gaps prioritize dispatch/graphs. Sequential layer placement requires real independent stages/microbatch pipeline for concurrency; parameters spread over GPUs alone do not create parallel usefulcompute.',
            pipeline_conditional_bound='For one dependent G2 decode, contiguous stages can require sum_i(bytes_i/BW_i) before nexttoken, pluscopies/gaps. sum(BW_i) is valid only for proven simultaneous independentwork, not inferred from sharding. Actualplacement/kernel overlaps unresolved.'),
        minimum_worker_delta=dict(proposed_only=True,protected_small=ref(SMALL),protected_large=ref(LARGE),
            exact_control_inverse_and_math_AST_passed=True,
            E2B_rendered_source_sha256=hashlib.sha256(small.encode()).hexdigest(),large_rendered_source_sha256=hashlib.sha256(large.encode()).hexdigest(),
            E2B_replacements=pairs_small,large_replacements=pairs_large,
            schedule='Original maxsteps100/warmup.1/linear/r32alpha64/G2/BNPO/rewards/sampling unchanged. Stop only at actual audited stepboundary after predetermined600, or100 with partial evidence. First real step after scheduled10warmup fixes t0; slow/zero-signal minutes retained.',
            persistence='No periodic full adapter copies. Existing initialhash/RNG and final ordinary adapter/optimizer/RNG; firstpositive-LR and terminal actualdeltas only. Metadata capacity1600 bounded for100schedule, no all-update delta coverage claim.',
            remaining_before_runtime='New rootflag/schema/cache namespace/sourcebasis candidateSHA/currentboot+owners+counteringress+observermounts and accurate sustainedresultscope must be frozen in actual laterworker; pure rendered prototype is NOT dispatchable.'),
        common_windows=dict(seconds=600,minutes=[[60*i,60*(i+1)] for i in range(10)],
            t0='Fixed monotonic+UTC real stepboundary emitted byworker afteroriginal10 LRwarmup, no select-best clipping. Runtime warmup/preheldout/control/checkpointstartup excluded separately.',
            complete_cycles='Interval includes generation, rewards, ref/old/current scoring, learner, optimizer, communications/waits. Boundary crossing cycles retain conservativeworkbounds; do not split tokens uniformly.',
            occupancy='Reuse existing _generate_single_turn CPU IDs with effective EOSinclusive/TRLPAD/truncmask and generationordinal/rowIDs; record learnerreuse separately. 32768combinedcap is not dense32768 occupancy.',
            quality='Actual finite nonzero signal and at leastone positiveLR nonzero parameterdelta plus completecycles. Genuine update audits are lowerbound coverage. Tiny fixedheldout remains pilotquality, broader/time-equivalent-quality unknown.'),
        numerator_route=dict(reuse='MinuteFlops.add_work/finish scalar accounting and strong completionquery boundary leaf only; vLLMadapter/modelgeometry not borrowed.',
            new_actual_source_adapter_required='Actual TF5.8/Unsloth generation/query/layer/head/pass completion seam joins perdevice/stream/activequery/cache/mask geometry. Model.generate wall is inadequate for precise minute FLOPs.',
            per_unit='Dense required linear2MKN and activeLoRA2Mr(K+N), attention4HqD*allowedpairs, required inputVJPs/A/BVJPs, intentional ref/old/current passes once. Checkpointreplay/dummy/padding/discardedhead work zero usefulcredit.',
            completion='Fresh fixed group16 withinphase/epoch can bound eventcount; sourceproof+actualpass/streamjoin beforecredit, no new fences, recycling or clockfit. Unknown/overflow/unjoined intervals -> uppernull, not extrapolation.',
            denominators=old['sustained_protocol'],perGPU_whole600_and_tenminutes=True,training_loop_vs_wholejob_vs_time_to_quality_separate=True),
        counters=dict(existing_source=ref(H/'baseline32k-pm20-collector-v1.cpp'),fresh_validation='Freshboot/driver/library/chip/metric availability and current isolated ownerlease run required; historical20/100ms passes do not qualifycurrent.',
            preflight='Use root-owned fresh all6 10s passivecounter screen afterready, existingcollectorcontract/all7FDs/active_lab_jobs=[] preserved; 60queue/45parent, <=8GiBhost/512MiBVRAMdeclared percard/setupdelta<=32MiB.',
            command_template='taskset -c ROOT_COLLECTOR_CPU existing_pinned_collector --collect CHIP PHYSICAL_GPU LAB_FD GPU_FD ACTUAL_OWNER_PIDS CAPTURE_SECONDS NEW_OUTPUT_DIRECTORY',
            period_ns=20000000,metrics=old['exact_counter_contract']['metrics'],
            scope='Devicewide DRAMtotal/read/write andPCIeRX/TX endpointbytes including declaredgraphics; not cablepayload/directP2Pproof. NVMLbusy/memorybusy/samplePCIe is separate.',
            validity='Original onepassCOUNTER+byteunits; setupmemory/ready, ownership/leases,currentlibrarypin, allanchor clockenvelope, nonoverlap/drain/stableimages/nooverflow/reset. Missing sample/clock validity keeps affectedwindow unknown.',
            capacity='<=1280s percapture, >=640target shortlybeforet0 and stop/drainafterfixed600. Predictcapacity fromactualcycleovershoot; six256MiBimages+beforefinalcopies≈3GiB pluslogs; 4GiBdiagnosticoutput reserve.'),
        energy=dict(code='EnergyMetadata.read accepts actual root NVMLcounter callable and retains before/after query brackets; metadata thread-lock and48000 rowcap only, not executed againsthardwarehere.',
            route='Root-owned 1Hz bounded rolling energyreads begin before t0 and cover throughafter600; eachboardUUID/mJ/querybracket, readonly counters. Allsixboards evenunused; CPU/PSU/RAM excluded.',
            rule=old['energy_contract']['conservative_window_rule'],missing='Exact common600/minute energy unknown without both-sided valid endpointbounds. Existing CSV serialunbracketed endpoints only support their own stated interval.'),
        root_admission_order=['Actual composed observer positivecases+native source incompatibility evidence joined honestly and freshbasis; failedprobe1/2/3 overallstatus never relabeled.',
            'Actual E2B/large functional completecycle >=2 callbacks and >=1 audited genuinepositiveLR update, strictmodel/head/boundarycounts, real packedbase/optimizer/KV GPUresidency andplacement.',
            'Separate short actualquery/stream/INT4cache/energycounter readiness and declared observeroff/on overhead screen. No successfulhistorical rerun without newneed.',
            'Freeze matching600worker+sourcegeometry/eventcaps/budget/inputs, rootall0-5exclusive reservation and source/AP/currentbootownerlease review, no concurrentperfcomparisons.',
            'One matchingcohort atatime, collectorready beforefixedt0; unchanged math runs through600 and terminalaudited boundary. Stop/reset onresourcefailure with retained partialreceipts.',
            'Afterclosedqueue/controller/model/counter/cleanup join, generate600+minute FLOP/DRAM/PCIe/energy bounds and scopeunknowns. Optimize only the measured bottleneck.'],
        bounded_cost=dict(proposed_E2B_consumer_seconds=2400,proposed_large_consumer_seconds=3600,
            root_choice='Proposal only; actualwarmup10cycles+600+largestcycleovershoot+startup/checkpoint/drain margin must fit, based on earned functionalrates. Otherwise hold and justify newcost beforeadmission.',
            training_RAM_GiB=48,collector_host_RAM_GiB=8,metadata_MiB=64,small_checkpoint_output_MiB=512,large_checkpoint_output_GiB=2,
            all6exclusive_performance=True,physical_GPU6_excluded=True,notifications_disabled=True),
        current_unknowns=['No fresh10332K fullcycle sustained600 measured yet.', 'Actual HF/Unsloth executed query/pass/stream/head ledger and observerunderload overhead notqualified.',
            'MeasuredDRAM/PCIe/launchgap/stageparallelism/cachetraffic and commonenergy unknown.', 'E2B originalheader join and actual tiehead/activeLoRA/INT4 branch unresolved.',
            'No25%MFU, hardwarelimit, speedup or broaderconvergence inferred from source roofline/stockbusy.'],
        preparation=dict(CPU=43,max_RAM_GiB=2,framework_GPU_model_tensor_DSO_Docker_AP_Git_calls=0,
            actual_source_constructor_and_QAT_header_CPU_checks_passed=True,pure_source_inverse_and_math_AST_preservation_passed=True,energy_metadata_fixture_passed=True))
    OUT.write_text(json.dumps(plan,indent=2)+'\n');print(json.dumps(dict(passed_CPU_preparation=True,artifact=ref(OUT))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true')
    if p.parse_args().prepare:prepare()
    else:print('{"default_off":true,"GPU_framework_Docker_AP_calls":0,"dispatch_allowed":false}')
