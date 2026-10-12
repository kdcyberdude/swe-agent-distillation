"""CPU-only context adaptation plan; emits no model/framework or GPU work."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORKER=HERE/'baseline32k-unsloth-GRPO-reference-worker-v3.py'
OFFICIAL=HERE/'baseline32k-unsloth-GRPO-official-v1.py'
OUTPUT=HERE/'baseline32k-unsloth-E2B-GRPO32K-derived-config-v2.json'
WORKER_SHA='78e8290807589b9a52b227dfcfd3564955faed436a4b4abf7abe9b8fed393f91'

def ref(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def build():
    assert ref(WORKER)['sha256']==WORKER_SHA
    spec=importlib.util.spec_from_file_location('_frozen_reference_source_only',WORKER)
    worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    original,transport=worker.program(OFFICIAL.read_bytes())
    before='max_seq_length = 4096';after='max_seq_length = 32768'
    assert original.count(before)==1
    derived=original.replace(before,after)
    assert derived.replace(after,before)==original
    ast.parse(derived);compile(derived,'<CPU-only derived official cells>','exec')
    oldtree=ast.parse(original);newtree=ast.parse(derived)
    changed=[(a,b) for a,b in zip(oldtree.body,newtree.body) if ast.dump(a)!=ast.dump(b)]
    assert len(oldtree.body)==len(newtree.body) and len(changed)==1
    a,b=changed[0];assert isinstance(a,ast.Assign) and isinstance(b,ast.Assign)
    assert ast.dump(a.targets[0])==ast.dump(b.targets[0])=="Name(id='max_seq_length', ctx=Store())"
    assert ast.literal_eval(a.value)==4096 and ast.literal_eval(b.value)==32768
    assert 'max_completion_length = max_seq_length - (maximum_length + 1)' in derived
    prior=json.loads((HERE/'baseline32k-unsloth-GRPO-functional-readout-v2.json').read_text())
    settings=prior['effective_args'].copy();settings['max_completion_length']=None
    lock=HERE/'baseline32k-unsloth-isolated-lock-v3.requirements.lock.txt'
    assert ref(lock)['sha256']=='1188de4f707d06b0c13d5b47235034b96d969e10f99714924248045d4a53b5d2'
    installed=HERE.parents[1]/'results/training_perf/unsloth-reference-package-source-v4/manifest.json'
    return dict(schema='baseline32k_unsloth_E2B_GRPO32K_derived_config/v2',status='CPU_PREPARED_NOT_GPU_ADMITTED',
        default_off=True,dispatch_allowed=False,framework_GPU_model_payload_calls=0,
        reference_worker=ref(WORKER),official=ref(OFFICIAL),source_plan=ref(Path(__file__).resolve()),
        exact_package_lock=ref(lock),actual_installed_source_manifest=ref(installed),
        exact_versions=dict(unsloth='2026.10.3',unsloth_zoo='2026.10.3',TRL='0.28.0',Transformers='5.5.0',PEFT='0.18.0',Accelerate='1.12.0',Torch='2.13.0+cu130',Triton='3.7.1',vLLM_installed=False,compressed_tensors_installed=False),
        version_contract='Keep existing101reference versions for E2B32K. LargeCTQAT requires separately pinnedTF>=5.8+CT and representedcheckpoint/kernel evidence; no comparable gain compounded across version/model/cohort changes. This E2B plan does not qualify the large cohort.',
        occupancy_contract='Maximum prompt+generation including specialtokens/EOS is32768. Originalprompt remains short; no padding/forcedlonggeneration. Record actual per-sequence prompt/completion/EOS lengths and learner mask lengths separately. Configuredcap is not a32768-saturated benchmark.',
        phase_quality_contract='Require actual genuine updates/completecycles, learner/inference/reward hostphase vsCUDAactive scope, numerical/pilot/broaderquality separately. CPU defaultcheckpointing and CPU speedreward remain declared; MFU/bandwidth unknown until measured.',
        source_edit=dict(before=before,after=after,inverse_exact=True,AST_changed_assignments=1),
        selected_original_program_sha256=hashlib.sha256(original.encode()).hexdigest(),
        selected_derived_program_sha256=hashlib.sha256(derived.encode()).hexdigest(),
        transport_changes=transport,combined_context_cap=32768,model_max_seq_length=32768,
        prompt_cap='Original tokenizer-derived maximum_length; not forcibly lengthened or padded.',
        max_completion_length='32768 - (actual maximum_length + 1), original one-token reserve retained',
        retained_reference_prompt_length=prior['prompt_length'],predicted_completion_cap_if_prompt_unchanged=32768-prior['prompt_length']-1,
        actual_token_length_histogram=None,actual_dense32768_occupancy=None,
        LoRA=dict(rank=32,alpha=64,dtype='Original runtime FP32 adapters; BF16 represented base/forward unchanged.'),
        generation_group_size=2,per_device_train_batch_size=1,gradient_accumulation_steps=2,
        generation_batch_size=2,steps_per_generation=2,stock_effective_settings_except_context=settings,
        original_workload=dict(dataset='Original1000 duplicate matrix-code prompts and answer0',
            rewards=['function_works','no_cheating','correctness_check','speed_check'],loss='BNPO',
            checkpointing='Original unsloth mode; actual wheel saves some activations on CPU. Preserve for reference; GPU-only checkpointing is a separate derived cohort.',
            fast_inference=False,model='Same E2B represented checkpoint and RO official sidecars'),
        next_root_owned_actions=[
            'Wait for CLOSED stock100 receipt and assess actual updates/learning/phase times; never mutate its33pinned sources.',
            'Create NEW private runtime from frozen source, changing only context literal above; retain official100-step scheduler and G2. No workload/precision/attention/reward substitution.',
            'CPU-check token accounting including specialtokens/EOS and generated loss/group mask handling; preserve text compatibility.',
            'Admit a bounded oneGPU fit/genuine-update screen after fresh sources/owners/leases/cache/peak budget. First LR0 is not genuine; at least the first positive-LR update is needed.',
            'If fit works, qualify≥600 consecutive steady wallseconds and completecycles with actual updates; label capacity vs observed lengths honestly.',
            'MultiGPU/sharding is a later explicit ownership/config cohort, with globalbatch/reward normalization and smallest24GiB fit proofs.'],
        candidate_screen=dict(active_GPU='SameGPU2 only; all0-5 reserved for controlled isolation, GPU6 excluded',
            CPU='0-3 after root fresh ownership check',host_RAM_GiB=48,
            proposed_whole_lifecycle_max_seconds=900,proposed_training_collection_max_seconds=360,
            output_max_MiB=512,admission='Root-only; no source/controller/AP or GPU run created by this plan.'),
        comparison_contract='New32768-cap cohort. Do not compound gains from4096reference, different actual lengths, allocation,batch,observer,model or objective. Actual MFU,HBM/PCIe bandwidth,energy and quality remain unknown.',
        preserved=dict(original_reward_function_AST=True,stock_G2=True,rank32=True,optimizer_scheduler_seed=True,
            processor_compatibility=True,full_frozen_runtime_untouched=True),
        numerical_training_quality_or_speedup_qualified=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if args.prepare:
        assert not OUTPUT.exists();data=build();OUTPUT.write_text(json.dumps(data,indent=2)+'\n')
        print(json.dumps(dict(CPU_plan_passed=True,output=ref(OUTPUT))))
    else:print('{"default_off":true,"framework_GPU_model_calls":0}')
