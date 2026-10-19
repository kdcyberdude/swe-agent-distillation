"""Prepare/admit one fixed full-quality shard after independent short evidence."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys

from prepare_partition import ROOT, HERE, PERF, sha, save
from prepare_policy_prefix import copy
from gpu_queue import validate
import inference_adk_31b_cast_quality as controller


def verify_resume(shard, offset, partition):
    expected=[(r['dataset'],r['zero_based_dataset_index']) for r in partition['proposed_shards'][shard]['cases']]
    observed=[];qualified=[]
    for path in sorted(HERE.glob('cast_quality_shard*_closed_audit_v*.json')):
        audit=json.loads(path.read_text())
        assert not audit['native_correct_candidate_incorrect'],'Stop full evaluation after original-correct loss'
        if audit['shard_number']!=shard:continue
        keys=[(r['dataset'],r['index']) for r in audit['independent_grades']]
        assert not set(keys)&set(observed),'Never select a preferred repeated response'
        observed+=keys
        if audit.get('completed_segment_no_loss_qualified',audit['shard_no_loss_qualified']):qualified+=keys
    assert observed==expected[:offset] and qualified==observed,'Continue only after the independently qualified first-response prefix'


def prepare(shard, offset, admit, version):
    admission = HERE/'cast_budget_failure_recovery_v1.json'; recovered = json.loads(admission.read_text())
    assert recovered['independent_short_evidence_passed'] and recovered['original_job_exit_code'] == 1 and recovered['original_bytes_and_status_preserved']
    plan = HERE/'cast_full_quality_partition_CPU_v2.json'; partition = json.loads(plan.read_text())
    assert type(shard) is int and 0 <= shard < len(partition['proposed_shards'])
    verify_resume(shard,offset,partition)
    name = f'cast_quality_shard{shard:02d}_offset{offset:03d}_{version}'
    extended=version in ('v4','v5')
    deadline,counter,hardbound=(980,1100,1300) if extended else (560,660,1100)
    spec = json.loads((HERE/'cast_budget_spec_v1.json').read_text()); driver = PERF/'inference_adk_31b_cast_quality.py'
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018')/('cast_quality_prepared_'+version); prepared.mkdir(exist_ok=True)
    for relative, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/relative; assert sha(source) == digest; copy(source, prepared/relative)
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for key in ('scheduler_module', 'partition_witness_module', 'budget_scheduler_module', 'policy_witness_module'):
        source = Path(spec[key]); target = bundle/source.name; copy(source, target); spec[key] = str(target)
    for filename in ('inference_31b_policy_witness.py', 'inference_adk_qat_attention_probe.py'):
        copy(PERF/filename, bundle/filename)
    integrity_path = HERE/'checkpoint_official_integrity_CPU_v1.json'; integrity = json.loads(integrity_path.read_text())
    assert integrity['official_weight_identity_matches'] and Path(integrity['model_file']).parent == Path(spec['overrides']['model_dir'])
    model_config_sha = json.loads((HERE/'norm_determinism_sm120_spec_v1.json').read_text())['model_config_sha256']
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver),
        quality_admission=str(admission), quality_admission_sha256=sha(admission), full_quality_plan=str(plan), full_quality_plan_sha256=sha(plan),
        shard_number=shard, case_offset=offset, weight_bytes=integrity['bytes_read'], weight_mtime_ns=integrity['mtime_ns'], model_config_sha256=model_config_sha)
    if extended:spec.update(quality_deadline_seconds=deadline,quality_counter_lifetime_seconds=counter)
    spec['overrides']['port'] = 20400+2*shard
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', spec['overrides']['port']))
    cache, context = controller.context(spec); cases = context[-1]
    caps = sum(controller.CAPS[kind] for kind, _ in cases)
    reference_tokens = sum(len(context[2][key]['token_ids']) for key in cases)
    spec['contract'] = (f'Full quality shard{shard:02d} offset{offset:03d}:fixed{len(cases)} canonical cases,{reference_tokens} reference outputtokens,{caps} naturalcap maximum. '
        'Full scope remains original1501/all1458 previously correct, including GSM340; this shard alone cannot qualify full quality. '
        'Prior cast-preserving matched near32K candidate51.5806% MFU/1.12839x and all30 public/repeat replies independently verified. '
        'Original exit1/stale quality-window remain preserved: impossible full1K-batch assertion from max461-token prompts caused the reporting failure; corrected native-cap guard has5 CPU regressions. '
        'No arithmetic/public-quality/frozen-logprob tolerance is relaxed. Bind the independent recovery/source/worker/codegen/raw-counter evidence, not a relabeled terminal success. '
        'SameQAT/BF16activation+KV/TP1PP6DP1/partition12,12,8,9,7,12/canonicalUUIDs0-5/.8/maxseq6/32K/2048capacity/native1Kcap/APCoff/V2/seven slots/cast-preservation1/otherinvarianceflags0. '
        'Original canonical prompts,globalB1/greedy42/natural512/1024/128; no answers/tests/reference continuations enter model prompts. Public graders and reference lengths remain host-side. '
        'Exactly first recorded response per fixed case, no resampling/reselection. Stop on first original-correct loss; retain every partial attempt. '
        f'{deadline}s post-ready admission deadline checked between requests; finish natural response before closure. Incomplete work remains incomplete, with an explicit next-case offset only after independent audit. '
        f'Actual policy/layers/serial1K-cap/cache0/preempt0 verified before/after; short prompts need not fill1K. Actual collector lifetime{counter}s; coverage is measured, never extrapolated. '
        'Separate six-board NVML samples cover cold model launch through cleanup, in addition to post-ready power/DRAM/PCIe. '
        'Observed first segment:14561 generatedtokens in560.95s plus126.92s cold/cleanup. Estimate this fixed continuation from reference outputtokens/26tokens persecond plus roughly130s cold/cleanup, prompt prefill and grading; response drift adds cost. '
        f'{hardbound}s queuehardbound;22CPU195GiBhost/Docker16CPU64GiB/exclusiveGPUs0-5/GPU6excluded. '
        'The original v1 first launch stopped before model startup/calls because its async sampler file was read before creation; preserve that terminal attempt. v2 waits for the file and real first samples, with a delayed-file CPU regression. v3 also records actual PP-rank/UUID/PID ownership automatically after model readiness. No arithmetic changes or completed-answer reruns. '
        'Cheap51-reply evidence cannot establish all1501 correctness, so this fixed bounded evaluation is needed. '
        +('Finite local primary coordination may admit the next exact canonical suffix only after independent closed-run qualification. Eight coordinator CPU regressions verify actual live dispatcher/fresh status, existing-handle waiting, pause preservation, exact-prefix/no-duplicate admission and stop-on-loss/incomplete audit. Original1501/all1458 scope only,8h admission bound/4GiB CPU-only coordinator, no external notifications or hardware changes. Each worker remains bounded and cannot launch successors itself. ' if version=='v5' else 'One shard at a time through sharedFIFO; no automatic successor or600s claim. ')
        +('Extended quality collector lifetime660->1100 and admission560->980, with ten worker/collector CPU regressions. Both previous groups required cold restarts for9/7-case suffixes; longer bounded coverage avoids that repeated130s startup while preserving every first response, canonical group, arithmetic and public gate. Actual collector commands and full work coverage are audited.' if extended else ''))
    sys.path.insert(0, str(prepared))
    loader = importlib.util.spec_from_file_location(name+'_CPU', prepared/'benchmark.py'); benchmark = importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.policy.base.configure(benchmark, spec, cache, policy=controller.policy.POLICY, extension=controller.policy.EXTENSION)
    benchmark.IMAGE = spec['image']; config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text()) | spec['overrides'], prepared)
    private = prepared/(name+'_CPU'); private.mkdir(exist_ok=True); command = benchmark.docker_command(config, prepared, private, 'CPU_NO_ENGINE')
    assert (config['context_length'], config['tensor_parallel'], config['pipeline_parallel'], config['data_parallel'], config['minutes']) == (32768, 1, 6, 1, 10)
    assert config['vllm_extra_args'] == spec['overrides']['vllm_extra_args']+['--scheduler-cls', 'inference_31b_prefill_budget.BudgetScheduler', '--worker-extension-cls', controller.policy.EXTENSION]
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and 'VLLM_PP_LAYER_PARTITION=12,12,8,9,7,12' in command
    for key, value in controller.policy.POLICY.items():
        assert command.count(key+'='+value) == 1
    installed = HERE/'cast_policy_prefix_CPU_v1.json'; assert json.loads(installed.read_text())['returncode'] == 0
    cpu = HERE/(name+'_CPU.json'); save(cpu, dict(passed=True, actual_original1501_context_checked=True, required_correct_cases=1458,
        selected_cases=len(cases), reference_output_tokens=reference_tokens, natural_generation_cap=caps, CPU_regressions=18 if version=='v5' else 10 if extended else 8,
        actual_frozen_launch_checked=True, installed_observer_CPU_sha256=sha(installed), GPU_devices=0, model_startups=0, command=command))
    path = HERE/(name+'_spec.json'); save(path, spec)
    sources = set(); pending = [driver, PERF/'inference_adk_admitted_campaign.py', PERF/'inference_31b_cast_policy_witness.py']
    while pending:
        source = pending.pop()
        if source in sources:
            continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for module in modules:
                dependency = PERF/(module.split('.')[0]+'.py')
                if dependency.exists():
                    pending.append(dependency)
    sources.update((path, cpu, admission, plan, integrity_path, installed, Path(__file__).resolve(), HERE/'recover_cast_budget.py',
        PERF/'test_inference_adk_31b_cast_quality.py', PERF/'test_inference_adk_31b_budget_canary.py', PERF/'gpu_queue.py', ROOT/'benchmarks/gpu_setup/run.py'))
    if extended:sources.update((PERF/'test_inference_adk_quality_counter_budget.py',HERE/'quality_extended_counter_budget_CPU_v1.json'))
    if version=='v5':sources.update((HERE/'continue_cast_quality.py',PERF/'test_inference_adk_quality_continuation.py',HERE/'quality_finite_coordination_CPU_v1.json',HERE/'quality_finite_coordination_decision_v1.json'))
    job = dict(label=f'adk-31b-cast-quality-shard{shard:02d}-offset{offset:03d}-20261018-{version}', kind='performance', gpus=list(range(6)), cpu_threads=22, worker_threads=1, max_ram_gib=195, timeout_seconds=hardbound,
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_admitted_campaign.py'), '--spec', str(path), '--output', '{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)}, decision=spec['contract'])
    validate(job); manifest = HERE/(name+'_job.json'); save(manifest, job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable, str(PERF/'gpu_queue.py'), 'status'], text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert not any(label.startswith('adk-31b-cast-quality-') for label in state['running']+state['pending']), 'One fixed shard at a time'
        for audit in HERE.glob('cast_quality_shard*_closed_audit_v*.json'):
            assert not json.loads(audit.read_text()).get('native_correct_candidate_incorrect'), 'Stop full evaluation after original-correct loss'
        subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, shard=shard, offset=offset, cases=len(cases), reference_generated_tokens=reference_tokens)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--shard', type=int, required=True)
    parser.add_argument('--offset', type=int, default=0); parser.add_argument('--admit', action='store_true')
    parser.add_argument('--version', choices=('v1','v2','v3','v4','v5'), default='v5')
    args = parser.parse_args(); prepare(args.shard, args.offset, args.admit, args.version)
