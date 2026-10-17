"""CPU audit of one closed Qwen shard, then admission of one bounded successor."""
import argparse
import copy
import json
import os
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace

from gpu_queue import ROOT,enqueue,sha,validate
from inference_mirage_functional import full_contract,grade


def load(path):return json.loads(Path(path).read_text())


def checked_record(path):
    value=load(path)
    if not value.get('source_sha256'):raise ValueError('Audit lacks retained source hashes')
    for group in ('source_sha256','tensor_sha256'):
        for name,digest in value.get(group,{}).items():
            if sha(Path(name))!=digest:raise ValueError('Retained audit input changed: '+name)
    return value


def require_passed(paired,numerical,shard):
    if (paired['shard']!=shard or numerical['shard']!=shard or not paired['shard_complete'] or
            not paired['shard_paired_no_regression'] or paired['native_correct_candidate_incorrect'] or
            paired['exact_token_pairs']!=paired['paired_examples'] or not paired['native_BF16_identical'] or
            not numerical['completed'] or numerical['actual_active_bindings']!=paired['actual_input_audited_states'] or
            numerical['actual_active_bindings']<=0 or
            len(numerical['actual_inputs'])!=numerical['actual_active_bindings'] or
            any(not r['native_BF16_bits_equal'] or not r['original_checkpoint_weight_and_scale_hash_match'] or
                r['CPU_F64_relative_l2']>.01 or r['CPU_F64_max_error_over_reference_rms']>.1 or
                r['GPU_F64_reference_max_absolute_error']>1e-8 for r in numerical['actual_inputs'])):
        raise ValueError('Require complete exact paired quality and independent active-input audit')


def ordered_enqueue(queue,job,priority):
    validate(job);directory=queue/'jobs'/job['label']
    if directory.exists():
        if load(directory/'job.json')!=job:raise ValueError('Existing successor differs; preserve it')
        return
    enqueue(queue,job)
    ready=next(p for p in (queue/'ready').glob('*.json') if load(p)['label']==job['label'])
    ready.rename(ready.with_name(priority+'-'+job['label']+'.json'))


def successors(settings,base,shard,proofs):
    generation=copy.deepcopy(base);next_shard=shard+1
    generation['label']=f'adk-qwen-32k-mirage-functional-shard{next_shard:02d}-native030-20261016-v2'
    i=generation['command'].index('--shard');generation['command'][i+1]=str(next_shard)
    for path in proofs:generation['source_sha256'][str(path)]=sha(path)
    generation['source_sha256'].update(settings['controller_sources_sha256'])
    generation['source_sha256'][settings['self_spec']]=sha(Path(settings['self_spec']))
    generation['decision']=('Unchanged original full32K functional policy and v2 generator/spec/bundle. '
        f'Admit only shard{next_shard:02d} after closed shard{shard:02d} exact paired/no-loss and independent '
        'original-checkpoint/nativeBF16/FP64 audits pass. Reuse completed shards; no duplicate generation. '
        'Original full1319/164/18 cases, sampled42/43, natural8192/remaining32K clamp, xhigh/MTP4/FP8/FP32SSM/BF16KV, '
        'MP0/eager/APCoff/B6math-code/B1retrieval unchanged. Native fallbacks get zero Mirage work credit. '
        'All0-5exclusive/exclude6,7200squeue/6900inner/6960parent cleanup,22CPU195GiB/16CPU64GiBDocker. '
        'CPU successor must audit this closed shard before any further admission; no fullquality/promotion from partials.')
    cpu=dict(label=f'adk-qwen-32k-functional-audit-shard{next_shard:02d}-20261016-v1',kind='cpu',gpus=[],
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(Path(__file__).resolve()),'--spec',settings['self_spec'],
            '--shard',str(next_shard),'--output','{output}'],cpu_threads=2,worker_threads=1,max_ram_gib=12,timeout_seconds=7200,
        source_sha256=dict(generation['source_sha256']),decision='CPU-only independent audit of preceding closed bounded GPU shard. '
            'Preserve all failures, original quality policy and records. Admit at most one next GPU shard only after all gates pass; '
            'stop on any failed or incomplete evidence. GPU queue performance barrier orders this after its generation. '
            'Final shard runs the unchanged complete frozen full-corpus grader; no optimized configuration is promoted here.')
    return generation,cpu


def run(args,settings):
    if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':raise ValueError('Audit controller must own no CUDA devices')
    for name,digest in settings['controller_sources_sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('Audit controller source changed')
    source=Path(settings['quality_spec']);spec=load(source);full_contract(spec)
    if sha(source)!=settings['quality_spec_sha256'] or spec['shards']!=32:raise ValueError('Frozen full specification changed')
    queue=Path(settings['queue']);job=queue/'jobs'/f'adk-qwen-32k-mirage-functional-shard{args.shard:02d}-native030-20261016-v2'
    receipt=load(job/'receipt.json')
    if receipt['exit_code']!=0 or receipt['timed_out']:raise ValueError('Generation failed; stop before successor admission')
    base=load(job/'job.json')
    for name,digest in base['source_sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('Generation source changed')
    args.output.mkdir(parents=True,exist_ok=False);records=Path(settings['records']);preparation=records/'preparation'
    paired_path=preparation/f'qwen_functional_shard{args.shard:02d}_v2_closed_audit_v1.json'
    if paired_path.exists():paired=checked_record(paired_path)
    else:
        paired=runpy.run_path(settings['paired_auditor'])['audit'](job,source)
        paired_path.write_text(json.dumps(paired,indent=2)+'\n')
    # Stop on the paired gate before spending CPU time on independent tensor checks.
    if not paired['shard_paired_no_regression'] or paired['native_correct_candidate_incorrect']:
        raise ValueError('Paired functional regression; no next GPU shard admitted')
    numerical_path=preparation/f'qwen_functional_shard{args.shard:02d}_independent_inputs_audit_v2.json'
    if numerical_path.exists():numerical=checked_record(numerical_path)
    else:
        runpy.run_path(settings['input_auditor'])['audit'](args.shard);numerical=checked_record(numerical_path)
    require_passed(paired,numerical,args.shard)
    runpy.run_path(settings['retainer'])['retain'](job,records/f'qwen_functional_shard{args.shard:02d}_v2')
    state=json.loads(subprocess.check_output([str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/gpu_queue.py'),'status'],text=True))
    if state['sensing_error']:raise ValueError('Queue sensing failed; no successor admitted')
    if args.shard==spec['shards']-1:
        grade(SimpleNamespace(spec=source,output=args.output/'full_grade'),spec)
        result=load(args.output/'full_grade/summary.json')
        if not result['paired_no_regression_on_this_corpus']:raise ValueError('Full frozen functional grader failed')
        (args.output/'completion.json').write_text(json.dumps(dict(completed=True,full_frozen_grader_passed=True,promoted=False))+'\n')
        return
    generation,cpu=successors(settings,base,args.shard,[paired_path,numerical_path])
    for name,value in [('next_generation_job.json',generation),('next_audit_job.json',cpu)]:
        (args.output/name).write_text(json.dumps(value,indent=2)+'\n')
    ordered_enqueue(queue,generation,f'0-a29-{args.shard+1:02d}-generation')
    ordered_enqueue(queue,cpu,f'0-a30-{args.shard+1:02d}-audit')
    (args.output/'completion.json').write_text(json.dumps(dict(completed=True,shard=args.shard,promoted=False,
        next_generation=generation['label'],next_audit=cpu['label'],scope='One complete audited shard; full corpus and final600s qualification remain separate.'))+'\n')
    print(json.dumps(dict(shard=args.shard,paired_examples=paired['paired_examples'],next_generation=generation['label'])),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--shard',required=True,type=int,choices=range(3,32));parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,load(args.spec))
