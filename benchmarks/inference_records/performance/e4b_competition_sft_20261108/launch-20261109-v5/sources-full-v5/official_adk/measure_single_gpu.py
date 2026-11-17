"""Measure the full public cohort with fixed semantics and bounded tuning knobs."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from uuid import uuid4

from single_gpu_readout import readout

HERE=Path(__file__).resolve().parent
KEYS={'e2b_concurrency','e4b_concurrency','max_num_seqs','max_num_batched_tokens','setup_slots','order'}


def measure(run_dirs,baseline,repository):
    results={}
    for size in ['e2b','e4b']:
        model='gemma-4-'+size+'-it-qat-w4a16-ct'
        results[size]=readout(run_dirs[size],model,repository)
    old={size:readout(baseline,'gemma-4-'+size+'-it-qat-w4a16-ct',repository) for size in results}
    contract=True
    for size,run in run_dirs.items():
        model='gemma-4-'+size+'-it-qat-w4a16-ct'
        for name in ['agent.yaml','prompts/system.md']:
            contract &= (run/model/'submission'/name).read_bytes()==(baseline/model/'submission'/name).read_bytes()
        current=json.loads((run/model/'server_config.json').read_text())
        original=json.loads((baseline/model/'server_config.json').read_text())
        contract &= all(current[k]==original[k] for k in ['model_dir','context_length','compaction_tokens',
            'compaction_interval','compaction_overlap','compaction_retain_events','max_tool_calls','max_turns','task_minutes'])
    return dict(total_seconds=sum(r['elapsed_seconds'] for r in results.values()),
        e2b_seconds=results['e2b']['elapsed_seconds'],e4b_seconds=results['e4b']['elapsed_seconds'],
        all_tasks_finished=all(r['unique_attempts']==129 and r['full_cohort'] for r in results.values()),
        generation_contract_identical=bool(contract),
        no_accuracy_regression=all(results[s]['resolved']>=old[s]['resolved'] for s in results),
        no_ungraded_regression=all(results[s]['graded']>=old[s]['graded'] for s in results),
        context_within_32768=all(r['max_served_combined_context']<=32768 for r in results.values()),
        e2b_resolved=results['e2b']['resolved'],e4b_resolved=results['e4b']['resolved'],
        e2b_mfu_percent=results['e2b']['useful_matrix_mfu_percent'],
        e4b_mfu_percent=results['e4b']['useful_matrix_mfu_percent'],
        e2b_power_w=results['e2b']['mean_power_w'],e4b_power_w=results['e4b']['mean_power_w'],
        e2b_mfu_lower=results['e2b']['useful_matrix_mfu_lower_percent'],
        e2b_mfu_upper=results['e2b']['useful_matrix_mfu_upper_percent'],
        e4b_mfu_lower=results['e4b']['useful_matrix_mfu_lower_percent'],
        e4b_mfu_upper=results['e4b']['useful_matrix_mfu_upper_percent'],
        results=results,run_directories={k:str(v) for k,v in run_dirs.items()},
        limitations='One stochastic full-cohort sample; no claim of generalization beyond this public cohort. MFU is dense-equivalent useful matrix work, not GPU busy or percentage of INT4 peak.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--repository-root',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--gpu-uuid',required=True)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--existing',type=Path,help='Read an existing genuine baseline, without launching inference')
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    if set(config)!=KEYS or config['order'] not in ['published','history']:parser.error('Invalid tuning configuration')
    for key in KEYS-{'order'}:
        if type(config[key]) is not int or not 0<config[key]<=32768:parser.error('Invalid positive integer knob: '+key)
    caps={'e2b_concurrency':128,'e4b_concurrency':64,'max_num_seqs':128,'max_num_batched_tokens':32768,'setup_slots':16}
    if any(config[k]>cap for k,cap in caps.items()):parser.error('Tuning exceeds bounded resource caps')
    args.output_root.mkdir(parents=True,exist_ok=True)
    output=args.output_root/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8])
    output.mkdir();(output/'tuning.json').write_text(json.dumps(config,indent=2)+'\n')
    runs={size:args.existing for size in ['e2b','e4b']} if args.existing else {}
    def interrupted(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    began=time.monotonic()
    if not args.existing:
        for size in ['e2b','e4b']:
            run=output/('agentic-'+size+'-'+output.name);runs[size]=run
            command=[sys.executable,str(HERE/'single_gpu.py'),'--output',str(run),
                '--competition-settings',
                '--repository-root',str(args.repository_root),'--gpu-uuid',args.gpu_uuid,'--models',size,
                '--task-minutes','180','--e2b-concurrency',str(config['e2b_concurrency']),
                '--e4b-concurrency',str(config['e4b_concurrency']),'--max-num-seqs',str(config['max_num_seqs']),
                '--max-num-batched-tokens',str(config['max_num_batched_tokens']),
                '--setup-slots',str(config['setup_slots'])]
            if config['order']=='history':command+=['--history',str(args.baseline/('gemma-4-'+size+'-it-qat-w4a16-ct')/'progress.jsonl')]
            (output/(size+'.command.json')).write_text(json.dumps(command)+'\n')
            process=None
            try:
                with (output/(size+'.log')).open('w') as log:
                    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    code=process.wait(timeout=max(1,2400-(time.monotonic()-began)))
                if code:raise RuntimeError(size+' runner failed: '+str(code))
            finally:
                if process and process.poll() is None:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=45)
                    except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                # Docker PID namespaces outlive a killed host CLI; clean only this exact run label.
                ids=subprocess.check_output(['docker','ps','-aq','--filter','label=gemma_eval_campaign='+run.name],text=True).split()
                if ids:subprocess.run(['docker','rm','-f',*ids],timeout=30,capture_output=True)
    result=measure(runs,args.baseline,args.repository_root)
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    (output/'result.yaml').write_text(json.dumps(result,indent=2)+'\n')
    if json.loads((output/'result.json').read_text())!=result:raise RuntimeError('Measurement write failed')
    print(json.dumps(result))


if __name__=='__main__':main()
