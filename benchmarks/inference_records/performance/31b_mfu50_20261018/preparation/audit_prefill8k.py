"""Reuse independent matched-response audit and verify actual8192-token execution."""
import hashlib
import json
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[5];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_31b_prefill8k_audit import budget_witness


def audit():
    runpy.run_path(str(HERE/'audit_request_pipeline.py'))['audit']('v3')
    path=HERE/'request_pipeline_closed_audit_v3.json';result=json.loads(path.read_text())
    spec=json.loads((HERE/'request_pipeline_spec_v3.json').read_text())
    if 'run' in result:
        directory=Path(result['run']);config=json.loads((directory/'config.json').read_text());flags=config['vllm_extra_args']
        stepfile=directory/'request_pipeline_steps.jsonl'
        witness=budget_witness([json.loads(line) for line in stepfile.read_text().splitlines()] if stepfile.exists() else [])
        witness['actual_capacity8192']=flags[flags.index('--max-num-batched-tokens')+1]=='8192'
        result['prefill_budget_witness']=witness
        result['short_screen_passed'] &= (witness['actual_capacity8192'] and witness['actual_budget_invariants']
            and witness['actual8192_candidate_batches']>0)
        if not result['short_screen_passed']:result['conservative_gain']=None
        result['source_sha256'][str(directory/'config.json')]=hashlib.sha256((directory/'config.json').read_bytes()).hexdigest()
    else:
        directories=list((Path(spec['prepared'])/'runs').iterdir()) if (Path(spec['prepared'])/'runs').exists() else []
        if len(directories)==1:
            retainer=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'
            runpy.run_path(str(retainer))['retain'](directories[0],HERE.parent/'request_pipeline_v3/run')
    result['scope']+=' Actual8192-capacity engine in all phases; controls schedule2048, combined candidate uses singleton batches plus8192 prefill. Comparison to serial controls does not isolate marginal8K gain from earlier2K/isolated6 data across engines.'
    result['readout_wrapper_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    path.write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':audit()
