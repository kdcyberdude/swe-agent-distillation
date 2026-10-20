"""Retain closed V120 attempts and report actual context occupancy."""
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
RUN = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_spec_mmap_local2d_setup8_b128_w240_m120_v120/runs/20261018T034444Z-ce585455')
RECORD = BASE / 'runs_spec_mmap_local2d_setup8_b128_w240_m120_v120' / RUN.name
sys.path.insert(0,str(ROOT/'benchmarks'))
from retain_inference import retain_episode


def write(name, value):
    (RECORD/name).write_text(json.dumps(value,indent=2)+'\n')


def main():
    attempts = sorted(p for p in (RUN/'prior_attempts').glob('*/*') if p.is_dir())
    attempts += sorted(p for p in (RUN/'episodes').glob('*') if p.is_dir())
    snapshots = {}
    starts, finishes = {}, {}
    for source in attempts:
        retained = retain_episode(source)
        candidates = [retained] if retained else []
        if source.is_relative_to(RUN/'prior_attempts'):
            original = RUN/'episodes'/source.parent.name
            address = hashlib.sha256(str(original.resolve()).encode()).hexdigest()[:16]
            candidates += [p.parent for p in (ROOT/'benchmarks/inference_records/episodes/external'/address).glob('*/retention_manifest.json')]
        for directory in candidates:
            manifest = directory/'retention_manifest.json'
            data = json.loads(manifest.read_text())
            snapshots[str(manifest.relative_to(ROOT))] = dict(
                manifest=str(manifest.relative_to(ROOT)),**{k:data[k] for k in
                ['source_directory','snapshot_sha256','instance_id','task_number','status']})
        provider = source/'provider_calls.jsonl'
        if provider.exists():
            for line in provider.open():
                row = json.loads(line)
                if row['type']=='start':starts[row['call_id']]=row
                if row['type']=='finish':finishes[row['call_id']]=row
    window = json.loads((RUN/'performance/window.json').read_text())
    begin,end = window['start_monotonic'],window['end_monotonic']
    def stats(values):
        values=sorted(values)
        return dict(min=values[0],median=statistics.median(values),p95=values[min(len(values)-1,int(len(values)*.95))],max=values[-1],mean=statistics.mean(values)) if values else None
    def cohort(ids):
        rows = [finishes[i]['usage'] for i in ids]
        return dict(calls=len(rows),prompt=stats([r['prompt_tokens'] for r in rows]),
            generated=stats([r['completion_tokens'] for r in rows]),combined=stats([r['total_tokens'] for r in rows]),
            combined_at_least_31000=sum(r['total_tokens']>=31000 for r in rows),
            combined_over_ceiling=sum(r['total_tokens']>32768 for r in rows))
    complete = [i for i in finishes if i in starts and isinstance(finishes[i].get('usage'),dict)]
    contained = [i for i in complete if starts[i]['model_started_ns']/1e9>=begin and finishes[i]['finished_ns']/1e9<=end]
    write('episode_evidence_index.json',dict(attempts=len(attempts),retained_snapshot_count=len(snapshots),snapshots=list(snapshots.values()),
        scope='Completed and partial attempts retained byte-exact; original and archived addresses can identify the same attempt. No runtime/cache deletion.'))
    write('context_occupancy_audit.json',dict(context_ceiling=32768,window=dict(start_monotonic=begin,end_monotonic=end),
        unique_started_calls=len(starts),all_completed_model_calls=cohort(complete),completed_calls_contained_in_measured_interval=cohort(contained),
        scope='Native provider usage including reasoning.32K is the ceiling, not a claim of full occupancy. Ongoing calls have no final usage; no accuracy qualification.'))
    print(json.dumps(dict(attempts=len(attempts),snapshots=len(snapshots),contained=cohort(contained)),indent=2))


if __name__=='__main__':main()
