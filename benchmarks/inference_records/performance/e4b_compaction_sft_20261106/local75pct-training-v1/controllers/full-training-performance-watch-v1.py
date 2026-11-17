"""Quiet CPU-only TensorBoard bridge for the pinned full-training run."""
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
state=Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106')
sys.path[:0]=[str(state/'tensorboard-deps'),str(state/'cycle-sources-v8/benchmarks/training_perf')]
from torch.utils.tensorboard import SummaryWriter
from e4b_sft_mfu import PEAK,readout

output=state/'full-train-v8'
telemetry=Path('/alex/gemma_swe_artifacts/benchmarks/results/training_perf/e4b-compaction-three-epoch-v8/telemetry.csv')
seen=set()
measured=False
with SummaryWriter(str(state/'tensorboard/three-epoch-v4-performance'),flush_secs=10) as writer:
    while True:
        path=output/'events.jsonl'
        events=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        updates=[r for r in events if r['event']=='optimizer_step']
        for row in updates:
            key=row['host_end']
            if key in seen:continue
            seen.add(key)
            step=len(seen)
            writer.add_scalar('train/estimated_useful_matrix_mfu_percent',
                100*row['useful_matrix_flops']/(row['host_end']-row['host_begin'])/PEAK,step)
        if not measured and len(updates)>5 and updates[-1]['host_end']-updates[5]['host_begin']>=600:
            result=readout(output,telemetry)
            if result['status']=='complete' and result['telemetry']['coverage']:
                (output/'performance600.json').write_text(json.dumps(result,indent=2)+'\n')
                writer.add_scalar('sustained600/estimated_useful_matrix_mfu_percent',result['interval']['mfu_percent'],len(seen))
                writer.add_scalar('sustained600/processed_tokens_per_second',result['interval']['processed_tokens_per_second'],len(seen))
                for key in ('board_power_watts_mean','gpu_busy_pct_mean','memory_busy_pct_mean','board_energy_j'):
                    value=result['telemetry'].get(key)
                    if value is not None:writer.add_scalar('sustained600/'+key,value,len(seen))
                writer.flush()
                measured=True
        manifest=output/'manifest.json'
        if manifest.exists() and json.loads(manifest.read_text())['status']!='running':break
        cycle=state/'active-cycle-v8/status.json'
        if cycle.exists() and json.loads(cycle.read_text())['status']=='failed':break
        time.sleep(15)
