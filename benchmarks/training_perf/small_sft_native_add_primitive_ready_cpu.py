"""Require completed replay evidence before building the primitive selector."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    output = root/'benchmarks/results/training_perf/small_sft70_20261016'
    queue = root/'benchmarks/results/training_perf/gpu_queue/jobs'
    prior = queue/'small-sft70-native-add-primitive-CPU-20261018-v2'
    terminal = json.loads((prior/'receipt.json').read_text())
    replay = output/'native-add-observer-replay-CPU-v2/result.json'
    raw = json.loads(replay.read_text())
    assert raw['passed'] and raw['rows'][1]['extra_nested_records']==42
    proof = output/'native-add-primitive-CPU-v2'
    reused = terminal['exit_code']==0 and terminal['reason']=='completed' and not terminal['timed_out']
    if not reused:
        # Retry only the established admission race, never a failed semantic/build gate.
        log = (prior/'log.txt').read_text()
        assert terminal['exit_code']==1 and not terminal['timed_out']
        assert 'FileNotFoundError' in log and str(replay) in log
        proof = args.output/'primitive'
        command = [sys.executable,str(Path(__file__).with_name('small_sft_native_add_primitive_counts_cpu.py')),
            '--output',str(proof)]
        child = subprocess.run(command,capture_output=True,text=True,timeout=210)
        (args.output/'child.stdout').write_text(child.stdout)
        (args.output/'child.stderr').write_text(child.stderr)
        assert child.returncode==0,child.stderr[-4000:]
    assert json.loads((proof/'result.json').read_text())['passed']
    library = proof/'selective/selective.so'
    result = dict(passed=True,reused_success=reused,proof_root=str(proof),
        library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        scope='Sequenced admission only: reuse a completed successful selector proof, or retry solely a missing-prerequisite race after original replay evidence passes. No semantic, native error, concurrency, numerical or resource gate changes; no CUDA allocation/model/MFU qualification.')
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
