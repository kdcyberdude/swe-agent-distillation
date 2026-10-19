"""Exercise V266 on synthetic capture boundaries without any CUDA or model calls."""
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
TARGET = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/kernel_inventory_synthetic_CPU_v268')


if __name__ == '__main__':
    TARGET.mkdir(exist_ok=False)
    base = TARGET/'fixture/benchmarks/inference_records/performance/e2b_qat_20261017'
    prep = base/'preparation/mtp_uni_nsys_v261'
    prep.mkdir(parents=True)
    script = prep.parent/'retain_and_audit_v266.py'
    shutil.copyfile(HERE/script.name, script)
    helper = TARGET/'fixture/benchmarks/training_perf/inference_adk_qat_profile_readout.py'
    helper.parent.mkdir(parents=True)
    shutil.copyfile(ROOT/'benchmarks/training_perf'/helper.name, helper)
    database = TARGET/'synthetic.sqlite'
    with sqlite3.connect(database) as db:
        db.executescript('CREATE TABLE StringIds(id INTEGER,value TEXT); '
            'CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,deviceId INTEGER,demangledName INTEGER); '
            'CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(start INTEGER,end INTEGER,deviceId INTEGER);')
        db.executemany('INSERT INTO StringIds VALUES(?,?)', [(1,'void marlin::Marlin<fixture>'),(2,'fixture_other')])
        db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,?)',
            [(-100000,100000,0,1),(200000,400000,0,2),(300000,500000,0,2),
             (-1000000000,-900000000,0,1),(1000000,1100000,0,1)])
        db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES(?,?,?)',
            [(0,1000000,rank) for rank in range(6)]+[(-1000000,-500000,0)])
    digest = hashlib.sha256(database.read_bytes()).hexdigest()
    (prep/'closed_audit.json').write_text(json.dumps(dict(run=str(TARGET/'synthetic_run'),
        native_speculation_counter_evidence=dict(all_six_ranks_exercised=True),
        GPU_profile=dict(database=str(database),sha256=digest,bytes=database.stat().st_size,
            capture_interval_ns=[0,1000000],per_gpu=[dict(device=i,uuid=f'synthetic-{i}') for i in range(6)]))))
    record = base/'runs_mtp_uni_nsys_v261/synthetic_run'
    record.mkdir(parents=True)
    completed = subprocess.run([sys.executable,'-B',str(script)],capture_output=True,text=True,timeout=20)
    (TARGET/'stdout.txt').write_text(completed.stdout)
    (TARGET/'stderr.txt').write_text(completed.stderr)
    assert completed.returncode == 0, completed.stderr
    report = json.loads((record/'nsys_kernel_inventory_v266.json').read_text())
    first, *others = report['per_gpu']
    assert first['named_kernel_count'] == 3 and first['graph_span_count'] == 1
    assert first['named_kernel_union_ms'] == .4 and first['summed_named_kernel_ms'] == .5
    assert first['graph_span_union_ms'] == 1.
    assert all(row['named_kernel_count'] == 0 and row['named_kernel_union_ms'] == 0
        and row['name_heuristic_group_percent'] == {} and row['graph_span_union_ms'] == 1. for row in others)
    assert report['record_selection'] == dict(CUPTI_ACTIVITY_KIND_KERNEL_outside_capture=2,
        CUPTI_ACTIVITY_KIND_KERNEL_clipped_at_edges=1,CUPTI_ACTIVITY_KIND_GRAPH_TRACE_outside_capture=1)
    assert script.read_bytes() == (HERE/script.name).read_bytes()
    result = dict(passed=True,fixture_only=True,actor_calls=0,model_calls=0,GPU_calls=0,
        checked=['outside capture excluded','edge clipped','overlap union differs from sum',
            'graph spans separate','graph-only devices allowed'],
        source_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),retained_fixture=str(TARGET))
    with (HERE/'kernel_inventory_fixture_CPU_v268.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
