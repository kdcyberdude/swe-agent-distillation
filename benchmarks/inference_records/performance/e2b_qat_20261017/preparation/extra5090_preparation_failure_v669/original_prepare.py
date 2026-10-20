"""Prepare one additional-offer screen; retain the 4090 actor load unchanged."""
import importlib.util
import json
import os
from pathlib import Path
import resource
import runpy
import signal
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
CODE=ROOT/'benchmarks/training_perf'
PREP=HERE/'native_MTP2_extra5090_144_128_fd_v668'


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,1536*2**20));signal.alarm(120)
    spec=importlib.util.spec_from_file_location('derive',HERE/'query3_M32_v502_cache/prepare.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    proofs=[helper.derive(CODE/'inference_adk_qat_balanced_load_audit.py',
        CODE/'inference_adk_qat_extra5090_load_audit.py',[
            ('fixed 768-lane heterogeneous layout','816-lane additional5090 offer layout'),
            ('BATCHES=(144,144,112,112,112,144)','BATCHES=(144,144,128,128,128,144)'),
            ('fixed-total-balanced-first-offer-audit','additional5090-first-offer-audit')])]
    tests=CODE/'test_inference_adk_qat_extra5090_load_audit.py'
    proofs.append(helper.derive(CODE/'test_inference_adk_qat_balanced_load_audit.py',tests,[
        ('inference_adk_qat_balanced_load_audit','inference_adk_qat_extra5090_load_audit'),
        (',768)',',816)'),('median\'],55.5)',"median'],63.5)"),
        ('/work/task--r2-lane112','/work/task--r2-lane128')]))
    temporary=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/extra5090_CPU_v668');temporary.mkdir()
    env=dict(os.environ,PYTHONPATH=str(CODE),TMPDIR=str(temporary),CUDA_VISIBLE_DEVICES='')
    result=subprocess.run([sys.executable,'-B',str(tests),'-v'],env=env,capture_output=True,text=True,timeout=30)
    (temporary/'tests.log').write_text(result.stdout+result.stderr)
    print(result.stdout+result.stderr);result.check_returncode();assert 'Ran 4 tests' in result.stderr
    original=HERE/'prepare_native_MTP2_balanced_v622.py';text=original.read_text()
    begin=text.index('    decision=');end=text.index('    limits=',begin)
    decision="""    decision=('The valid uniform128control has44.0-45.5%lower MFU on5090ranks and52.7-55.7%on4090ranks '
        'with different work/cache mixes. The fixed-total144/112trial is slower, so retain every4090at128actor '
        'lanes and add16lanes per5090. Global demand rises768->816; this is not a fixed-work speed comparison. '
        'Original99scrapes show5090KV usage50-60% with little waiting, while4090s are near93-96%. '
        'CPU23.08average cores inside a26CPUquota and original200GiBcontainer/208GiBqueue bounds motivate '
        'one bounded offer test; extra actor RSS/reclaim/CPU pressure or cache reuse can offset gains. '
        'No linear concurrency-to-MFU forecast, per-rank pool inference, quality tolerance or global budget change.')
"""
    target=HERE/'prepare_native_MTP2_extra5090_generated_v668.py'
    proof=helper.derive(original,target,[
        (text[begin:end],decision),
        ('native_MTP2_balanced144_112_fd_v622','native_MTP2_extra5090_144_128_fd_v668'),
        ('BATCHES=[144,144,112,112,112,144]','BATCHES=[144,144,128,128,128,144]'),
        ('sum(BATCHES)==768','sum(BATCHES)==816'),
        ("descriptors['actor_lanes']==768 and descriptors['descriptor_demand_bound']==2560",
         "descriptors['actor_lanes']==816 and descriptors['descriptor_demand_bound']==2704"),
        ('global_actor_lanes=768','global_actor_lanes=816'),
        ('144,144,112,112,112,144','144,144,128,128,128,144'),
        ('Total768 lanes','Total816 lanes'),('global768','global816'),
        ('fixed-total heterogeneous native MTP2 concurrency screen','additional5090 native MTP2 offer screen'),
        ('fixed-total heterogeneous native concurrency screen','additional5090 native concurrency screen'),
        ('port=22440','port=22548'),('range(22440,22446)','range(22548,22554)'),
        ('balanced144-112','extra5090-144-128'),('20261020-v622','20261020-v668'),
        ("    assert bound['extra_args'][position]=='144'\n    bound['extra_args'][position]='128'",
         "    native_position=bound['extra_args'].index('--max-num-seqs')+1\n"
         "    assert bound['extra_args'][native_position]=='144'\n    bound['extra_args'][native_position]='128'"),
        ('    sources=[Path(__file__),',
         "    sources=[Path(__file__),BASE/'preparation/prepare_native_MTP2_extra5090_v668.py',\n"
         "        ROOT/'benchmarks/training_perf/inference_adk_qat_extra5090_load_audit.py',\n"
         "        ROOT/'benchmarks/training_perf/test_inference_adk_qat_extra5090_load_audit.py',")])
    runpy.run_path(str(target),run_name='__main__')
    helper.write(PREP/'extra_offer_derivation_v668.json',dict(passed=True,preparation=proof,load_audit=proofs,
        CPU_regressions=4,actual_actor_batches=[144,144,128,128,128,144],global_lanes=816,
        original_native_first_offer_payload_timestamp_guards_preserved=True,
        queue_reservation_GiB=208,container_memory_GiB=200,outside_margin_GiB=8,
        scope='Prepared only. All original runtime and numerical/quality gates remain; fresh '
              'exclusive admission and independent actual-layout/APC closure required before a screen.'))
