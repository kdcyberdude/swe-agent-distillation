from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_fresh_attention_qualification as qualification
from benchmarks.training_perf.test_large_sft_fresh_attention_probe import manifest


def report_and_plan():
    capture=manifest();source=dict(path='producer.py',sha256='source')
    capture['lineage'].update(capture_source=source,initial_adapter_sha256='initial')
    blocks=[[start,min(start+1024,32212)] for start in range(0,32212,1024)]
    checks=[]
    for arm in ('single_token_frame','single_token_zero'):
        identities=[('Y',start,end) for start,end in blocks]+[(name,start,end) for start,end in reversed(blocks) for name in ('gQ','gK','gV')]
        for name,start,end in identities:
            zero=arm=='single_token_zero' and name!='Y'
            checks.append(dict(arm=arm,name=name,start=start,end=end,elements=(end-start)*(4 if name in ('gK','gV') else 32)*512,
                finite=True,all_represented_bytes_equal=True,zero_incoming=zero,comparison='exact_zero' if zero else 'native_reference'))
    metric=dict(policy_version='v3_predeclared_representation_excess',finite=True,passed=True,relative_L2=.001,
        max_representation_excess_over_RMS=.01,significant_outlier_count=0,exact_zero_row_leakage_count=0)
    fp64={str(head):dict(selection=dict(positions=qualification.probe.metadata.oracle.positions(32212),
        query_heads=list(range(head*8,(head+1)*8)),kv_heads=[head]),
        metrics={name:dict(metric) for prefix in ('','actual_model_') for name in (prefix+'Y',prefix+'gQ',prefix+'gK',prefix+'gV')}) for head in (0,3)}
    plan=dict(physical_gpu=2,source_sha256={},GPU_cap_bytes=12*2**30,host_cap_bytes=12*2**30,capture_source=source)
    report=dict(schema='large_sft_fresh_actual_global47_FP64_v1',passed=True,physical_gpu=2,tokens=32212,source_sha256={},
        original_FP64_policy=qualification.probe.metadata.oracle.PREDECLARED_POLICY,additional_FP64_KV_groups=[3],
        all_output_and_gradient_blocks_exact=True,original_group0_FP64_passed=True,additional_group3_FP64_passed=True,full_zero_incoming_passed=True,
        peak_GPU_reserved_bytes=10*2**30,peak_host_RSS_bytes=6*2**30,capture_manifest=capture,
        original_initial_adapter_sha256='initial',incoming_nonzero_elements=1,actual_strides={n:m['stride'] for n,m in capture['tensors'].items()},
        checks=checks,arms={name:dict(closed=True,query_step=256,token_packets=blocks) for name in ('single_token_frame','single_token_zero')},FP64_checks=fp64)
    return report,plan


def test_actual_model_metrics_cannot_hide_outliers_relaxed_limits_or_missing_words():
    report,plan=report_and_plan();assert qualification.stage(report,plan)['actual_model_selected_FP64_metrics']==8
    for kind in ('outlier','L2','missing_actual','zero','packet'):
        bad=deepcopy(report);metric=bad['FP64_checks']['3']['metrics']['actual_model_gK']
        if kind=='outlier':metric['significant_outlier_count']=1
        if kind=='L2':metric['relative_L2']=.021
        if kind=='missing_actual':del bad['FP64_checks']['0']['metrics']['actual_model_Y']
        if kind=='zero':bad['checks'][-1]['comparison']='native_reference'
        if kind=='packet':bad['checks'].pop()
        with pytest.raises(AssertionError):qualification.stage(bad,plan)


def controller_plan():return dict(worker_seconds=520,source_sha256={},devices=[2,5],stage_plans=[dict(path='gpu2.plan'),dict(path='gpu5.plan')])


def test_controller_stops_after_first_failed_card_and_preserves_failure(monkeypatch,tmp_path):
    monkeypatch.setattr(qualification,'validate_plan',lambda plan:plan)
    alarms=[];calls=[];monkeypatch.setattr(qualification.signal,'alarm',alarms.append)
    def run(command,timeout):calls.append((command,timeout));return SimpleNamespace(returncode=9)
    monkeypatch.setattr(qualification.subprocess,'run',run)
    output=tmp_path/'failed'
    with pytest.raises(AssertionError,match='later card not started'):qualification.controller(controller_plan(),output)
    report=qualification.read(output/'result.json')
    assert len(calls)==1 and calls[0][1]==255 and alarms==[520,0]
    assert not report['complete'] and not report['passed'] and report['stages'][0]['exit_code']==9


def test_controller_joins_both_successful_children_and_keeps_zero_updates(monkeypatch,tmp_path):
    monkeypatch.setattr(qualification,'validate_plan',lambda plan:plan)
    monkeypatch.setattr(qualification.signal,'alarm',lambda seconds:None);calls=[]
    def run(command,timeout):
        output=Path(command[-1]);output.mkdir();(output/'result.json').write_text(json.dumps(dict(passed=True)))
        calls.append((output.name,timeout));return SimpleNamespace(returncode=0)
    monkeypatch.setattr(qualification.subprocess,'run',run)
    output=tmp_path/'success';qualification.controller(controller_plan(),output)
    report=qualification.read(output/'result.json')
    assert calls==[('gpu2',255),('gpu5',255)] and report['complete'] and report['passed'] and report['updates']==0
    assert not report['MFU_qualified'] and not report['training_quality_qualified']


def test_original_240_second_12_GiB_child_bounds_survive_controller_admission(tmp_path):
    probe=qualification.probe;source=probe.metadata.producer.__file__;references=[]
    for card in (2,5):
        child=dict(mode='operation_only',updates=0,layer=47,physical_gpu=card,worker_seconds=240,GPU_cap_bytes=12*2**30,
            host_cap_bytes=12*2**30,original_FP64_policy=deepcopy(probe.metadata.oracle.PREDECLARED_POLICY),
            additional_FP64_KV_groups=[3],zero_incoming=True,source_sha256={},capture_source=dict(path=source,sha256=qualification.sha(source)))
        path=tmp_path/f'gpu{card}.json';path.write_text(json.dumps(child));references.append(dict(path=str(path),sha256=qualification.sha(path)))
    plan=dict(worker_seconds=520,devices=[2,5],host_bound_GiB=12,stage_plans=references,updates=0,source_sha256={})
    assert qualification.validate_plan(plan) is plan
    with pytest.raises(AssertionError):qualification.validate_plan({**plan,'worker_seconds':521})
