import hashlib
import json
from pathlib import Path
import signal
from types import SimpleNamespace

import pytest
from benchmarks.training_perf import inference_adk_campaign_10m as campaign


def test_ten_minute_admission_preserves_other_contracts(tmp_path,monkeypatch):
    prepared=tmp_path/'prepared';prepared.mkdir()
    source='''import json
from pathlib import Path
IMAGE=None
def normalize(c,prepared):return c
def campaign(selected,c,directory,worker):return dict(measured_minutes=c['minutes'])
def run(c,prepared,selected):
    directory=prepared/'run';directory.mkdir();c['serving_image_id']='sha256:test'
    result=campaign(selected['selected'],c,directory,None)
    (directory/'summary.json').write_text(json.dumps(result))
'''
    config=dict(minutes=10,max_tool_calls=200,max_turns=800,competition_settings=False,
        agent_profile='mini-swe',context_length=32768,compaction_tokens=24576)
    for name,value in [('benchmark.py',source),('run-config.json',json.dumps(config)),('selected-tasks.json',json.dumps(dict(selected=[])))]:
        (prepared/name).write_text(value)
    image=tmp_path/'image.json';image.write_text(json.dumps(dict(completed=True,image_id='sha256:test')))
    hardware=tmp_path/'hardware.json';hardware.write_text(json.dumps(dict(metric_access_passed=True)))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    spec=dict(prepared=str(prepared),prepared_sources_sha256={p.name:sha(p) for p in prepared.iterdir()},
        image_prepare_completion=str(image),image_prepare_completion_sha256=sha(image),
        hardware_probe_completion=str(hardware),hardware_probe_completion_sha256=sha(hardware),
        image='fixture',image_id='sha256:test',overrides={})
    source=tmp_path/'spec.json';source.write_text(json.dumps(spec))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES',','.join(campaign.UUIDS))
    monkeypatch.setattr(campaign.subprocess,'check_output',lambda *a,**kw:'sha256:test\n')
    monkeypatch.setattr(campaign,'observe_campaign',lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker))
    prior=signal.getsignal(signal.SIGTERM)
    try:
        args=SimpleNamespace(spec=source,output=tmp_path/'accepted');campaign.run(args,spec)
        assert json.loads((args.output/'completion.json').read_text())['completed']
        for index,change in enumerate([dict(minutes=20),dict(max_tool_calls=199),dict(max_turns=799),dict(compaction_tokens=24575)]):
            rejected=spec|dict(overrides=change)
            with pytest.raises(ValueError,match='requested10minute'):
                campaign.run(SimpleNamespace(spec=source,output=tmp_path/f'rejected{index}'),rejected)
    finally:signal.signal(signal.SIGTERM,prior)


def test_ten_minute_collectors_have_bounded_lifetimes(tmp_path,monkeypatch):
    from benchmarks.training_perf import inference_adk_metrics_10m as metrics
    commands=[]
    class Process:
        def poll(self):return None
        def send_signal(self,*a):pass
        def wait(self,**kw):return 0
    def launch(command,**kwargs):
        commands.append(command)
        for name in metrics.GROUPS:(tmp_path/f'{name}.ready.json').write_text('{}')
        return Process()
    monkeypatch.setattr(metrics.subprocess,'Popen',launch)
    collector=metrics.HardwareCollectors(tmp_path);collector.start();collector.close()
    assert len(commands)==2
    assert all('--duration=660' in c and c[-2:]==['/usr/bin/sleep','660'] for c in commands)
