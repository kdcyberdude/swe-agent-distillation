from concurrent.futures import ThreadPoolExecutor
import json

import pytest

import inference_adk_31b_cast_decode_profile as candidate


def test_capture_is_armed_before_any_candidate_payload_and_stopped_once(tmp_path):
    (tmp_path/'cuda_trace').mkdir();mode=tmp_path/'request_pipeline_mode.json';calls=[]
    def post(port,route,payload=None):calls.append((route,payload));return payload
    capture=candidate.CapturePost(post,tmp_path)
    mode.write_text(json.dumps(dict(phase='serial_before')));capture(0,'v1/completions',{'control':True})
    mode.write_text(json.dumps(dict(phase='isolated6')))
    with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(lambda i:capture(0,'v1/completions',{'index':i}),range(6)))
    mode.write_text(json.dumps(dict(phase='serial_after')))
    for i in range(6):capture(0,'v1/completions',{'control':i})
    routes=[r for r,_ in calls];assert routes[1]=='start_profile' and routes[8]=='stop_profile'
    assert routes.count('start_profile')==routes.count('stop_profile')==1
    assert sorted(p['index'] for r,p in calls if p and 'index' in p)==list(range(6))
    control=json.loads((tmp_path/'cuda_trace/control.json').read_text())
    assert control['profiler']==candidate.PROFILER and len(control['events'])==2


@pytest.mark.parametrize('failure',[False,True])
def test_native_screen_post_binding_restored_on_every_exit(tmp_path,monkeypatch,failure):
    original=candidate.base.post
    def screen(*a,**kw):
        assert isinstance(candidate.base.post,candidate.CapturePost)
        if failure:raise ValueError('frozen gate')
        candidate.base.post.started=candidate.base.post.stopped=True
        return dict(scope='natural',frozen_natural_history_screen_passed=True)
    monkeypatch.setattr(candidate,'NATIVE_SCREEN',screen);monkeypatch.setattr(candidate,'wait_for_exports',lambda _:dict(kernel_events=1))
    if failure:
        with pytest.raises(ValueError,match='frozen gate'):candidate.screen([],{},tmp_path,None,clock=None,spec={})
    else:
        result=candidate.screen([],{},tmp_path,None,clock=None,spec={})
        assert result['profiled_timing_is_diagnostic'] and result['frozen_natural_history_screen_passed']
    assert candidate.base.post is original


@pytest.mark.parametrize('failure',[False,True])
def test_private_controller_bindings_restored_on_every_exit(tmp_path,monkeypatch,failure):
    proof=tmp_path/'proof.json';proof.write_text(json.dumps(dict(independent_frozen_natural_history_evidence_passed=True)))
    nsys=tmp_path/'nsys';(nsys/'bin').mkdir(parents=True);(nsys/'bin/nsys').write_bytes(b'CPU fixture')
    original=candidate.base.configure,candidate.base.screen
    def run(*a):
        assert candidate.base.configure is candidate.configure and candidate.base.screen is candidate.screen
        if failure:raise ValueError('startup')
        return 'bounded'
    monkeypatch.setattr(candidate.base,'run',run)
    spec=dict(natural_response_evidence=str(proof),natural_response_evidence_sha256=candidate.sha(proof),
        nsys_root=str(nsys),nsys_launcher_sha256=candidate.sha(nsys/'bin/nsys'))
    if failure:
        with pytest.raises(ValueError,match='startup'):candidate.run(None,spec)
    else:assert candidate.run(None,spec)=='bounded'
    assert (candidate.base.configure,candidate.base.screen)==original
