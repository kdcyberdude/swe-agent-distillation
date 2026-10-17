import copy
import json
from types import SimpleNamespace

import pytest

import inference_adk_31b_qualified_native_10m as controller


def fixture(tmp_path):
    baseline=dict(overrides=dict(port=1,minutes=10,context_length=32768,pipeline_parallel=6,
                  vllm_extra_args=['--seed','42']),image_id='CPU_fixture_only',
                  prepared_sources_sha256=dict(runtime='unchanged'),serving_gpu_uuids=['GPU-'+str(i) for i in range(6)])
    path=tmp_path/'native_CPU_fixture_only.json';path.write_text(json.dumps(baseline))
    audit=dict(completed=True,full_corpus_complete=True,full_quality_qualified=True,unique_full_examples=1501,
               zero_preemptions=True,one_global_inflight_request_verified=True,actual_canonical_six_UUID_mapping_verified=True,
               source_sha256={str(path):controller.sha(path)})
    proof=tmp_path/'audit_CPU_fixture_only.json';proof.write_text(json.dumps(audit));spec=copy.deepcopy(baseline)
    spec.update(native_full_quality=str(proof),native_full_quality_sha256=controller.sha(proof),native_full_spec=str(path))
    spec['overrides']['port']=2;return spec,proof


def test_keeps_real_actor_campaign_and_hardware_observer_and_pins_GPU_order(tmp_path,monkeypatch):
    spec,proof=fixture(tmp_path);monkeypatch.setattr(controller.original,'contract',lambda spec:None);seen=[]
    original_observer=controller.native.observe_campaign;campaign=object()
    benchmark=SimpleNamespace(campaign=campaign,docker_command=lambda *a,**k:['docker','-e','CUDA_VISIBLE_DEVICES=0,1,2,3,4,5'])
    def native(args,settings,configure):
        configure(benchmark);assert benchmark.campaign is campaign
        seen.append(benchmark.docker_command(None));assert controller.native.observe_campaign is original_observer
    monkeypatch.setattr(controller.native,'run',native);controller.run(None,spec)
    assert seen==[['docker','-e','CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids'])]]


@pytest.mark.parametrize('fault',['partial','seed','source','agent_source'])
def test_refuses_partial_or_changed_quality_configuration_before_measurement(tmp_path,monkeypatch,fault):
    spec,path=fixture(tmp_path);monkeypatch.setattr(controller.original,'contract',lambda spec:None);started=[]
    if fault=='partial':
        audit=json.loads(path.read_text());audit['full_quality_qualified']=False;audit['unique_full_examples']=1173
        path.write_text(json.dumps(audit));spec['native_full_quality_sha256']=controller.sha(path)
    elif fault=='seed':spec['overrides']['vllm_extra_args'][-1]='0'
    elif fault=='source':
        source=__import__('pathlib').Path(spec['native_full_spec']);source.write_text(source.read_text()+' ')
    else:spec['prepared_sources_sha256']['runtime']='changed'
    monkeypatch.setattr(controller.native,'run',lambda *a,**k:started.append(a))
    with pytest.raises(ValueError):controller.run(None,spec)
    assert not started


def cached_fixture(tmp_path,monkeypatch):
    spec,proof=fixture(tmp_path);monkeypatch.setattr(controller.original,'contract',lambda spec:None)
    seed=tmp_path/'seed';file=seed/'cache/triton/kernel.bin';file.parent.mkdir(parents=True);file.write_bytes(b'abc')
    source=__import__('pathlib').Path(spec['native_full_spec']);manifest=seed/'manifest.json'
    manifest.write_text(json.dumps(dict(image_id=spec['image_id'],native_full_spec_sha256=controller.sha(source),native_full_quality_sha256=spec['native_full_quality_sha256'],
        files=[dict(relative='cache/triton/kernel.bin',bytes=3,sha256=controller.sha(file))])))
    spec['compile_cache']=dict(directory=str(seed),manifest_sha256=controller.sha(manifest));return spec,file,manifest


def test_copies_only_verified_cache_files_to_an_independent_run(tmp_path,monkeypatch):
    spec,file,manifest=cached_fixture(tmp_path,monkeypatch);cache=controller.contract(spec)
    (file.parent/'unlisted.bin').write_bytes(b'ignored');destination=tmp_path/'new-run'
    benchmark=SimpleNamespace(docker_command=lambda *a,**k:['docker','CUDA_VISIBLE_DEVICES=0,1,2,3,4,5'])
    controller.configure(benchmark,spec['serving_gpu_uuids'],cache);benchmark.docker_command(None,None,destination,'CPU_NO_ENGINE')
    copied=destination/'cache/triton/kernel.bin';assert copied.read_bytes()==b'abc'
    assert not (destination/'cache/triton/unlisted.bin').exists()
    copied.write_bytes(b'new');assert file.read_bytes()==b'abc'


@pytest.mark.parametrize('fault',['bytes','image','configuration','quality'])
def test_rejects_changed_or_incompatible_compiler_cache(tmp_path,monkeypatch,fault):
    spec,file,manifest=cached_fixture(tmp_path,monkeypatch)
    if fault=='bytes':file.write_bytes(b'BAD')
    else:
        value=json.loads(manifest.read_text());value[{'image':'image_id','configuration':'native_full_spec_sha256','quality':'native_full_quality_sha256'}[fault]]='changed'
        manifest.write_text(json.dumps(value));spec['compile_cache']['manifest_sha256']=controller.sha(manifest)
    with pytest.raises(ValueError,match='cache'):controller.contract(spec)
