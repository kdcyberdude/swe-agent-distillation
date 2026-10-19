import ast
import builtins
from copy import deepcopy
import hashlib
import json

import pytest
import torch

from benchmarks.training_perf import large_sft_mixed_six_document_probe as m


def test_bootstrap_changes_only_selected_layers_and_combined_memory_accounting():
    source=m.source()
    for before,after,count in reversed(m.BOOTSTRAP_SEAMS):
        assert source.count(after)==count;source=source.replace(after,before,count)
    assert source==m.parent.source() and m.INDICES==(4,5,6)
    assert 'assert len(selected)==10' in m.source() and 'max_memory_reserved()+external_KV<=cap' in m.source()


def test_actual_dispatch_keeps_checkpoint_verifier_native_norms_and_weight_binding(monkeypatch,tmp_path):
    from benchmarks.training_perf import large_sft_token_pipeline_diagnostics as diagnostics
    canonical=m.parent.parent.parent.canonical;calls=[]
    monkeypatch.setattr(m,'validate_plan',lambda plan:plan)
    monkeypatch.setattr(diagnostics,'verify_checkpoint',lambda identity:calls.append('checkpoint'))
    def helper(scope):
        assert scope['norms'] is canonical.pipeline.parent.local.norms
        assert scope['weights'] is canonical.pipeline.parent.local.weights
        assert scope['_memory'] is m.mixed.memory
        calls.append((scope['plan'],scope['output']))
    monkeypatch.setattr(m._stage,'two_documents',helper)
    def compile_probe(source,filename,mode):
        assert source==m.source() and mode=='exec'
        call=next(node for node in ast.walk(ast.parse(source)) if isinstance(node,ast.Call)
            and isinstance(node.func,ast.Name) and node.func.id=='_two_documents')
        return builtins.compile('def run(plan,output):\n assert callable(_verify_checkpoint_scalars)\n '+ast.get_source_segment(source,call)+'\n',filename,mode)
    monkeypatch.setattr(canonical.canonical,'probe_compile',compile_probe)
    path=canonical.canonical.parent.base.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    plan=dict(checkpoint_identity=dict(path=str(path)));m.run(plan,tmp_path)
    assert calls==['checkpoint',(plan,tmp_path)]


def test_first_packet_difference_and_metadata_are_retained(tmp_path):
    from safetensors import safe_open
    report=dict(checks=[]);published=[]
    actual=torch.tensor([1,2,3],dtype=torch.bfloat16);expected=actual.clone()
    m.check(torch,actual,expected,tmp_path,report,lambda:published.append(True),phase='forward',start=0)
    assert report['checks']==[dict(phase='forward',start=0,all_bytes=True,finite=True)]
    actual[1]=4
    with pytest.raises(AssertionError):m.check(torch,actual,expected,tmp_path,report,lambda:published.append(True),phase='backward',start=1024)
    saved=report['first_divergence'];assert saved['sha256']==hashlib.sha256((tmp_path/'first_difference.safetensors').read_bytes()).hexdigest()
    with safe_open(saved['path'],framework='pt') as reader:
        assert torch.equal(reader.get_tensor('actual'),actual) and torch.equal(reader.get_tensor('expected'),expected)
    assert len(published)==2 and saved['phase']=='backward' and saved['start']==1024


def test_plan_requires_six_rank_memory_admission_and_exact_retained_case(tmp_path):
    def reference(name,value):
        path=tmp_path/name;path.write_text(json.dumps(value))
        return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    proof=reference('memory.json',dict(admitted=True,all_six_ranks_384_prefixes_exact=True))
    row=dict(physical_gpu=2,page_mapping={str(doc):list(range(16)) for doc in range(6)},operation_sequence=[],
        peak_live_KV_pages=16,peak_live_host_blocks=40,max_document_contexts=3)
    planning=reference('plan.json',dict(records=[{},dict(repetition=1,variant='last_stage_natural_cap',stages=[row])]))
    case=dict(page_mapping=[list(range(16)) for _ in range(6)],sequence=[],physical_bundles=16,host_slots=40,contexts=3)
    plan=dict(physical_gpu=2,mixed_six_document=True,six_document_KV_admission=proof,six_document_planning=planning,mixed_case=case,
        retained_document2_inputs=reference('represented.json',{}),expected_document1_sha256='0'*64,updates=0,
        selected_layer_indices=[4,5,6],operation_GPU_MLP=[6],
        reused_native_control_result=reference('controls.json',dict(physical_gpu=2,native_references=[dict(finite=True)]*6)))
    assert m.validate_plan(plan) is plan
    changed=deepcopy(plan);changed['mixed_case']['host_slots']=41
    with pytest.raises(AssertionError):m.validate_plan(changed)
    changed=deepcopy(plan);changed['six_document_KV_admission']=reference('failed.json',dict(admitted=False,all_six_ranks_384_prefixes_exact=True))
    with pytest.raises(AssertionError):m.validate_plan(changed)


def control_fixture(tmp_path):
    from safetensors.torch import save_file
    def ref(path):return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    roots=[torch.zeros((1,3,4),dtype=torch.bfloat16) for _ in range(6)];parameter=torch.zeros(2,dtype=torch.bfloat16)
    previous=dict(physical_gpu=2,selected_layers=[4,5,6],GPU_MLP=[6],LoRA_B_operation_override=.001,factory='factory',
        inputs=dict(sha256='input'),checkpoint_layer_scalars=dict(sha256='scales'),
        document_inputs=[dict(document=doc,sha256=str(doc)) for doc in range(6)],native_references=[])
    for doc in range(6):
        path=tmp_path/f'reference{doc}.safetensors'
        save_file(dict(output=roots[doc],input_gradient=roots[doc]+1,gradient_weight=parameter+doc),str(path))
        previous['native_references'].append(dict(document=doc,finite=True,**ref(path)))
    path=tmp_path/'result.json';path.write_text(json.dumps(previous))
    plan=dict(physical_gpu=2,reused_native_control_result=ref(path));current=deepcopy(previous)
    return plan,current,roots,[('weight',parameter)]


def test_completed_native_controls_are_reused_with_exact_inputs_parameters_and_file_hashes(tmp_path):
    plan,current,roots,selected=control_fixture(tmp_path)
    values=m.load_native_references(torch,plan,current,roots,selected)
    assert len(values)==6 and torch.equal(values[5]['gradient_weight'],torch.full((2,),5,dtype=torch.bfloat16))
    assert current['native_controls_reused_from']==plan['reused_native_control_result']
    with open(current['native_references'][0]['path'],'ab') as output:output.write(b'changed')
    with pytest.raises(AssertionError):m.load_native_references(torch,plan,current,roots,selected)


def test_reference_reuse_rejects_changed_represented_inputs_or_initial_adapter_package(tmp_path):
    plan,current,roots,selected=control_fixture(tmp_path)
    original=deepcopy(current);current['inputs']['sha256']='different'
    with pytest.raises(AssertionError):m.load_native_references(torch,plan,current,roots,selected)
    current=deepcopy(original);current['document_inputs'][3]['sha256']='different'
    with pytest.raises(AssertionError):m.load_native_references(torch,plan,current,roots,selected)
