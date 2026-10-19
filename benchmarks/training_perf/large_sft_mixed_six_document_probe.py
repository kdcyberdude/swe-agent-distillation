"""Mixed local4/global5/local6 rolling proof on all six represented documents.

Retained independent full single-product controls, original checkpoint scalars,
BF16 per-document LoRA sums, local rings, lossless layer6 MLP cache and fixed
global aliases. Embedding-row proxy inputs do not qualify full-model training.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_shared_global_stage_probe as parent
    from . import large_sft_shared_mixed_stage as mixed
    from . import large_sft_six_document_states as contexts
    from . import large_sft_six_document_KV_probe as memory_probe
except ImportError:
    import large_sft_shared_global_stage_probe as parent
    import large_sft_shared_mixed_stage as mixed
    import large_sft_six_document_states as contexts
    import large_sft_six_document_KV_probe as memory_probe

sha=mixed.memory.alias.base.sha
INDICES=(4,5,6)
BOOTSTRAP_SEAMS=[
    ('selected=[(name,p) for name,p in policy.text_model.layers[59].named_parameters() if p.requires_grad]',
     "selected=[(f'layer{index}.'+name,p) for index in (4,5,6) for name,p in policy.text_model.layers[index].named_parameters() if p.requires_grad]",1),
    ('assert len(selected)==2','assert len(selected)==10',1),
    ('torch.cuda.set_per_process_memory_fraction(cap/props.total_memory)',
     "external_KV=_memory.slots(plan['mixed_case']['page_mapping'])*8*_memory.PAGE;torch.cuda.set_per_process_memory_fraction((cap-external_KV)/props.total_memory)",1),
    ('peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),allocator_cap_bytes=cap)',
     'peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),allocator_cap_bytes=cap,\n'
     '            peak_Torch_reserved_plus_external_bytes=torch.cuda.max_memory_reserved()+external_KV,external_KV_physical_bytes=external_KV)',1),
    ('assert torch.cuda.max_memory_allocated()<=cap and torch.cuda.max_memory_reserved()<=cap',
     'assert torch.cuda.max_memory_allocated()+external_KV<=cap and torch.cuda.max_memory_reserved()+external_KV<=cap',1),
]


def source():return mixed.local.replace(parent.source(),BOOTSTRAP_SEAMS)


def check(torch,actual,expected,output,report,publish,**metadata):
    bits=torch.equal(actual.view(torch.int16),expected.view(torch.int16))
    finite=bool(torch.isfinite(actual).all())
    report['checks'].append(dict(**metadata,all_bytes=bits,finite=finite))
    if not (bits and finite):
        from safetensors.torch import save_file
        path=output/'first_difference.safetensors'
        save_file(dict(actual=actual.detach().cpu().contiguous(),expected=expected.detach().cpu().contiguous()),str(path))
        report['first_divergence']=dict(**metadata,path=str(path),sha256=sha(path))
    publish();assert bits and finite,'Mixed six-document output/input gradient differs or is nonfinite'


def load_native_references(torch,plan,report,roots,selected):
    from safetensors import safe_open
    reference=plan['reused_native_control_result'];assert sha(reference['path'])==reference['sha256']
    previous=json.loads(Path(reference['path']).read_text())
    assert previous['physical_gpu']==plan['physical_gpu'] and previous['selected_layers']==list(INDICES) and previous['GPU_MLP']==[6]
    assert previous['LoRA_B_operation_override']==report['LoRA_B_operation_override']==.001
    assert previous['factory']==report['factory'] and previous['inputs']['sha256']==report['inputs']['sha256']
    assert previous['checkpoint_layer_scalars']['sha256']==report['checkpoint_layer_scalars']['sha256']
    assert [(row['document'],row['sha256']) for row in previous['document_inputs']]==[(row['document'],row['sha256']) for row in report['document_inputs']]
    assert [row['document'] for row in previous['native_references']]==list(range(6))
    expected_keys={'output','input_gradient',*('gradient_'+name for name,_ in selected)}
    references=[]
    for doc,row in enumerate(previous['native_references']):
        assert row['finite'] and sha(row['path'])==row['sha256']
        with safe_open(row['path'],framework='pt',device='cpu') as reader:
            assert set(reader.keys())==expected_keys
            values={name:reader.get_tensor(name) for name in reader.keys()}
        assert values['output'].shape==values['input_gradient'].shape==roots[doc].shape
        assert all(values['gradient_'+name].shape==parameter.shape for name,parameter in selected)
        references.append(values)
    report['native_references']=previous['native_references'];report['native_controls_reused_from']=reference
    return references


def mixed_documents(scope):
    torch,policy,native,owner,output,report,publish=(scope[key] for key in
        ('torch','policy','native','owner','output','report','publish'))
    parameters,selected=scope['parameters'],scope['selected'];case=scope['plan']['mixed_case']
    from safetensors import safe_open
    from safetensors.torch import save_file
    retained=scope['plan']['retained_document2_inputs']
    assert sha(retained['path'])==retained['sha256']
    with safe_open(retained['path'],framework='pt',device='cpu') as reader:
        for name in ('root','incoming'):
            assert torch.equal(scope[name].detach().cpu().view(torch.int16),reader.get_tensor(name).view(torch.int16)),name
    roots=[];incoming_values=[];positions=[];inputs=[];seeds=(730,732,731,733,734,735)
    with safe_open(str(native.BASE/'model.safetensors'),framework='pt',device='cpu') as reader:
        embedding=reader.get_tensor('model.language_model.embed_tokens.weight')
        for doc,example in enumerate(scope['fixture']['examples']):
            ids=torch.tensor(example['input_ids'],dtype=torch.int64);total=ids.numel()
            assert total==mixed.memory.TOTALS[doc]
            root=scope['root'] if doc==2 else embedding.index_select(0,ids).cuda().unsqueeze(0)*policy.text_model.embed_tokens.embed_scale
            incoming=scope['incoming'] if doc==2 else (torch.randn(root.shape,generator=torch.Generator(device='cpu').manual_seed(seeds[doc]),dtype=torch.bfloat16)*.001).cuda()
            path=output/f'document{doc}_represented_inputs.safetensors'
            save_file(dict(root=root.cpu().contiguous(),incoming=incoming.cpu().contiguous()),str(path))
            if doc==1:assert sha(path)==scope['plan']['expected_document1_sha256']
            inputs.append(dict(document=doc,path=str(path),sha256=sha(path),incoming_CPU_seed=seeds[doc]))
            roots.append(root);incoming_values.append(incoming)
            positions.append({kind:policy.text_model.rotary_emb(root,torch.arange(total,device='cuda')[None,:],
                'full_attention' if kind else 'sliding_attention') for kind in (False,True)})
    del embedding,root,incoming
    assert len(roots)==6 and len(selected)==10
    report.update(schema='large_sft_mixed_six_document_bytes_v1',document_inputs=inputs,document_tokens=list(mixed.memory.TOTALS),
        selected_layers=list(INDICES),GPU_MLP=[6],actual_fullmodel_hidden_inputs=False,native_references=[],attempts=[],
        all_position_tensor_bytes=sum(value.numel()*value.element_size() for row in positions for pair in row.values() for value in pair))
    pools={};KV_pools={}
    stages=[mixed.Stage(torch,policy,INDICES,native,mixed.memory.TOTALS[doc],positions[doc],
        pools=pools,KV_pools=KV_pools,mapping=case['page_mapping'],host_slots=case['host_slots'],document=doc,
        GPU_MLP=(6,),verify_native_base=True) for doc in range(case['contexts'])]
    expected_parameters=tuple(p for rows in stages[0].rows for p in rows)
    assert len(expected_parameters)==len(parameters) and all(p is q for p,q in zip(expected_parameters,parameters))
    references=load_native_references(torch,scope['plan'],report,roots,selected)
    with ExitStack() as bindings:
        bindings.enter_context(scope['norms'].binding(policy,torch,scope['native_norm'],enabled=True))
        bindings.enter_context(scope['weights'].binding(owner,list(INDICES),4*2**30,enabled=True))
        for attempt in range(2):
            if attempt:
                for doc,stage in enumerate(stages):
                    for layer in stage.layers:
                        if layer.index%6!=5:layer.verify_native_base=False
                    stage.recycle(mixed.memory.TOTALS[doc],positions[doc],doc)
            for site in KV_pools.values():site.begin()
            execution=contexts.Documents(stages)
            accumulated=[[torch.zeros_like(p) for p in parameters] for _ in range(6)];closed=[]
            with execution.binding():
                for phase,doc,start,end in memory_probe.operations(case['sequence']):
                    if phase=='forward':
                        if doc not in execution.visits:
                            assert start==0 and execution.finished
                            execution.recycle(min(execution.finished),mixed.memory.TOTALS[doc],positions[doc],doc)
                        with torch.no_grad():actual=execution.call(doc,phase,roots[doc][:,start:end],start)
                        expected=references[doc]['output'][:,start:end].cuda()
                        check(torch,actual,expected,output,report,publish,attempt=attempt,document=doc,phase=phase,start=start,end=end)
                        del actual,expected
                    elif phase=='begin_backward':execution.call(doc,phase)
                    elif phase=='backward':
                        gx,*gp=execution.call(doc,phase,start,incoming_values[doc][:,start:end],parameters)
                        expected=references[doc]['input_gradient'][:,start:end].cuda()
                        check(torch,gx,expected,output,report,publish,attempt=attempt,document=doc,phase=phase,start=start,end=end)
                        for accumulator,gradient,parameter in zip(accumulated[doc],gp,parameters):
                            assert gradient.dtype==torch.bfloat16 and gradient.shape==parameter.shape
                            accumulator.add_(gradient)
                        del gx,gp,expected
                    else:assert phase=='finish';closed.append(dict(document=doc,execution=execution.call(doc,phase)))
            path=output/f'attempt{attempt}_document_LoRA_gradients.safetensors'
            save_file({f'doc{doc}.'+name:value.cpu().contiguous() for doc in range(6)
                for (name,_),value in zip(selected,accumulated[doc])},str(path))
            checks=[]
            for doc in range(6):
                for (name,_),actual in zip(selected,accumulated[doc]):
                    expected=references[doc]['gradient_'+name].cuda()
                    checks.append(dict(document=doc,name=name,all_gradient_bytes=torch.equal(actual.view(torch.int16),expected.view(torch.int16)),finite=bool(torch.isfinite(actual).all())))
            report.setdefault('candidate_LoRA_gradients',[]).append(dict(attempt=attempt,path=str(path),sha256=sha(path)))
            report['LoRA_parameter_checks']=checks;publish()
            assert len(checks)==60 and all(row['all_gradient_bytes'] and row['finite'] for row in checks)
            assert [row['document'] for row in closed]==list(range(6))
            for row in closed:
                execution_report=row['execution'];assert set(execution_report['finished_local_workspaces'])=={'4','6'}
                for info in execution_report['finished_local_workspaces'].values():
                    expected=2*32*2048*256*2+3*32*mixed.memory.TOTALS[row['document']]*4
                    assert info['finished_local_requested_bytes_released']==expected
                    assert info['finished_local_allocated_bytes_released']>=expected and info['finished_local_workspace_is_None']
                for layer in execution_report['layers']:
                    cache=layer['value_cache'];assert cache['closed'] and cache['shared_host_slots'] and cache['physical_host_slots']==case['host_slots']
                    assert cache['puts']==cache['takes']==32 and cache['retained_host_leases']==0
                    assert cache['lossless_GPU_MLP']==(layer['index']==6) and cache['GPU_MLP_encoded_remaining_bytes']==cache['GPU_MLP_encoded_remaining_blocks']==0
                    if layer['index']==5:
                        assert layer['actual_high_only_PDS_backend']=='sft_single_BF16_high_PDS' and layer['finished_FP32_pending_is_None']
                        assert layer['finished_FP32_pending_bytes_released']==mixed.memory.TOTALS[row['document']]*4*512*4*2
                        assert layer['pending_release_uses_requested_bytes'] and layer['finished_FP32_allocated_bytes_released']>=layer['finished_FP32_pending_bytes_released']
                        for state in layer['global_statistics']:assert state['stored']==state['consumed'] and state['remaining_bytes']==state['remaining_entries']==state['warm_duplicates']==0
                    else:assert layer['native_QKV_lookahead']['base_debug_native_checks']==(93 if attempt==0 else 0)
            host={str(index):pool.finish() for index,pool in pools.items()};kv={str(index):site.report() for index,site in KV_pools.items()}
            assert all(row['acquires']==row['retirements']==192*(attempt+1) and row['peak_live_slots']==case['host_slots'] for row in host.values())
            for row in kv.values():
                assert row['acquires']==row['releases']==96*(attempt+1) and row['stream_ordered_reuses']==96*(attempt+1)-case['physical_bundles']
                assert row['peak_live_page_bundles']==case['physical_bundles'] and row['live_page_bundles']==row['rolling_mapping_API_calls']==0
            report['attempts'].append(dict(attempt=attempt,documents=closed,LoRA_parameter_checks=checks,host_ownership=host,KV_ownership=kv));publish()
    assert len(report['checks'])==768 and len(report['attempts'])==2
    for stage in stages:
        for layer in stage.layers:
            if layer.index%6==5:layer.frame.release_alias_views()
    torch.cuda.synchronize()
    for site in KV_pools.values():site.close()
    assert all(site.pages.physical_bytes==0 for site in KV_pools.values())
    report.update(all_external_KV_resources_released=True,all_stage_bindings_restored=True)


two_documents=mixed_documents
_memory=mixed.memory


def probe_run(plan,output):
    namespace={**vars(parent),'_two_documents':two_documents,'_memory':_memory,'__doc__':__doc__}
    exec(compile(source(),__file__+':mixed_six_document_bootstrap','exec'),namespace)
    return namespace['run'](plan,output)


_stage=SimpleNamespace(**{**vars(parent._stage),'source':source,'two_documents':mixed_documents,
    '_memory':_memory,'run':probe_run,'__file__':__file__,'__doc__':__doc__})
_run=FunctionType(parent._run.__code__,{**parent._run.__globals__,'stage':_stage},'run')


def validate_plan(plan):
    assert plan['physical_gpu'] in (2,5) and plan['mixed_six_document'] is True
    assert plan['updates']==0 and plan['selected_layer_indices']==list(INDICES) and plan['operation_GPU_MLP']==[6]
    reference=plan['reused_native_control_result'];assert sha(reference['path'])==reference['sha256']
    controls=json.loads(Path(reference['path']).read_text())
    assert controls['physical_gpu']==plan['physical_gpu'] and len(controls['native_references'])==6 and all(row['finite'] for row in controls['native_references'])
    retained=plan['retained_document2_inputs'];assert sha(retained['path'])==retained['sha256']
    assert len(plan['expected_document1_sha256'])==64
    reference=plan['six_document_KV_admission'];assert sha(reference['path'])==reference['sha256']
    admitted=json.loads(Path(reference['path']).read_text())
    assert admitted['admitted'] and admitted['all_six_ranks_384_prefixes_exact']
    reference=plan['six_document_planning'];assert sha(reference['path'])==reference['sha256']
    planning=json.loads(Path(reference['path']).read_text())['records'][1]
    assert planning['repetition']==1 and planning['variant']=='last_stage_natural_cap'
    source=next(row for row in planning['stages'] if row['physical_gpu']==plan['physical_gpu'])
    case=plan['mixed_case']
    assert case==dict(page_mapping=[source['page_mapping'][str(doc)] for doc in range(6)],sequence=source['operation_sequence'],
        physical_bundles=source['peak_live_KV_pages'],host_slots=source['peak_live_host_blocks'],contexts=source['max_document_contexts'])
    return plan


def run(plan,output):return _run(validate_plan(plan),output,'stage')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.plan.read_text()),args.output)
