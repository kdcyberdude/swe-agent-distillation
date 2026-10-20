def numeric_worker():
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from inference_adk_qat_attention_numeric import reference
    from inference_adk_qat_attention_probe import sha
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_numeric import error_metrics
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    capture,output=Path('/capture'),Path('/results')
    artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in output.iterdir() if p.is_file()}
    manifest=read(capture/'manifest.json')
    assert sha(capture/'projection_inputs.safetensors')==manifest['tensor_file_sha256']
    name,metadata=next((n,m) for n,m in manifest['attention'].items() if m['sliding_window'][0]==-1)
    with safe_open(capture/'projection_inputs.safetensors',framework='pt',device='cpu') as stream:
        q,k,v=[stream.get_tensor(name+'.'+part) for part in ('q','k','v')]
    n=len(k);assert n==31485
    tail=torch.arange(n-64,n)
    fresh=reference(q,k,v,tail,metadata)
    saved_reference=load_file(output/'tail_FP64.safetensors')
    assert torch.equal(saved_reference['rows'],tail)
    assert torch.allclose(saved_reference['FP64'],fresh,rtol=1e-12,atol=1e-12)
    samples=load_file(output/'sampled_outputs.safetensors')
    cases=[json.loads(line) for line in (output/'cases.jsonl').read_text().splitlines()]
    labels=['native_guard_q'+str(c) for c in (1,2,4,5)]
    labels += ['near32k_q3_contexts'+str(c) for c in (64,80,128)]
    labels += ['ragged_causal_boundaries','finite_negative_scores']
    assert [r['label'] for r in cases]==labels[:len(cases)]
    def same(left,right):
        if isinstance(left,dict):
            assert left.keys()==right.keys()
            for key in left:same(left[key],right[key])
        elif isinstance(left,(list,tuple)):
            assert len(left)==len(right)
            for a,b in zip(left,right,strict=True):same(a,b)
        elif type(left) is float:
            assert math.isclose(left,right,rel_tol=1e-10,abs_tol=1e-14)
        else:
            assert left==right
    checked=[]
    for row in cases:
        label=row['label']
        if label.startswith('native_guard_q'):
            count=int(label.removeprefix('native_guard_q'))
            lengths=[n-64+count+i%(65-count) for i in range(8)]
            rows=torch.tensor([r for length in lengths for r in range(length-count,length)])
            expected=fresh[rows-(n-64)]
        elif label.startswith('near32k_q3_contexts'):
            contexts=int(label.removeprefix('near32k_q3_contexts'))
            lengths=[n-61+i%62 for i in range(contexts)]
            rows=torch.tensor([r for length in lengths for r in range(length-3,length)])
            expected=fresh[rows-(n-64)]
        elif label=='ragged_causal_boundaries':
            lengths=[17,18,31,32,33,255,256,257];counts=[1,3,2,1,3,2,1,3]
            rows=torch.tensor([r for length,count in zip(lengths,counts,strict=True) for r in range(length-count,length)])
            expected=reference(q,k,v,rows,metadata)
        else:
            expected=torch.ones((3,4096),dtype=torch.float64)
        errors,identical={},{}
        for mode in ('eager','cuda_graph'):
            values={backend:samples[label+'.'+mode+'.'+backend] for backend in ('native','query3_M32')}
            assert row['all_full_outputs_finite'] and row['own_graph_eager_words_exact']
            assert all(bool(torch.isfinite(value).all()) for value in values.values())
            if mode == 'cuda_graph':
                assert all(torch.equal(value.view(torch.int16),samples[label+'.eager.'+backend].view(torch.int16))
                           for backend,value in values.items())
            assert all(x.dtype==torch.bfloat16 and x.shape==expected.shape for x in values.values())
            errors[mode]={backend:metrics(expected,x) for backend,x in values.items()}
            errors[mode]['candidate_to_native']=error_metrics(values['native'].double(),values['query3_M32'])
            identical[mode]=torch.equal(values['native'],values['query3_M32'])
        same(errors,row['errors']);assert identical==row['native_bit_equality_diagnostic']
        passed=all(errors[mode][backend]['passed'] for mode in errors for backend in ('native','query3_M32'))
        passed &= all(errors[mode]['candidate_to_native']['normalized_RMS_error']<=.015625 for mode in errors)
        assert bool(passed)==row['passed']
        ratios={}
        if row['timings']:
            assert set(row['timings']) == {'eager','cuda_graph'}
            assert all(set(backends) == {'native','query3_M32'} and all(set(states) == {'warm','evicted_256MiB'} for states in backends.values()) for backends in row['timings'].values())
            assert passed and label.startswith('near32k_q3_contexts')
            for mode,backends in row['timings'].items():
                medians={}
                for backend,states in backends.items():
                    medians[backend]={}
                    for state,values in states.items():
                        assert len(values)==10 and all(math.isfinite(x[k]) and x[k]>0 for x in values for k in ('GPU_ms','wall_ms'))
                        medians[backend][state]=statistics.median(x['GPU_ms'] for x in values)
                        assert medians[backend][state]==row['medians'][mode][backend][state]
                ratios[mode]={state:medians['native'][state]/medians['query3_M32'][state] for state in medians['native']}
        checked.append(dict(label=label,passed=bool(passed),errors=errors,bit_equal=identical,native_over_candidate_GPU_ratio=ratios))
    complete=output/'results.json'
    if complete.exists():
        result=read(complete);assert result['cases']==cases
        assert result['sampled_outputs_sha256']==sha(output/'sampled_outputs.safetensors')
        assert result['tail_FP64_sha256']==sha(output/'tail_FP64.safetensors')
        assert result['passed']==(len(cases)==9 and all(r['passed'] for r in checked))
    assert not torch.cuda.is_initialized()
    return dict(raw_artifacts=artifacts,numerical_samples_rederived=True,fresh_FP64_tail_agrees=True,cases=checked,
        complete_numerical_gate_passed=len(cases)==9 and all(r['passed'] for r in checked),
        torch_version=torch.__version__,CUDA_initialized=False,
        scope='Fresh pinned-image CPU FP64 from the original represented BF16 Q/K/V, all valid KV, unchanged tolerances. Every saved output metric, bit diagnostic and available10-sample timing median rederived. No GPU kernels, model, serving or task accuracy qualification.')
