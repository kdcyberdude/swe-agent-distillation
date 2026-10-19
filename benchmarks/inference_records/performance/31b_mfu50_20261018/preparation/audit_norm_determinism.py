"""Audit closed numerical-screen records without changing their prospective gate."""
import ast
import itertools
import json
from pathlib import Path
import runpy

from prepare_partition import ROOT,HERE,sha,save


def kernel_policies(cache):
    records=[]
    for path in sorted(cache.rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node,ast.Call):continue
            for keyword in node.keywords:
                if keyword.arg!='inductor_meta' or not isinstance(keyword.value,ast.Dict):continue
                fields={ast.literal_eval(k):v for k,v in zip(keyword.value.keys,keyword.value.values,strict=True)}
                if 'deterministic' not in fields:continue
                records.append(dict(source=str(path),sha256=sha(path),deterministic=ast.literal_eval(fields['deterministic']),batch_invariant=ast.literal_eval(fields['batch_invariant'])))
    return records


def audit():
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    expected=set(itertools.product((256,512,5376),('retained_proxy','stress'),(False,True),(1,512,2048)))
    reports={};outputs={}
    for name,gpu in (('sm120',5),('sm89',2)):
        job=ROOT/('benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-norm-determinism-'+name+'-20261018-v1')
        receipt=json.loads((job/'receipt.json').read_text());launch=json.loads((job/'launch.json').read_text());manifest=json.loads((job/'job.json').read_text())
        assert receipt['exit_code']==0 and not receipt['timed_out'] and receipt['gpus']==launch['gpus']==[gpu]
        assert launch['source_sha256']==manifest['source_sha256']
        for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
        path=HERE/('norm_determinism_'+name+'_spec_v1.json');assert sha(path)==manifest['source_sha256'][str(path)]
        spec=json.loads(path.read_text());work=Path(spec['work']);completion=json.loads((job/'worker/completion.json').read_text());modes={};outputs[name]={}
        assert completion['completed'] and completion['numerical_screen_passed'] and not completion['model_quality_qualified'] and not completion['sustained_50pct_qualified']
        for mode in ('native0','native1','stable0','stable1'):
            result=json.loads((work/mode/'results/result.json').read_text());cases=[json.loads(line) for line in (work/mode/'results/cases.jsonl').read_text().splitlines()]
            assert result==completion['workers'][mode] and cases==result['cases']
            stable=mode.startswith('stable');assert result['compiler_flags']==dict(deterministic=False,batch_invariant=stable)
            kernels=kernel_policies(work/mode/'inductor');assert len(kernels)==result['generated_kernels']
            assert all(r['deterministic']==stable and r['batch_invariant']==stable for r in kernels)
            assert result['GPU_UUID']==spec['gpu_uuid']==launch['uuids'][0] and result['mode']==mode
            assert result['completed'] and result['generated_kernels']>0 and result['max_reserved_GiB']<=6
            keyed={(r['width'],r['fixture'],r['weighted'],r['batch']):r for r in cases}
            assert len(cases)==len(keyed)==36 and set(keyed)==expected
            for key,row in keyed.items():
                assert row['passed'] and row['finite'] and row['interval_violations']==0 and row['fixed_geometry_repeat_exact']
                assert row['elements']==row['width']*row['batch'] and 0<=row['unambiguous_interval_elements']<=row['elements']
                assert row['warm_stream_ms_per_call']>0 and row['RMS_FP64_error']<=row['max_absolute_FP64_error']
                scalar=row['independent_scalar_checks'];assert [v['column'] for v in scalar]==[0,1,row['width']-1]
                assert all(0<=v['absolute_error']<=v['bound'] for v in scalar)
                matches=row['first_row_sha256']==keyed[(*key[:3],1)]['first_row_sha256']
                assert row['first_row_matches_M1']==matches
                if stable:assert matches
            outputs[name][mode]=keyed
            modes[mode]=dict(cases=36,generated_kernels=result['generated_kernels'],generated_kernel_policies=kernels,final_compiler_flags=result['compiler_flags'],max_reserved_GiB=result['max_reserved_GiB'],wall_seconds=result['wall_seconds'],all_first_rows_batch_invariant=all(r['first_row_matches_M1'] for r in cases))
        pairs={policy:all(outputs[name][policy+'0'][key]['output_sha256']==outputs[name][policy+'1'][key]['output_sha256'] for key in expected) for policy in ('native','stable')}
        assert pairs==completion['cold_process_output_identity'] and pairs['stable']
        changed=[dict(width=k[0],fixture=k[1],weighted=k[2],batch=k[3]) for k in sorted(expected) if outputs[name]['native0'][k]['output_sha256']!=outputs[name]['stable0'][k]['output_sha256']]
        destination=HERE.parent/('norm_determinism_'+name+'_v1');retain(job,destination/'queue')
        for mode in modes:retain(work/mode/'results',destination/mode)
        save(destination/'runtime_spec.json',spec)
        reports[name]=dict(numerical_screen_passed=True,receipt=receipt,modes=modes,cold_process_output_identity=pairs,default_vs_stable_changed_cases=changed,source_archives_verified=True)
    cross={mode:sum(outputs['sm120'][mode][key]['output_sha256']!=outputs['sm89'][mode][key]['output_sha256'] for key in expected) for mode in ('native0','stable0')}
    result=dict(closed=True,numerical_screen_passed=True,case_executions=288,diagnostics=reports,cross_architecture_changed_case_counts=cross,
        model_quality_qualified=False,sustained_50pct_qualified=False,
        compiler_policy='Dynamo restores the prior global deterministic-algorithms state by calling torch.use_deterministic_algorithms(False), which also resets config.deterministic. config.batch_invariant stays true; the actual native code generator uses deterministic OR batch_invariant. All stable generated kernels carry deterministic=True and batch_invariant=True. The installed CPU reproduction is separate evidence; final standalone config.deterministic is not the effective generated-kernel policy.',
        CPU_policy_restore_sha256=sha(HERE/'policy_restore_installed_CPU_v2.json'),
        limitation='Independent audit validates the complete Cartesian case set, stored numerical/scalar statistics, repeat/batch/cold hashes, generated kernel policies and admitted source archives. Successful tensors are not retained, so it does not independently recompute their FP64 grades. Contiguous derived fixtures do not cover packed QKV fusion/strides or whole-model execution. Both default and stable cold pairs repeat exactly: this screen does not reproduce or establish the cause of the whole-model quality variation.',
        source_sha256={str(Path(__file__).resolve()):sha(Path(__file__).resolve())})
    save(HERE/'norm_determinism_closed_audit_v1.json',result);print(json.dumps(dict(passed=True,case_executions=288,cross_architecture_changed_cases=cross)))


if __name__=='__main__':audit()
