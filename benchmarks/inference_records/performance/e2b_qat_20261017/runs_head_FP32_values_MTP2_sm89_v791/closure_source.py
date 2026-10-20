"""Retain both terminal paired witnesses and freshly check their original gates."""
import json
from pathlib import Path
import resource
import runpy
import sys
from uuid import UUID

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[4]
BASE = HERE.parent
PREP = HERE/'head_FP32_native_MTP2_v791'
QUEUE = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_flops import coefficients
from inference_adk_qat_mtp_compatibility import validate_runtime
from inference_adk_qat_prefill_model_witness import CASES
from inference_adk_qat_spec_witness import reconcile
from gpu_queue import UUIDS

helper = runpy.run_path(str(HERE/'close_mtp4_positions_v280.py'))
read,sha,copy = (helper[name] for name in ('read','sha','copy'))


def retain(arch):
    manifest,spec = read(PREP/f'{arch}_job.json'),read(PREP/f'{arch}_spec.json')
    job = QUEUE/manifest['label']
    receipt,launch = read(job/'receipt.json'),read(job/'launch.json')
    assert manifest['source_sha256']==launch['source_sha256']
    record = BASE/f'runs_head_FP32_values_MTP2_{arch}_v791'
    record.mkdir(exist_ok=True)
    for name in ('job.json','launch.json','receipt.json','log.txt'):
        copy(job/name,record/name)
    for directory,name in ((job/'sources','source_snapshots'),(job/'worker','worker')):
        for path in directory.rglob('*'):
            if path.is_file():
                copy(path,record/name/path.relative_to(directory))
    for path,digest in manifest['source_sha256'].items():
        assert sha(job/'sources'/digest)==digest and sha(Path(path))==digest
    for path,digest in spec['source_sha256'].items():
        assert sha(Path(path))==digest
    output = Path(spec['work'])/'results'
    raw,all_outputs = [],[]
    for path in output.rglob('*'):
        if not path.is_file():
            continue
        if path.is_relative_to(output/'step_work'):
            raw.append(dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path),retained_on_artifact_disk=True))
        target = record/'outputs'/path.relative_to(output)
        target.parent.mkdir(parents=True,exist_ok=True)
        stored = []
        with path.open('rb') as stream:
            while chunk := stream.read(64*2**20):
                part = target if path.stat().st_size<=64*2**20 else target.with_name(target.name+f'.part{len(stored):03d}')
                with part.open('xb') as file:file.write(chunk)
                stored.append(str(part.relative_to(ROOT)))
        import hashlib
        digest = hashlib.sha256()
        for name in stored:
            with (ROOT/name).open('rb') as file:
                while chunk := file.read(2**20):digest.update(chunk)
        assert digest.hexdigest()==sha(path)
        all_outputs.append(dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path),stored_paths=stored))
    for path in Path(spec['capture']).iterdir():
        assert path.is_file() and not path.is_symlink()
        copy(path,record/'input'/path.name)
    with (record/'complete_model_outputs_v793.json').open('x') as file:
        json.dump(all_outputs,file,indent=2);file.write('\n')
    result,decode_error = None,None
    if (output/'results.json').exists():
        try:
            result = read(output/'results.json')
        except json.JSONDecodeError as error:
            decode_error = str(error)
    copy(Path(__file__),record/'closure_source.py')
    return dict(architecture=arch,manifest=manifest,spec=spec,receipt=receipt,
        record=record,result=result,result_decode_error=decode_error,raw_ledgers=raw)


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    # Preserve both attempts before a consistency failure could interrupt auditing.
    retained = [retain(arch) for arch in ('sm120','sm89')]
    reports = []
    for saved in retained:
        arch,result,receipt = saved['architecture'],saved['result'],saved['receipt']
        accounting,comparison = None,None
        if result is not None:
            assert result['GPU_UUID']==UUIDS[saved['spec']['gpu']]
            assert result['native_runner']=='V2' and result['async_scheduling']
            assert result['head_dtype_override']=={'head_dtype':'float32','text_config':{'head_dtype':'float32'}}
            assert result['head_operation_git_commit']=='e2344645c6cd333a5bce086295576b57b99469d7'
            assert not result['full_quality_qualified']
            assert result['draft_tokens']==2 and result['enforce_eager'] and result['max_num_seqs']==12
            assert result['helper_sha256']=='d52256e352eea28fdb64e2f2ddef3e52f88fb7858a6e4c576c97d612803d7e17'
            phases = result['phases']
            assert [p['name'] for p in phases]==['native','M32']
            for phase,enabled in zip(phases,(False,True),strict=True):
                validate_runtime(phase['runtime'],draft_tokens=2)
                head = phase['head_route']
                assert head['passed'] and not head['observer_active'] and head['native_target_calls']>0
                assert head['target_head_dtype']=='torch.float32' and head['draft_head_dtype']=='torch.bfloat16'
                assert head['target_dtype']==head['target_head_weight_dtype']=='torch.bfloat16'
                assert head['target_only_dictionary_override']=={'head_dtype':'float32','text_config':{'head_dtype':'float32'}}
                assert head['target_and_draft_weight_storage_pointers_unchanged']
                expected_head_sha = read(Path(saved['spec']['capture'])/'head_operation_admission.json')['head_weight_sha256']
                assert expected_head_sha=='63c0d4c1f23b3d16d4bea008d1737660c5c5dca63fc0db335f8126f9085aff70'
                assert head['weight_state']['head_weight_sha256']==head['weight_state']['embedding_weight_sha256']==expected_head_sha
                assert head['target_head_aliases_embedding']==head['weight_state']['same_storage_pointer']
                assert type(head['target_head_aliases_embedding']) is bool
                assert not head['arithmetic_replaced']
                frame = head['first_native_target_call']
                assert frame['hidden_dtype']==frame['weight_dtype']=='torch.bfloat16'
                assert frame['output_dtype']=='torch.float32' and frame['finite']
                assert frame['input_shape'][0]==frame['output_shape'][0]>0
                assert frame['input_shape'][1]==1536 and frame['output_shape'][1]==262144
                policy = phase['policy']
                assert phase['enabled']==enabled and policy['installed'] and policy['enabled']==enabled
                assert policy['helper_sha256']==result['helper_sha256']
                assert UUID(policy['actual_UUID'].removeprefix('GPU-'))==UUID(result['GPU_UUID'].removeprefix('GPU-'))
                assert policy['capability']==({'sm120':[12,0],'sm89':[8,9]}[arch])
                assert policy['selected_calls']>0 if enabled else policy['selected_calls']==0
                assert len(phase['responses'])==5 and phase['responses'][0]['cached_tokens']==0
                assert phase['responses'][-1]['cached_tokens']>0
                for row,case in zip(phase['responses'],CASES,strict=True):
                    assert (row['case'],row['cap'],row['temperature'],row['top_p'])==case
                    assert row['seed']==42 and row['generated_tokens']==len(row['output_token_ids'])
                    assert 0<row['generated_tokens']<=row['cap']
                    assert all(type(token) is int and token>=0 for token in row['output_token_ids'])
            fields = ('case','cap','temperature','top_p','seed','prompt_tokens','output_token_ids','generated_tokens','finish_reason')
            cases = []
            for native,candidate in zip(phases[0]['responses'],phases[1]['responses'],strict=True):
                equal = {key:native[key]==candidate[key] for key in fields}
                cases.append(dict(case=native['case'],equal=equal,passed=all(equal.values()),
                    cached_tokens_equal=native['cached_tokens']==candidate['cached_tokens']))
            comparison = dict(passed=all(r['passed'] for r in cases),cases=cases)
            assert comparison==result['comparison'] and result['passed']==comparison['passed']
            assert result['responses']==phases[0]['responses']+phases[1]['responses']
            assert len(saved['raw_ledgers'])==1
            assert saved['raw_ledgers'][0]['sha256']==result['retained_ledger']['raw_sha256']
            active = Path(saved['spec']['work'])/'results/active_step_work'
            paths = list(active.glob('*.jsonl'))
            assert len(paths)==1 and sha(paths[0])==result['retained_ledger']['active_sha256']
            with paths[0].open() as stream:
                header = json.loads(next(stream))
            source = ROOT/'benchmarks/training_perf'
            assert header['speculation']=='mtp2' and header['async_scheduling']
            for field,name in (('source_sha256','inference_adk_qat_mtp_scheduler.py'),
                    ('committed_position_source_sha256','inference_adk_qat_spec_scheduler.py'),
                    ('storage_source_sha256','inference_adk_qat_mmap_scheduler.py')):
                assert header[field]==sha(source/name)
            config = Path(saved['spec']['model'])/'config.json'
            assert sha(config)==header['checkpoint_config_sha256']==result['config_sha256']
            accounting = reconcile(active,result['responses'],coefficients(read(config)))
            assert accounting==result['reconciliation'] and accounting['completed_requests']==10
        passed = bool(receipt['exit_code']==0 and not receipt['timed_out'] and result
            and result['passed'] and accounting and comparison['passed'])
        report = dict(architecture=arch,joint_MTP2_M32_witness_passed=passed,
            original_receipt=receipt,source_pins_verified=len(saved['manifest']['source_sha256']),
            closure_source_sha256=sha(Path(__file__)),
            raw_ledgers=saved['raw_ledgers'],result_decode_error=saved['result_decode_error'],
            fresh_comparison=comparison,fresh_reconciliation=accounting,
            task_accuracy_qualified=False,useful_MFU_qualified=False,
            scope='Native target-only FP32-head route and actual BF16operand/FP32output scope are freshly verified perphase. '
                'All model/input/ledger bytes use at-most64MiB byte-reconstructed files. '
                'Both terminal outcomes and all queue/source/worker/active/response bytes retained. Fresh emitted-ID/stop comparison, actual native MTP2/M32 source/runtime/policy guards and independent10-response target accounting. Cache-hit identity is descriptive. No graph/DP6, fixed-work timing, task accuracy, ADK performance or sustained MFU qualification.')
        with (saved['record']/'closed_audit_v791.json').open('x') as stream:
            stream.write(json.dumps(report,indent=2)+'\n')
        reports.append(report)
    combined = dict(joint_MTP2_M32_witness_passed=all(r['joint_MTP2_M32_witness_passed'] for r in reports),
        per_architecture=reports,task_accuracy_qualified=False,serving_trial_admitted=False)
    with (PREP/'closed_audit_v791.json').open('x') as stream:
        stream.write(json.dumps(combined,indent=2)+'\n')
    print(json.dumps(dict(joint_MTP2_M32_witness_passed=combined['joint_MTP2_M32_witness_passed'],
        serving_trial_admitted=False)))
