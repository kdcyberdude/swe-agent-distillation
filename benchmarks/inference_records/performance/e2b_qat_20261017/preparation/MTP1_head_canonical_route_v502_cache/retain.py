"""Retain the completed matching MTP1 witness CPU job and verify both model archives."""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def canonical_head():
    model=Path(read(HERE/'sm120_spec.json')['model'])/'model.safetensors'
    before=model.stat();digest=hashlib.sha256()
    with model.open('rb') as stream:
        length=int.from_bytes(stream.read(8),'little');assert 0<length<16*2**20
        header=json.loads(stream.read(length));entry=header['model.language_model.embed_tokens.weight']
        assert entry['dtype']=='BF16' and entry['shape']==[262144,1536]
        left,right=entry['data_offsets'];assert right-left==805306368
        stream.seek(8+length+left);remaining=right-left
        while remaining:
            block=stream.read(min(2**20,remaining));assert block;digest.update(block);remaining-=len(block)
    after=model.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    return dict(path=str(model),key='model.language_model.embed_tokens.weight',dtype='BF16',
        shape=entry['shape'],bytes=right-left,sha256=digest.hexdigest(),model_imported=False,GPU_access=False)


def retain_raw(record,metadata):
    source=record/'raw_step_work'/Path(metadata['path']).name
    assert source.stat().st_size==metadata['bytes']
    parts=[];digest=hashlib.sha256()
    with source.open('rb') as stream:
        while block:=stream.read(64*2**20):
            part=source.with_name(source.name+f'.part{len(parts):03d}')
            with part.open('xb') as out:out.write(block)
            assert sha(part)==hashlib.sha256(block).hexdigest()
            digest.update(block);parts.append(str(part.relative_to(ROOT)))
    assert digest.hexdigest()==metadata['sha256']
    return dict(bytes=metadata['bytes'],sha256=metadata['sha256'],stored_paths=parts,
        original_local_copy=str(source.relative_to(ROOT)),encoding='concatenated_raw_parts')


if __name__=='__main__':
    manifest = read(HERE/'CPU_closure_job.json')
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
    receipt = read(job/'receipt.json')
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert not receipt.get('resource_violation') and read(job/'job.json')==manifest
    for path,digest in manifest['source_sha256'].items():
        assert sha(Path(path))==digest and sha(job/'sources'/digest)==digest
    combined = read(HERE/'closed_audit_v502_cache.json')
    assert combined['joint_MTP1_M32_witness_passed'] and not combined['task_accuracy_qualified']
    assert not combined['serving_trial_admitted']
    canonical=canonical_head();raw_reconstructions={}
    rows = []
    for row in combined['per_architecture']:
        arch = row['architecture']
        record = BASE/f'runs_MTP1_head_canonical_paired_{arch}_v502_cache'
        recipe = read(HERE/f'{arch}_job.json')
        assert read(record/'job.json')==recipe
        assert read(record/'closed_audit_v502_cache.json')==row
        assert row['joint_MTP1_M32_witness_passed'] and row['fresh_comparison']['passed']
        assert row['fresh_reconciliation']['completed_requests']==10
        for digest in set(recipe['source_sha256'].values()):
            assert sha(record/'source_snapshots'/digest)==digest
        result = read(record/'outputs/results.json')
        for phase in result['phases']:
            head=phase['head_route'];assert head['canonical_head_weight_verified']
            assert head['canonical_checkpoint_head']['sha256']==canonical['sha256']
            assert head['canonical_checkpoint_head']['bytes']==canonical['bytes']
            assert head['first_native_target_call']['output_dtype']=='torch.float32'
        assert result['draft_tokens']==1 and result['passed'] and len(result['responses'])==10
        assert result['comparison']==row['fresh_comparison']
        assert result['reconciliation']==row['fresh_reconciliation']
        active = list((record/'outputs/active_step_work').glob('*.jsonl'))
        assert len(active)==1 and sha(active[0])==result['retained_ledger']['active_sha256']
        for raw in row['raw_ledgers']:
            assert Path(raw['path']).is_file() and Path(raw['path']).stat().st_size==raw['bytes']
            raw_reconstructions[raw['path']]=retain_raw(record,raw)
        (record/'.gitignore').write_text('# Original raw ledger remains local; ordered parts preserve every byte.\nraw_step_work/*.jsonl\n!raw_step_work/*.jsonl.part*\n')
        rows.append(dict(architecture=arch,native_drafts=1,source_pins=row['source_pins_verified'],
            compared_cases=len(row['fresh_comparison']['cases']),reconciled_responses=10,
            prompt_tokens=sorted({response['prompt_tokens'] for response in result['responses']}),
            native_M32_emitted_ID_and_stop_comparison_passed=True,
            actual_native_runtime_and_target_accounting_passed=True))
    spec = importlib.util.spec_from_file_location('retain_MTP1_CPU',HERE.parent/'retain_closed_setup_v490.py')
    archive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archive)
    retained = archive.retain(manifest['label'],'runs_MTP1_head_canonical_closure_CPU_v502_cache')
    report = dict(passed=True,CPU_source_pins_verified=len(manifest['source_sha256']),
        CPU_receipt=receipt,CPU_archive=retained,per_architecture=rows,
        original_prompt_retirement_and_restoration=read(HERE/'CPU_configuration_control_origin.json'),
        task_accuracy_qualified=False,useful_MFU_qualified=False,serving_trial_admitted=False,
        canonical_BF16_head=canonical,head_bytes_independently_verified=True,
        raw_ledger_git_reconstructions=raw_reconstructions,
        raw_preallocated_ledgers_retained_on_Alex=True,source_sha256=sha(Path(__file__)),
        scope='Both complete original GPU outcomes/source snapshots/active ledgers/response bytes and '
              'the successful independent CPU closure retained. Existing CPU closure already rehashes '
              'the large raw ledgers; this check verifies their presence/sizes without repeating it. '
              'Five-case native/M32 composition at one draft only, not a draft-depth performance '
              'comparison, graphs/DP6, population task quality or useful32K/sustained MFU qualification.')
    with (HERE/'complete_retention.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('passed','CPU_source_pins_verified','CPU_archive','per_architecture')}))
