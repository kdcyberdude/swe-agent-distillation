"""Salvage operation inputs and packet costs without admitting a failed model run."""
import argparse,hashlib,json,math,resource,signal,time
from pathlib import Path
try:
    from .large_sft_fresh_GPU0_packet_trace_analysis import analyze
except ImportError:
    from large_sft_fresh_GPU0_packet_trace_analysis import analyze


def read(path):return json.loads(Path(path).read_text())


def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)


def checked(record):
    path=Path(record['path']);assert ref(path)==record
    return path


def header(path):
    with Path(path).open('rb') as file:
        size=int.from_bytes(file.read(8),'little');assert 0<size<=512*2**10
        result=json.loads(file.read(size))
    return result,8+size


def BF16_input(path,shape):
    import numpy as np
    table,offset=header(path);assert set(table)-{'__metadata__'}=={'incoming'}
    expected=2*math.prod(shape)
    assert table['incoming']==dict(dtype='BF16',shape=shape,data_offsets=[0,expected])
    assert Path(path).stat().st_size==offset+expected
    nonzero=False
    with Path(path).open('rb') as file:
        file.seek(offset)
        while chunk:=file.read(2**20):
            words=np.frombuffer(chunk,dtype='<u2')
            assert not bool(((words&0x7f80)==0x7f80).any()),'Nonfinite represented BF16 input'
            nonzero|=bool((words&0x7fff).any())
    assert nonzero,'Zero represented incoming derivative'
    return dict(all_represented_BF16_words_finite=True,nonzero=True,payload_bytes=expected)


def payloads_equal(left,right):
    a,ao=header(left);b,bo=header(right)
    names=set(a)-{'__metadata__'};assert names==set(b)-{'__metadata__'}
    # File metadata and dictionary order do not alter tensor words.
    with Path(left).open('rb') as first,Path(right).open('rb') as second:
        for name in names:
            x,y=a[name],b[name];assert x['shape']==y['shape'] and x['dtype']==y['dtype']
            size=x['data_offsets'][1]-x['data_offsets'][0]
            assert size==y['data_offsets'][1]-y['data_offsets'][0]
            first.seek(ao+x['data_offsets'][0]);second.seek(bo+y['data_offsets'][0])
            while size:
                count=min(size,2**20);left_bytes=first.read(count);right_bytes=second.read(count)
                assert len(left_bytes)==len(right_bytes)==count,'Truncated tensor payload'
                if left_bytes!=right_bytes:return False
                size-=count
    return True


def failed_run(directory):
    receipt=read(directory/'receipt.json');summary=read(directory/'worker/summary.json')
    rank0=read(directory/'worker/rank0.result.json')
    assert receipt['exit_code']==1 and receipt['reason']=='completed' and not receipt['timed_out']
    assert not summary['passed'] and not rank0['complete'] and not rank0['cleanup_complete']
    traceback=rank0['failure_traceback']
    assert 'large_sft_current_packet_completion.py' in traceback and 'self.execution.timed is self.hook' in traceback
    assert not list((directory/'worker').glob('rank*.training-state.safetensors')),'Unexpected endpoint: inspect separately'
    return receipt,summary,rank0


def run(manifest):
    began=time.monotonic();producer=Path(manifest['producer']);control=Path(manifest['control'])
    for record in manifest['records']:checked(record)
    receipt,summary,rank0=failed_run(producer);job=read(producer/'job.json');launch=read(producer/'launch.json')
    assert launch['job_sha256']==ref(producer/'job.json')['sha256'] and launch['source_sha256']==job['source_sha256']
    for digest in set(job['source_sha256'].values()):assert ref(producer/'sources'/digest)['sha256']==digest
    assert not Path('/proc',str(launch['pid'])).exists()
    boots=list(producer.glob('worker/rank*.boot.json'));assert len(boots)==6
    assert all(not Path('/proc',str(read(path)['pid'])).exists() for path in boots)
    plan=read(producer/'sources'/job['source_sha256'][job['command'][job['command'].index('--plan')+1]])
    old0=read(control/'worker/rank0.result.json');proof=read(checked(manifest['control_readout']))
    assert proof['passed'] and proof['all18_owned_gradient_words_exact'] and proof['all880_endpoint_words_exact']
    assert read(control/'receipt.json')['exit_code']==0
    assert rank0['initial_adapter_sha256']==old0['initial_adapter_sha256']
    assert rank0['checkpoint_layer_scalars']==old0['checkpoint_layer_scalars']
    assert rank0['checkpoint_layer_scalars']['all_checkpoint_scalar_bytes'] and rank0['checkpoint_layer_scalars']['layers']==60
    capture=rank0['actual_GPU0_VJP_inputs']
    assert capture['reset_warmup_only'] and not capture['measured_update_capture'] and not capture['frozen_weights_exported']
    expected={f'model.language_model.layers.{layer}.mlp.{kind}_proj' for layer in range(9,21) for kind in ('gate','up')}|{
        f'model.language_model.layers.{layer}.self_attn.q_proj' for layer in (11,17)}
    assert len(capture['cases'])==26 and {row['descriptor']['stem'] for row in capture['cases']}==expected
    inputs=[]
    for row in capture['cases']:
        path=checked(dict(path=row['path'],sha256=row['sha256']));spec=row['descriptor'];compute=row['actual_compute']
        assert path.resolve().is_relative_to((producer/'worker/rank0.actual_VJP_inputs').resolve())
        assert spec['path']==plan['checkpoint_identity']['path'] and spec['checkpoint_stat'][1:]==plan['checkpoint_identity']['stat'][1:]
        assert row['shape']==[1024,spec['shape'][0]] and spec['shape'][1]==5376 and 9<=spec['layer']<21
        assert row['represented_dtype']=='BF16' and row['finite'] and row['nonzero'] and not row['frozen_weights_exported']
        assert compute['repetition']==0 and compute['phase']=='B' and compute['end']-compute['start']==1024
        inputs.append({**row,**BF16_input(path,row['shape'])})
    gradients=[]
    for rank in range(6):
        result=read(producer/'worker'/f'rank{rank}.result.json');previous=read(control/'worker'/f'rank{rank}.result.json')
        assert result['initial_adapter_sha256']==previous['initial_adapter_sha256'] and len(result['rows'])==3
        for rep in range(3):
            path=producer/'worker'/f'rank{rank}.rep{rep}.owned_document_gradients.safetensors'
            old=previous['owned_document_gradients'][rep];old_path=checked(dict(path=old['path'],sha256=old['sha256']))
            retained=next((row for row in result['owned_document_gradients'] if row['repetition']==rep),None)
            if retained:assert path.resolve()==checked(dict(path=retained['path'],sha256=retained['sha256'])).resolve()
            item=dict(rank=rank,repetition=rep,diagnostic_hash_sealed_before_failure=retained is not None)
            try:item.update(candidate=ref(path),control=ref(old_path),all_tensor_words_equal=payloads_equal(path,old_path))
            except (OSError,AssertionError,ValueError) as error:item.update(all_tensor_words_equal=False,error=f'{type(error).__name__}: {error}')
            gradients.append(item)
    profile=rank0['GPU0_packet_kernel_profile'];assert profile['stopped'] and not profile['MFU_qualified'] and not profile['performance_promotion_allowed']
    trace=checked(profile['trace']);checked(profile['operator_table'])
    assert trace.resolve()==(producer/'worker/rank0.packet-kernels.json').resolve() and 0<trace.stat().st_size<=512*2**20
    assert len(profile['packet_windows'])==16
    analysis=analyze(read(trace))
    return dict(schema='large_sft_failed_GPU0_profile_operation_salvage_v1',source_run_complete=False,model_admitted=False,
        MFU_qualified=False,training_quality_qualified=False,endpoint_exported=False,all880_endpoint_words_exact=False,
        admitted_for_operation_FP64_screen=True,actual_GPU0_VJP_inputs={**capture,'cases':inputs},
        all18_owned_gradient_words_exact=all(row['all_tensor_words_equal'] for row in gradients),gradient_diagnostics=gradients,
        packet_trace_analysis=analysis,profile=profile,producer_receipt=ref(producer/'receipt.json'),producer_summary=ref(producer/'worker/summary.json'),
        producer_snapshots_verified=len(job['source_sha256']),initial_adapter_SHA=rank0['initial_adapter_sha256'],
        checkpoint_scalar_SHA=rank0['checkpoint_layer_scalars']['sha256'],failure=rank0['error'],failure_traceback=rank0['failure_traceback'],
        source=ref(__file__),control_readout=manifest['control_readout'],analysis_seconds=time.monotonic()-began,
        CPU_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        scope='Failed cleanup ownership gate remains failed. Only26 intact finite warm BF16 derivative inputs and16 launch-correlated packet samples admitted for operation research. Final async diagnostics and every endpoint are absent; gradient comparisons do not establish whole-model closure, quality, MFU or a causal bottleneck.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    resource.setrlimit(resource.RLIMIT_AS,(16*2**30,16*2**30));resource.setrlimit(resource.RLIMIT_CPU,(180,185))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded failed-profile CPU analysis')));signal.alarm(230)
    report=run(read(args.manifest));args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
