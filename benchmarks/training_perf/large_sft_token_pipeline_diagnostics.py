"""Reporting-only pilot successor: retain failed norm gates and closed caches.

Leave the original worker/source pins intact. On a failed5% norm gate, retain
small parameter-wise adapter/gradient/Adam and owned document-gradient files,
avoiding a full-bucket CPU clone. Successful training arithmetic is unchanged.
"""
import inspect
import hashlib
from pathlib import Path
import struct
from types import FunctionType

try:
    from . import large_sft_token_pipeline_run as parent
except ImportError:
    import large_sft_token_pipeline_run as parent

base=parent.base


def verify_checkpoint(record):
    path=Path(record['path']);before=path.stat()
    signature=lambda value:[value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns]
    assert signature(before)==record['stat'] and before.st_size==record['bytes'],'Checkpoint stat changed'
    with path.open('rb') as file:
        size=struct.unpack('<Q',file.read(8))[0];assert 0<size<=2**20
        header=file.read(size)
    digest=hashlib.sha256(header).hexdigest()
    assert len(header)==size and digest==record['header_sha256'],'Checkpoint header changed'
    assert signature(path.stat())==signature(before),'Checkpoint changed during verification'
    return dict(stat=signature(before),header_sha256=digest,header_bytes=size,
        scope='Original size/stat/header guard; no historical full-weight-byte checksum claim')


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['diagnostic_worker_version']==2
    expected=base.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    assert Path(plan['checkpoint_identity']['path']).resolve()==expected.resolve()
    proof=verify_checkpoint(plan['checkpoint_identity'])
    return {**plan,'_checkpoint_identity_verified':proof}


def retain_failed_gate(namespace):
    report=namespace['report'];rank=namespace['rank'];repetition=namespace['repetition']
    norm=namespace['norm'];reference=namespace['reference'];plan=namespace['plan']
    report['failed_gradient_gate']=dict(repetition=repetition,actual_norm=norm,reference_norm=reference,
        relative_error=abs(norm-reference)/reference,first_native_reference=plan['first_gradient_reference'],
        first_native_relative_error=abs(norm-plan['first_gradient_reference'])/plan['first_gradient_reference'],
        prospective_limit=.05,stage_layers=namespace['indices'],completed_documents=len(namespace['documents']),
        global_loss_contributions=namespace['losses'],stage='After original NCCL AVG, before clip and Adam')
    namespace['publish']()
    output=namespace['output']/f'rank{rank}.update{repetition}.failed_norm'
    report['failed_gradient_evidence']=dict(path=str(output),complete=False)
    namespace['publish']()
    try:
        from safetensors.torch import save_file
        output.mkdir(exist_ok=False)
        selected=namespace['selected'];description=namespace['description'];send=namespace['send']
        entries={entry['name']:entry for entry in description['entries']}
        complete_docs=[row['document'] for row in namespace['documents']]
        assert complete_docs==list(range(6))
        records=[]
        for index,(name,p,layer) in enumerate(selected):
            values=dict(adapter=p.detach().cpu().contiguous())
            if p.grad is not None:values['gradient_after_original_AVG']=p.grad.detach().cpu().contiguous()
            state=namespace['optimizer'].state.get(p,{})
            for key in ('exp_avg','exp_avg_sq','step'):
                if key in state:values['Adam_'+key]=state[key].detach().cpu().contiguous()
            entry=entries[name]
            if entry['owner']==rank:
                for document in complete_docs:
                    slot=send[document].narrow(0,entry['offset'],entry['elements']).view(entry['shape'])
                    values[f'document{document}_gradient_before_route_AVG']=slot.detach().cpu().contiguous()
            path=output/f'parameter{index:03d}.safetensors';save_file(values,str(path))
            records.append(dict(index=index,name=name,layer=layer,owned=entry['owner']==rank,
                fields=list(values),path=str(path),sha256=base.sha(path)))
            del values
        metadata=dict(rank=rank,repetition=repetition,gate=report['failed_gradient_gate'],parameters=records,
            documents=namespace['documents'],
            source_sha256=plan['source_sha256'],initial_adapter_sha256=namespace['initial_digest'],
            scope='Failed-gate actual state only. No clip/Adam update after this gradient. Parameter-wise CPU copies bound transient memory; all6owned document gradients retain original BF16 values.')
        base.write(output/'metadata.json',metadata)
        report['failed_gradient_evidence'].update(complete=True,metadata_sha256=base.sha(output/'metadata.json'))
    except Exception as error:
        report['failed_gradient_evidence']['capture_error']=f'{type(error).__name__}: {error}'
    namespace['publish']()


def source():
    return parent.layers.stage.fast.local.attention.replace(inspect.getsource(parent.rank_main),[
        ('    def publish():\n',
         "    report['checkpoint_identity_verified']=plan['_checkpoint_identity_verified']\n"
         '    def publish():\n',1),
        ("                reference=plan['reference_gradient_norms'][repetition]\n",
         "                reference=plan['reference_gradient_norms'][repetition]\n"
         "                if abs(norm-reference)/reference>.05 or (repetition==0 and abs(norm-plan['first_gradient_reference'])/plan['first_gradient_reference']>.05):\n"
         "                    _retain_failed_gate(locals())\n",1),
        ('        owner.close();owner=None\n',
         "        report['prepared_weights_after_close']=weight_cache.report()\n"
         "        assert weight_cache.closed and not weight_cache.values and weight_cache.bytes==0\n"
         "        assert native._native_prepared==owner.prepared\n"
         "        owner.close()\n"
         "        assert not owner.active and owner.raw_bytes==0 and not owner.raw_items\n"
         "        report['raw_owner_closed']=True\n"
         "        owner=None\n",1),
    ])


_namespace={**vars(parent),'_retain_failed_gate':retain_failed_gate}
exec(compile(source(),__file__+':failure_evidence_and_closed_cache','exec'),_namespace)
rank_main=_namespace['rank_main']
main=FunctionType(parent.main.__code__,{**vars(parent),'__file__':__file__,'rank_main':rank_main,
    'validate_plan':validate_plan},'main')


if __name__=='__main__':main()
