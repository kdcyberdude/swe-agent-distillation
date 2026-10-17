"""Canonical shared40-slot/rolling-state proof for three local decoders.

Use two retained represented documents and visit the first again after its
state is recycled while the second remains live. Original native references,
output/input/LoRA byte checks and debug-then-nondebug passes remain mandatory.
"""
import argparse
import inspect
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_canonical_document_interleave_probe as parent
    from . import large_sft_shared_local_stage as shared
except ImportError:
    import large_sft_canonical_document_interleave_probe as parent
    import large_sft_shared_local_stage as shared


class Documents(parent.documents.Stage):
    def __init__(self,executions):super().__init__(executions);self.visits=[0,1]

    def call(self,document,phase,*args):
        assert document in self.visits,'Stale logical document visit'
        return super().call(self.visits.index(document),phase,*args)

    def recycle(self,slot,total,positions,document):
        assert self.bound and not self.busy and slot in self.finished and document not in self.visits
        self.active[0]=slot;self.busy=True
        try:
            self.execution.recycle(total,positions,document)
            self.visits[slot]=document;self.finished.remove(slot)
        finally:self.busy=False


def schedule(totals):
    blocks=[[(start,min(total,start+1024)) for start in range(0,total,1024)] for total in totals]
    assert len(blocks)==2 and all(len(row)==32 for row in blocks)
    for start,end in blocks[0]:yield 'forward',0,start,end
    for current,next_doc in ((0,1),(1,2)):
        following=blocks[next_doc%2]
        yield 'begin_backward',current,None,None
        for start,end in following[:8]:yield 'forward',next_doc,start,end
        for index,(start,end) in enumerate(blocks[current%2][::-1]):
            yield 'backward',current,start,end
            if index<24:yield 'forward',next_doc,*following[index+8]
        yield 'finish',current,None,None
        if current==0:yield 'recycle',2,None,None
    yield 'begin_backward',2,None,None
    for start,end in blocks[0][::-1]:yield 'backward',2,start,end
    yield 'finish',2,None,None


SEAMS=[
    ("schema='large_sft_canonical_document_interleave_bytes_v1'",
     "schema='large_sft_shared_local_stage_rolling_bytes_v1'",1),
    ("independent_host_storage=True,shared_slot_memory_admitted=False",
     "independent_host_storage=False,shared_slot_memory_admitted=False,shared40_slots_under_test=True,logical_document_fixture_indices=[2,1,2]",1),
    ("stages=[rings.Stage(torch,policy,(0,1,2),native,total,{False:position},GPU_MLP=(1,),verify_native_base=True)\n"
     "        for total,position in zip(totals,positions)]",
     "pools={}\n    stages=[_shared.Stage(torch,policy,(0,1,2),native,total,{False:position},\n"
     "        pools=pools,document=document,GPU_MLP=(1,),verify_native_base=True)\n"
     "        for document,(total,position) in enumerate(zip(totals,positions))]",1),
    ('for execution,total,position in zip(stages,totals,positions):',
     'for document,(execution,total,position) in enumerate(zip(stages,totals,positions)):',1),
    ('execution.reset(total,{False:position})','execution.recycle(total,{False:position},document)',1),
    ('execution=documents.Stage(stages)','execution=_Documents(stages)',1),
    ('for _ in totals','for _ in range(3)',1),
    ('roots[document]','roots[document%2]',2),
    ('incoming_values[document]','incoming_values[document%2]',2),
    ('references[document]','references[document%2]',3),
    ("                    else:\n                        assert phase=='finish'",
     "                    elif phase=='recycle':\n"
     "                        execution.recycle(0,totals[0],{False:positions[0]},document)\n"
     "                    else:\n                        assert phase=='finish'",1),
    ('for doc in range(2)','for doc in range(3)',1),
    ('for document in range(2)','for document in range(3)',1),
    ('len(checks)==24','len(checks)==36',1),
    ("[row['document'] for row in closed]==[0,1]","[row['document'] for row in closed]==[0,1,2]",1),
    ("            report['attempts'].append(dict(attempt=attempt,documents=closed,LoRA_parameter_checks=checks,",
     "            pool_rows={str(index):pool.finish() for index,pool in pools.items()}\n"
     "            assert all(row['peak_live_slots']==40 and row['acquires']==row['retirements']==96*(attempt+1) for row in pool_rows.values())\n"
     "            report['attempts'].append(dict(attempt=attempt,documents=closed,LoRA_parameter_checks=checks,shared_pool_ownership=pool_rows,",1),
    ("len(report['checks'])==256","len(report['checks'])==384",1),
    ("    report['two_document_stage_bindings_restored']=True",
     "    report['two_document_stage_bindings_restored']=True\n"
     "    report['shared_pool_count']=len(pools)\n"
     "    report['shared_host_bytes']=sum(pool.values[0].untyped_storage().nbytes() for pool in pools.values())\n"
     "    report['three_logical_visits_with_live_other_document_reset']=True",1),
]


def operation_source():
    original=inspect.getsource(parent.two_documents);changed=original
    for before,after,count in SEAMS:
        assert changed.count(before)==count,(before,changed.count(before))
        changed=changed.replace(before,after,count)
    inverse=changed
    for before,after,count in reversed(SEAMS):inverse=inverse.replace(after,before,count)
    assert inverse==original,'Original represented inputs, native controls, per-document gradient sums and all byte/finite gates retained'
    return changed


_operation={**vars(parent),'_shared':shared,'_Documents':Documents,'schedule':schedule}
exec(compile(operation_source(),__file__+':canonical_three_visits_shared_host','exec'),_operation)
two_documents=_operation['two_documents']


def source():return parent.source()


def probe_run(plan,output):
    namespace={**vars(parent),'_two_documents':two_documents,'__doc__':__doc__}
    exec(compile(source(),__file__+':canonical_bootstrap_unchanged','exec'),namespace)
    return namespace['run'](plan,output)


_stage=SimpleNamespace(**{**vars(parent._stage),'two_documents':two_documents,'run':probe_run,
    '__file__':__file__,'__doc__':__doc__})
_run=FunctionType(parent._run.__code__,{**parent._run.__globals__,'stage':_stage},'run')


def run(plan,output):return _run(plan,output,'stage')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(parent.canonical.pipeline.parent.local.base.read(args.plan),args.output)
