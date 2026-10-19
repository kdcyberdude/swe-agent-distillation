"""Conservative native-work bounds around current Overlap.timed packets.

Bind before warm-up and finish after the worker's existing final CUDA join.
The rank labels the original layer owner. Remote head work is covered only if
its reply/gradient joins occur inside the observed owner operation; extra helper
statistics/replay receive no useful-work credit. Actual execution/source/counter
evidence and a sustained worker remain separate requirements.
"""
import time

try:
    from . import large_sft_completion_bounds as completion
    from . import large_sft_overlap_interval_work as work
except ImportError:
    import large_sft_completion_bounds as completion
    import large_sft_overlap_interval_work as work


def owners(stages):
    result={}
    assert len(stages)==6 and {row[0] for row in stages}==set(range(6))
    for rank,first,last in stages:
        assert type(first) is type(last) is int and 0<=first<last<=60
        for layer in range(first,last):
            assert layer not in result
            result[layer]=rank
    assert set(result)==set(range(60))
    return result


class Binding:
    def __init__(self,execution,stages):
        self.execution=execution;self.torch=execution.torch;self.rank=self.torch.cuda.current_device()
        owners(stages);_,self.first,self.last=next(row for row in stages if row[0]==self.rank)
        self.observer=completion.Observer(self.torch,self.rank);self.closed=False
        self.original=execution.timed;self.had_instance_method='timed' in vars(execution)
        self.saved=vars(execution).get('timed')
        def timed(phase,document,start,end,operation,*args):
            measured=execution.repetition>0 and phase in ('forward','backward','head')
            before=time.monotonic() if measured else None
            result=self.original(phase,document,start,end,operation,*args)
            if measured:
                assert phase!='head' or self.last==60
                self.observer.submit(dict(rank=self.rank,repetition=execution.repetition,
                    layer=60 if phase=='head' else self.first,document=document,phase=phase,start=start,end=end),before)
            return result
        self.hook=timed;execution.timed=timed

    def finish(self):
        assert not self.closed and self.execution.timed is self.hook
        proof=self.observer.finish();self.closed=True
        if self.had_instance_method:self.execution.timed=self.saved
        else:del self.execution.timed
        return {**proof,'scope':__doc__,'packet_samples':proof['samples'],
            'rank_labels_original_layer_owner':True,'native_work_expansion_and_GPU_execution_verified':False}


def expand(samples,stages):
    owners(stages);ranges={rank:(first,last) for rank,first,last in stages};output=[]
    for row in samples:
        rank,phase,doc,start,end=(row[key] for key in ('rank','phase','document','start','end'))
        assert rank in ranges and phase in ('forward','backward','head') and type(doc) is int and doc in range(6)
        first,last=ranges[rank];total=work.TOKENS[doc]
        if phase=='head':
            assert last==60 and row['layer']==60 and start==0 and end==total
            layers=(60,)
        else:
            assert row['layer']==first and type(start) is type(end) is int
            assert start%1024==0 and 0<=start<end<=total and end==min(start+1024,total)
            layers=range(first,last)
        output.extend({**row,'layer':layer} for layer in layers)
    return output


def check_coverage(proofs,stages):
    assignment=owners(stages)
    expected={(assignment[layer],layer,doc,phase,start,min(total,start+1024))
        for layer in range(60) for doc,total in enumerate(work.TOKENS)
        for phase in ('forward','backward') for start in range(0,total,1024)}
    expected|={(assignment[59],60,doc,'head',0,total) for doc,total in enumerate(work.TOKENS)}
    assert len(proofs)==6 and {proof['rank'] for proof in proofs}==set(range(6))
    samples=[];packets=0
    for proof in proofs:
        assert proof['all_events_observed_and_observer_thread_closed'] and proof['CPU_lower_before_enqueue_and_upper_after_CUDA_query']
        rows=proof['packet_samples'];assert proof['observed_operations']==len(rows)
        assert all(row['rank']==proof['rank'] for row in rows)
        packets+=len(rows);samples.extend(expand(rows,stages))
    checked=work.checked_bounds(dict.fromkeys(expected,1),samples)
    updates=max(row[0] for row in checked)
    assert packets==2310*updates and len(checked)==23046*updates
    return dict(measured_updates=updates,packet_bounds=packets,native_operation_bounds=len(checked),
        exact_natural_native_operation_coverage=True,extra_helper_or_replay_work_credited=False,
        actual_GPU_execution_verified=False,sustained_MFU_qualified=False)
