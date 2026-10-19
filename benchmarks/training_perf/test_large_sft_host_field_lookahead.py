from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_host_field_lookahead as lookahead


class Plan:
    def __init__(self):
        self.indices=list(range(21,29));self.data={};self.roots={};self.reads=[];self.events=[]
        self.caches={index:SimpleNamespace(root_plan=self,root_index=index,document=2,total=32212,
            host_fields=tuple((name,width) for name,width in
                (lookahead.roots.values.ROOT if index in (24,25,26,27,28) else lookahead.roots.values.FIELDS)
                if name!='root' or (index-21)%3==0)) for index in self.indices}

    def read_host(self,state,start,names):
        self.reads.append((state.root_index,start,names))
        for name in names:
            key=state.root_index,start,name;assert key not in self.data
            self.data[key]=object()

    def prepare(self,state,start):
        self.events.append('original_prepare')
        return dict(current=state.root_index,start=start)


def test_next_anchor_reads_are_missing_fields_only_and_do_not_advance_cursors():
    plan=Plan();plan.data[24,24576,'root']=object()
    result=lookahead.enqueue(plan,plan.caches[27],24576)
    assert plan.reads==[(24,24576,['O']),(25,24576,['O']),(26,24576,['O'])]
    assert result==dict(fields=3,bytes=1024*3*5376*2,reads=3)
    assert lookahead.enqueue(plan,plan.caches[27],24576)==dict(fields=0,bytes=0,reads=0)
    assert lookahead.enqueue(plan,plan.caches[21],24576)==dict(fields=0,bytes=0,reads=0)


def test_uncached_anchor_and_target_keep_their_actual_host_MLP_fields():
    plan=Plan();result=lookahead.enqueue(plan,plan.caches[24],24576)
    assert plan.reads==[(21,24576,['root','O','down']),(22,24576,['O','down']),
        (23,24576,['O','gate','up','down'])]
    assert result==dict(fields=9,bytes=1024*(5376*7+21504*2)*2,reads=3)


def test_invalid_future_document_rejects_before_any_host_copy():
    plan=Plan();plan.caches[25].document=3
    with pytest.raises(AssertionError,match='document ownership'):lookahead.enqueue(plan,plan.caches[27],24576)
    assert not plan.reads and not plan.data


def test_binding_runs_after_original_prepare_restores_on_failure_and_skips_GPU2(monkeypatch):
    monkeypatch.setattr(lookahead.roots,'Roots',Plan);original=Plan.prepare;plan=Plan()
    with pytest.raises(RuntimeError,match='retained failure'):
        with lookahead.binding(rank=3) as proof:
            result=plan.prepare(plan.caches[27],24576)
            assert result==dict(current=27,start=24576) and plan.events==['original_prepare'] and plan.reads
            raise RuntimeError('retained failure')
    assert Plan.prepare is original and proof['restored'] and proof['failed'] and plan.data
    with lookahead.binding(rank=2) as skipped:
        assert Plan.prepare is original
    assert not skipped['enabled'] and skipped['restored'] and not skipped['failed']
