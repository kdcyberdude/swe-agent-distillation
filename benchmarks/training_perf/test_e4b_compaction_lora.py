from copy import deepcopy
from pathlib import Path
import sys
import gzip
import hashlib
import json
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from e4b_compaction_lora import SERIALIZATION, backward_batch, collate, evaluate, epoch_batches, labels_for, microbatches, load_rows, validation_sample, tensorboard_event


def row(tokens, start):
    return dict(input_ids=tokens,loss_start=start,token_count=len(tokens),target_tokens=len(tokens)-start)


def test_dynamic_microbatches_preserve_rows_and_isolate_contexts():
    rows = [row(list(range(n)),n-1) for n in [4,5,8,10,20]]
    batches = list(microbatches(rows,3,16))
    assert [r for batch in batches for r in batch] == rows
    assert all(len(b)==1 or max(r['token_count'] for r in b)*len(b)<=16 for b in batches)
    assert labels_for(rows[0]) == [-100,-100,-100,3]


def test_padding_mask_and_token_weighted_gradient_match_unbatched_reference():
    torch = pytest.importorskip('torch')
    class CausalFixture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(16,8)
            self.head = torch.nn.Linear(8,16)
        def forward(self,input_ids,labels,attention_mask,use_cache=False):
            assert not use_cache
            assert torch.all(labels[attention_mask==0] == -100)
            logits = self.head(self.embedding(input_ids))[:, :-1]
            return SimpleNamespace(loss=torch.nn.functional.cross_entropy(logits.reshape(-1,16),
                labels[:,1:].reshape(-1),ignore_index=-100))
    torch.manual_seed(7)
    reference = CausalFixture()
    batched = deepcopy(reference)
    rows = [row([1,2,3,4],2),row([5,6,7,8,9,10],3),row([1,4,6],2)]
    x = collate(rows,0,'cpu')
    assert x['attention_mask'].tolist() == [[1,1,1,1,0,0],[1,1,1,1,1,1],[1,1,1,0,0,0]]
    expected = backward_batch(reference,rows,0,'cpu',1,32768)
    actual = backward_batch(batched,rows,0,'cpu',4,32768)
    assert actual == pytest.approx(expected,abs=1e-6)
    for a,b in zip(reference.parameters(),batched.parameters()):
        torch.testing.assert_close(a.grad,b.grad,atol=1e-6,rtol=1e-6)


def test_sharded_loader_excludes_partial_evidence_and_rejects_duplicate_tasks(tmp_path):
    sample = row([1,2,3],2)
    sample.update(serialization_version=SERIALIZATION,history_messages_dropped=0,kind='action',summary_number=0,
        actor_context=dict(original_task_retained=True,latest_summary_retained=False),
        source=dict(repo='outside/repo',instance_id='external-1',record_id='record-1',resolved=True,
                    protocol_conversion_version='mini-bash-to-adk-v5',verification='publisher_resolved_not_locally_replayed'),
        axes=dict(family='general_repair'),label_mask_sha256=hashlib.sha256(
            json.dumps([-100,-100,3],separators=(',',':')).encode()).hexdigest())
    def write(shard,key,status,episode):
        directory = tmp_path/shard/'train'
        directory.mkdir(parents=True,exist_ok=True)
        (directory/(key+'.json')).write_text(json.dumps(dict(status=status,episode_sha256=episode)))
        with gzip.open(directory/(key+'.jsonl.gz'),'wt') as stream:
            stream.write(json.dumps(sample) if status=='complete' else 'invalid partial data')
    write('shard-0','a','complete','episode-a')
    write('shard-1','b','quarantined','episode-b')
    loaded, provenance = load_rows(tmp_path,'train')
    assert len(loaded)==1 and len(provenance)==1
    write('shard-1','c','complete','episode-c')
    with pytest.raises(ValueError,match='duplicate task'):
        load_rows(tmp_path,'train')


def test_validation_sampling_represents_tasks_before_repeating_them():
    rows = [dict(source=dict(repo='outside/repo',instance_id=task,record_id=task),kind='action',
                 summary_number=0,target_turn_index=i) for task in ['one','two','three'] for i in range(4)]
    sample = validation_sample(rows,3)
    assert len({r['source']['instance_id'] for r in sample})==3
    assert sample==validation_sample(rows,3)


def test_validation_panel_includes_rare_family_and_summary_without_repeating_tasks():
    rows = [dict(source=dict(repo='outside/repo',instance_id=str(i),record_id=str(i)),
                 axes=dict(family='common'),kind='action',summary_number=0,target_turn_index=0)
            for i in range(40)]
    rows += [dict(source=dict(repo='outside/rare',instance_id='rare',record_id='rare'),
                  axes=dict(family='rare'),kind='summary',summary_number=1,target_turn_index=None)]
    sample = validation_sample(rows,4)
    assert any(r['axes']['family']=='rare' and r['kind']=='summary' for r in sample)
    assert len({r['source']['instance_id'] for r in sample})==4


def test_validation_reports_weighted_loss_and_independent_task_slices():
    torch = pytest.importorskip('torch')
    class Fixture:
        def eval(self): pass
        def train(self): pass
        def __call__(self,input_ids,**kwargs):
            return SimpleNamespace(loss=input_ids[0,0].float())
    rows=[]
    for value,start,task,kind,depth in [(1,2,'one','action',0),(3,1,'one','action',2),(2,2,'two','summary',1)]:
        item=row([value,4,5,6],start)
        item.update(source=dict(repo='outside/repo',instance_id=task),axes=dict(family='repair'),
                    kind=kind,summary_number=depth)
        rows.append(item)
    result=evaluate(Fixture(),rows,0,device='cpu')
    assert result['nll']==pytest.approx(15/7)
    assert result['tasks']==2
    assert result['task_mean_nll']==pytest.approx((11/5+2)/2)
    assert result['groups']['kind:action']['nll']==pytest.approx(11/5)
    assert result['groups']['kind:action']['tasks']==1
    assert result['groups']['memory:post_compaction']['windows']==1
    assert result['groups']['depth:2']['nll']==3


def test_three_epochs_visit_each_window_once_and_reshuffle_without_crossing_boundaries():
    rows=[dict(token_count=10) for _ in range(19)]
    batches=epoch_batches(rows,4,3)
    assert len(batches)==15
    orders=[]
    for epoch in range(1,4):
        order=[i for number,indices in batches if number==epoch for i in indices]
        assert sorted(order)==list(range(19))
        orders.append(order)
    assert len({tuple(order) for order in orders})==3
    assert batches==epoch_batches(rows,4,3)
    assert [len(indices) for _,indices in batches]==[4,4,4,4,3]*3


def test_tensorboard_records_actual_train_and_validation_metrics(tmp_path):
    pytest.importorskip('tensorboard')
    from torch.utils.tensorboard import SummaryWriter
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    with SummaryWriter(str(tmp_path)) as writer:
        tensorboard_event(writer,'optimizer_step',7,dict(loss=1.25,grad_norm=.5,lr=2e-5,
            elapsed=2.,input_tokens=1000,target_tokens=100,peak_allocated=2**30,epoch=1.5))
        tensorboard_event(writer,'validation_periodic',7,dict(nll=1.5,task_mean_nll=1.7,
            groups={'kind:summary':dict(nll=1.8),'memory:post_compaction':dict(nll=1.6)}))
    events=EventAccumulator(str(tmp_path));events.Reload()
    assert events.Scalars('train/loss')[0].value==pytest.approx(1.25)
    assert events.Scalars('train/processed_tokens_per_second')[0].value==500
    assert events.Scalars('validation/kind:summary/nll')[0].value==pytest.approx(1.8)
    assert events.Scalars('validation/memory:post_compaction/nll')[0].step==7
