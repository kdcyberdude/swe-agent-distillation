import pytest
import torch

from benchmarks.training_perf import large_sft_shared_token_slots as module


def pool(count=2):
    raw=torch.zeros(count*16,dtype=torch.bfloat16)
    values=module.independent_views(torch,raw.untyped_storage(),16,count)
    return module.Slots(values,object())


def write(slots,lease,value):
    slots.values[lease.slot].fill_(value);slots.written(lease,slots.copy_stream)


def retire(slots,lease):
    slots.read_enqueued(lease,slots.copy_stream);slots.retire(lease)


def test_disjoint_same_storage_does_not_invalidate_other_document_and_own_root_write_does():
    slots=pool();a,b=slots.acquire(0,0,1024),slots.acquire(1,0,468)
    write(slots,a,3);root=slots.read(a)[:4];version=root._version
    write(slots,b,7)
    assert slots.read(a)._version==root._version==version
    assert slots.values[0].untyped_storage().data_ptr()==slots.values[1].untyped_storage().data_ptr()
    assert slots.values[1].data_ptr()-slots.values[0].data_ptr()==32
    root.add_(1)
    with pytest.raises(AssertionError,match='mutated'):slots.read(a)
    assert bool(slots.read(b).eq(7).all())


def test_capacity_duplicate_and_unpublished_reads_fail_without_reusing_live_records():
    slots=pool();a=slots.acquire(0,0,1024)
    with pytest.raises(AssertionError,match='Duplicate'):slots.acquire(0,0,1024)
    b=slots.acquire(0,1024,468)
    with pytest.raises(RuntimeError,match='capacity'):slots.acquire(1,0,1024)
    with pytest.raises(AssertionError,match='Uncommitted'):slots.read(a)
    assert slots.generations==[1,1] and len(slots.active)==2 and not slots.free
    with pytest.raises(AssertionError):slots.acquire(1,1,1024)
    write(slots,a,1);write(slots,b,2);retire(slots,a);retire(slots,b)
    assert slots.finish()['all_slots_released']


def test_no_retirement_before_read_enqueue_or_duplicate_write_commit():
    slots=pool();lease=slots.acquire(0,0,1024);write(slots,lease,2)
    with pytest.raises(AssertionError,match='final old host read'):slots.retire(lease)
    with pytest.raises(AssertionError,match='already committed'):slots.written(lease,slots.copy_stream)
    slots.read_enqueued(lease,slots.copy_stream);slots.read_enqueued(lease,slots.copy_stream)
    slots.retire(lease)
    with pytest.raises(AssertionError,match='Stale'):slots.retire(lease)


def test_stale_owner_fails_after_physical_reuse_and_old_alias_mutation_invalidates_new_owner():
    slots=pool();old=slots.acquire(0,0,1024);other=slots.acquire(1,0,1024)
    write(slots,old,1);write(slots,other,7);old_view=slots.read(old)[:4]
    retire(slots,old);new=slots.acquire(1,1024,468);assert new.slot==old.slot and new.generation==2
    write(slots,new,3)
    with pytest.raises(AssertionError,match='Stale'):slots.read(old)
    assert bool(slots.read(other).eq(7).all())
    old_view.zero_()
    with pytest.raises(AssertionError,match='mutated'):slots.read(new)


def test_write_and_read_stream_mismatch_fails_before_state_change():
    slots=pool();lease=slots.acquire(0,0,1024)
    with pytest.raises(AssertionError,match='one copy stream'):slots.written(lease,object())
    assert slots.owned(lease)['version'] is None
    write(slots,lease,2)
    with pytest.raises(AssertionError,match='one copy stream'):slots.read_enqueued(lease,object())
    assert slots.owned(lease)['reads']==0
    retire(slots,lease);assert slots.finish()['acquires']==1
