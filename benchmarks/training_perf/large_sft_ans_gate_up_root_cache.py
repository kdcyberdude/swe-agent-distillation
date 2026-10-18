"""Exact gate/up GPU records with raw down in the original host slot owner.

Retain original root rounding, copy streams, early field reuse, generation
checks and document dispatch. Scope both the two-field backend and host
layout; restore all imported sources on success and failure.
"""
from contextlib import contextmanager

try:
    from . import large_sft_ans_root_anchor_cache as parent
    from . import large_sft_ans_gate_up_records as records
except ImportError:
    import large_sft_ans_root_anchor_cache as parent
    import large_sft_ans_gate_up_records as records

base=parent.base


def host_fields(first,index,GPU_MLP):
    original=base.values.ROOT if GPU_MLP else base.values.FIELDS
    result=tuple(row for row in original if row[0]!='root' or (index-first)%3==0)
    return result+(('down',5376),) if GPU_MLP else result


@contextmanager
def binding(plan,*,debug=True):
    assert not base.BOUND
    original_fields=base.host_fields
    original_backend=parent.records.Backend
    assert original_backend is records.Original
    base.host_fields=host_fields
    parent.records.Backend=records.Backend
    proof={}
    try:
        with parent.binding(plan,debug=debug) as proof:
            previous_report=base.cache.Cache.report
            def report(self):
                row=previous_report(self)
                if self.compressed_GPU_MLP:
                    assert 'down' in dict(self.host_fields)
                    row.update(GPU_MLP_codec=records.FORMAT,GPU_MLP_fields=['gate','up'],raw_host_down=True)
                return row
            base.cache.Cache.report=report
            try:yield proof
            finally:
                assert base.cache.Cache.report is report
                base.cache.Cache.report=previous_report
    finally:
        assert base.host_fields is host_fields and parent.records.Backend is records.Backend
        base.host_fields=original_fields
        parent.records.Backend=original_backend
        proof['gate_up_backend_and_host_layout_restored']=True
