"""Host-phase observation of unchanged direct two-field encoding.

Clock reads do not establish device kernel time or a synchronization cause.
Record-size indexing is kept exactly where the original encoder performs it.
"""
import time

try:
    from . import large_sft_ans_gate_up_direct_records as parent
except ImportError:
    import large_sft_ans_gate_up_direct_records as parent

MAX_RECORDS=1920


def source():
    original=parent.encode_source()
    seams=[
        ('    self.initialize(torch)',
         '    assert len(self.encode_CPU_profile)<MAX_RECORDS\n    _t0=_clock()\n    self.initialize(torch)'),
        ('    encoded = self.codec.encode(source, compression_config=cc)',
         '    _t1=_clock()\n    encoded = self.codec.encode(source, compression_config=cc)\n    _t2=_clock()'),
        ('    native = [encoded[index] for index in range(2)]',
         '    native = [encoded[index] for index in range(2)]\n    _t3=_clock()'),
        ('    views = [probe.logical_bytes(torch, part)[0] for part in native]',
         '    views = [probe.logical_bytes(torch, part)[0] for part in native]\n    _t4=_clock()'),
        ('    return packed, metadata',
         "    _t5=_clock()\n    self.encode_CPU_profile.append(dict(record=self.encoded,tokens=tokens,encoded_bytes=packed.numel(),\n"
         "        initialize_pack_config_seconds=_t1-_t0,encode_submit_seconds=_t2-_t1,\n"
         "        batch_index_seconds=_t3-_t2,logical_views_seconds=_t4-_t3,\n"
         "        compact_and_hold_seconds=_t5-_t4,total_seconds=_t5-_t0))\n    return packed, metadata")]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**parent.scope,'_clock':time.perf_counter,'MAX_RECORDS':MAX_RECORDS}
exec(compile(source(),__file__+':clock_reads_only','exec'),scope)


class Backend(parent.Backend):
    encode=scope['encode']

    def __init__(self,plan):
        super().__init__(plan)
        self.encode_CPU_profile=[]

    def close(self):
        report=super().close()
        assert len(self.encode_CPU_profile)==self.encoded
        return {**report,'encode_CPU_profile':self.encode_CPU_profile,
            'encode_CPU_profile_scope':__doc__,'encode_CPU_profile_maximum_records':MAX_RECORDS}
