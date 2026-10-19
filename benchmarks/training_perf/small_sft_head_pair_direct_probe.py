"""One 21-sample native/direct-IPC/native bracket under the six-GPU lease."""
import inspect

import small_sft_head_pair_host_relay_probe as host


EDITS = [
    ('from small_sft_head_pair_host_relay import HeadPair', 'from small_sft_head_pair_direct import HeadPair'),
    ("    parser.add_argument('--output',type=Path,required=True)",
     "    parser.add_argument('--output',type=Path,required=True)\n    parser.add_argument('--cudart',type=Path,required=True)"),
    ("    relay_group=dist.new_group([0,2],backend='gloo',timeout=timedelta(seconds=30))",
     "    relay_group=dist.new_group([0,2],backend='gloo',timeout=timedelta(seconds=30))\n    close_group=dist.new_group([0,2],backend='gloo',timeout=timedelta(seconds=45))"),
    ('pair=HeadPair(torch,dist,group,rank,control,selected,host_group=relay_group)',
     'pair=HeadPair(torch,dist,group,rank,control,selected,host_group=relay_group,close_group=close_group,cudart=args.cudart)'),
    ("stats['reserved_bytes.all.peak']+report['external_before_close']['peak_bytes']<=12*2**30",
     "stats['reserved_bytes.all.peak']+report['external_before_close']['peak_bytes']+pair.wire.buffers.allocated_peak<=12*2**30"),
    ("report['host_relay']=pair.receipt()", "report['direct_peer_copy']=pair.receipt()"),
]


def rewrite(source):
    changed = host.rewrite(source)
    for before, after in EDITS:
        assert changed.count(before) == 1, before
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(EDITS):inverse = inverse.replace(after, before, 1)
    assert inverse == host.rewrite(source)
    return changed


if __name__ == '__main__':
    scope = {**vars(host.parent), '__doc__': __doc__}
    exec(compile(rewrite(inspect.getsource(host.parent.main)), __file__+':direct', 'exec'), scope)
    scope['main']()
