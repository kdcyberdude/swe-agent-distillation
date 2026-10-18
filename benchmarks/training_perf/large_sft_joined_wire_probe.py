"""Original two-pass expandable-buffer packet proof with immediate stream joins."""
import argparse
from pathlib import Path
from types import SimpleNamespace

try:
    from . import large_sft_expandable_wire_probe as parent
    from . import large_sft_joined_wire as transport
except ImportError:
    import large_sft_expandable_wire_probe as parent
    import large_sft_joined_wire as transport

BEFORE="        assert final['pending_send_reuses']>0 and final['all_logical_owners_closed'] and final['all_requests_joined_to_current_stream']"
AFTER="""        assert final['communication_join_policy']==_policy
        assert final['immediate_request_stream_joins']*final['passes']==final['sends']+final['receives']
        assert final['all_logical_owners_closed'] and final['all_requests_joined_to_current_stream']"""


def source():
    original=parent.source();assert original.count(BEFORE)==1
    changed=original.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1)==original
    return changed


scope={**parent._scope,'transport':SimpleNamespace(Runtime=transport.Runtime),'_policy':transport.POLICY,'__doc__':__doc__}
exec(compile(source(),__file__+':same_all_bit_patterns_tails_and_delays_with_stream_joins','exec'),scope)
run=scope['run']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(parent.parent.base.read(args.plan),args.output)
