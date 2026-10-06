"""Exact original graph closure bound to V2; link pre-guard accounting if present."""
from types import FunctionType
import root_close_actual_attention_graph_component_v1 as previous

argparse, json, Path = previous.argparse, previous.json, previous.Path
LAB, ROOT, owned = previous.LAB, previous.ROOT, previous.owned
require, load, link, math = previous.require, previous.load, previous.link, previous.math
GPU5_UUID = previous.GPU5_UUID
IDENT = 'ATTENTIONINNERGRAPH5090V2'
PACKET_SHA = 'a8efc4a31d1ecd86102bde0c919ec07905a52560fe5825e132cd8201d0e31e75'
LABELS, ORDER, PAIRS = previous.LABELS, previous.ORDER, previous.PAIRS
end_exact_lease = previous.end_exact_lease

for _name in ('immutable_inputs', 'bound', 'classify', 'completed_links', 'main'):
    _old = getattr(previous, _name)
    _constants = tuple(value.replace('attention_inner_FW_VJP_graph_component_v1', 'attention_inner_FW_VJP_graph_component_v2')
        if isinstance(value, str) else value for value in _old.__code__.co_consts)
    globals()[_name] = FunctionType(_old.__code__.replace(co_consts=_constants), globals(), argdefs=_old.__defaults__)


def lifecycle_links(out):
    links = previous.lifecycle_links(out)
    path = out / 'graph_capture_accounting_v1.json'
    if path.exists():
        manifest, owner, started = load(out / 'manifest.json'), load(out / 'parent_owned_v1.json'), load(out / 'rank_0_started.json')
        row = load(path)
        bound(row, started, manifest, owner, owned.sha(out / 'manifest.json'))
        require(row['kind'] == 'attention_inner_graph_capture_accounting_v1'
            and row['stage'] == 'post_capture_synchronized_before_unchanged_budget_guard_and_cleanup'
            and row['retained_and_clone_cap_bytes'] == 256 * 2**20
            and row['raw_addresses_or_payloads'] is False,
            'Exact optional pre-guard accounting/source scope required')
        require(row['retained_plus_one_result_clone_bytes'] == row['static_stride_extent_bytes']
            + row['private_pool']['reserved_bytes'] + row['fresh_result_clone_bytes']
            and type(row['cap_would_pass']) is bool and row['cap_would_pass'] ==
            (row['retained_plus_one_result_clone_bytes'] <= 256 * 2**20),
            'Saved unchanged graph budget operands inconsistent')
        links[path.name] = link(path)
    return links


close = FunctionType(previous.close.__code__, {**previous.close.__globals__, **globals()})
main.__globals__.update(close=close)

if __name__ == '__main__': main()
