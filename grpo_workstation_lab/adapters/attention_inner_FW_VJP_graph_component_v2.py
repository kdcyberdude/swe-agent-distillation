"""Same owned graph probe with durable pre-guard capture accounting, no cap change."""
import argparse
import ast
import copy
import inspect
from pathlib import Path
import textwrap
from types import FunctionType

import attention_inner_FW_VJP_graph_component_v1 as previous
import attention_inner_FW_VJP_cuda_graph_v3 as backend

ROOT, LAB, shared = previous.ROOT, previous.LAB, previous.shared
os, time, gc, ownership = previous.os, previous.time, previous.gc, previous.ownership
IDENT = 'ATTENTIONINNERGRAPH5090V2'
UNIT = 'grpo-lab-attentioninnergraph5090v2.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/attention_inner_FW_VJP_graph_component_v2.json'
ORDER, LABELS = previous.ORDER, previous.LABELS
CONTRACT = {**previous.CONTRACT, 'capture_accounting_before_unchanged_guard': True}
for _name in ('preflight', 'execution_gate', 'memory_snapshot', 'inputs', 'raw_values', 'measured', 'checks', 'passed', 'run'):
    _old = getattr(previous, _name)
    _constants = tuple(29815 if value == 29814 else '--master-port=29815' if value == '--master-port=29814'
        else value for value in _old.__code__.co_consts)
    globals()[_name] = FunctionType(_old.__code__.replace(co_consts=_constants), {**_old.__globals__, **globals()}, argdefs=_old.__defaults__)

_original_tree = ast.parse(textwrap.dedent(inspect.getsource(previous.run_component)))
_tree = copy.deepcopy(_original_tree)
_nodes = [node for node in ast.walk(_tree) if isinstance(node, ast.Call)
    and ast.unparse(node) == 'backend.SingleInnerGraph(enabled=True)']
shared.require(len(_nodes) == 1, 'Exact original graph construction boundary required')
_nodes[0].keywords.append(ast.keyword(arg='accounting_sink', value=ast.Name(id='_accounting_sink', ctx=ast.Load())))
_body = _tree.body[0].body
_at = next(index for index, node in enumerate(_body) if isinstance(node, ast.Assign)
    and any(isinstance(child, ast.Name) and child.id == 'graph' for child in ast.walk(node.targets[0])))
_body[_at:_at] = ast.parse("""
def _accounting_sink(row):
    shared.new_json(OUT / 'graph_capture_accounting_v1.json', {**metadata, **row})
""").body
_failures = [node for node in ast.walk(_tree) if isinstance(node, ast.Dict)
    and any(isinstance(key, ast.Constant) and key.value == 'active_phase' for key in node.keys)]
shared.require(len(_failures) == 1, 'Exact original failure receipt boundary required')
_extra = ast.parse("""{'graph_readout_before_clear': dict(graph.readout),
    'capture_accounting': {'path': str(OUT / 'graph_capture_accounting_v1.json'),
        'sha256': shared.digest(OUT / 'graph_capture_accounting_v1.json')}
        if (OUT / 'graph_capture_accounting_v1.json').exists() else None}""", mode='eval').body
_failures[0].keys.extend(_extra.keys); _failures[0].values.extend(_extra.values)
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
execution_gate.__globals__.update(preflight=preflight)
run.__globals__.update(_run=run_component)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True); run(parser.parse_args().manifest)
