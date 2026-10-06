"""Add only strong caller-stream binding/refusal to the sealed one-key graph."""
import ast
import hashlib
import inspect
from pathlib import Path
import textwrap

import attention_inner_FW_VJP_cuda_graph_v1 as previous

previous.require(hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest() ==
    'a5985e88419bca6e4ba24bf3cbb02e8bc0b8f775f6618a2ceb8c6222d0247c0e', 'Exact sealed graph V1 required')
_tree = ast.parse(textwrap.dedent(inspect.getsource(previous.SingleInnerGraph.run)))
_boundaries = [node for node in ast.walk(_tree) if isinstance(node, ast.With)
    and ast.unparse(node.items[0].context_expr) == 'torch.cuda.device(query.device)']
previous.require(len(_boundaries) == 1, 'Exact original pre-copy/replay/clone stream boundary required')
_boundaries[0].body[:0] = ast.parse("""
_actual_execution_stream = torch.cuda.current_stream(query.device)
require(_actual_execution_stream.device == self._bound_execution_stream.device and
    _actual_execution_stream.cuda_stream == self._bound_execution_stream.cuda_stream,
    'Different execution stream refused before static copy/replay/clone')
""").body
_scope = dict(previous.__dict__)
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)


class SingleInnerGraph(previous.SingleInnerGraph):
    run = _scope['run']

    def _capture(self, inputs, *args):
        with previous.torch.cuda.device(inputs[0].device):
            self._bound_execution_stream = previous.torch.cuda.current_stream(inputs[0].device)
            return super()._capture(inputs, *args)

    def clear(self):
        result = super().clear()
        self._bound_execution_stream = None
        return result

ENABLED_BY_DEFAULT = previous.ENABLED_BY_DEFAULT
