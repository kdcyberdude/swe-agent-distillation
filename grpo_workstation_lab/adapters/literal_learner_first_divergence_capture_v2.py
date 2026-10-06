"""V1 hooks with the actual optional global-attention V projection handled."""
import ast
import inspect

import literal_learner_first_divergence_capture_v1 as previous

_tree = ast.parse(inspect.getsource(previous.LearnerRows.install).strip())
_loops = [node for node in ast.walk(_tree) if isinstance(node, ast.For)
    and ast.unparse(node.target) == '(name, module)']
if len(_loops) != 1:
    raise RuntimeError('Exact selected-module install loop required')
_loops[0].body[:0] = ast.parse("""if module is None:
    if name != 'v_proj' or layer.self_attn.use_alternative_attention is not True:
        raise RuntimeError('Unexpected absent learner trace module: ' + name)
    self.omitted_modules.append({'layer_index': index, 'module': name,
        'reason': 'Actual global attention_k_eq_v uses the K projection output; no separate V projection exists.'})
    continue
""").body
_scope = dict(previous.__dict__)
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)


class LearnerRows(previous.LearnerRows):
    def __init__(self, query_position=12115):
        super().__init__(query_position)
        self.omitted_modules = []

    install = _scope['install']

    def publish(self, output, rank, metadata):
        return super().publish(output, rank, {**metadata, 'optional_module_omissions': self.omitted_modules})


native_chunk_M_recorder = previous.native_chunk_M_recorder
