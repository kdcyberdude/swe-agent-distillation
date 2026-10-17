"""Compare host stopping with the actual source-extracted native scheduler policy."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from cache_binding import generate_greedy,stop_policy
ROOT=Path(__file__).resolve().parents[5]
class NativeStop(unittest.TestCase):
    def test_native_scheduler_finish_and_stop_reason_at_all_three_eos(self):
        path=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/core/sched/utils.py'
        tree=ast.parse(path.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='check_stop')
        fn.returns=None
        for arg in fn.args.args:arg.annotation=None
        status=SimpleNamespace(FINISHED_STOPPED='stop',FINISHED_LENGTH_CAPPED='length')
        scope={'RequestStatus':status}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(path),'exec'),scope)
        policy=stop_policy({'eos_token_id':[1,106,50]},1,26000)
        for token in (1,106,50,7):
            request=SimpleNamespace(pooling_params=None,sampling_params=SimpleNamespace(eos_token_id=1,stop_token_ids=[106,50]),output_token_ids=[token],status=None,stop_reason=None,num_tokens=26001,num_output_tokens=1,max_tokens=1)
            self.assertTrue(scope['check_stop'](request,32768))
            def forbidden(*args):raise AssertionError('already stopped or length capped')
            result=generate_greedy(token,forbidden,policy)
            self.assertEqual((result['finish_reason'],result['stop_reason']),(request.status,request.stop_reason))
if __name__=='__main__':unittest.main()
