"""Stdlib-only version/session seam checks; no actual positive runtime proof."""
import ast
import hashlib
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
OLD = HERE/'e2b_full_cycle_learner_v2.py'
NEW = HERE/'e2b_full_cycle_learner_v3.py'
GUARD = "    require(isinstance(packet.get('graphics_session'), dict) and bool(packet['graphics_session'])\n            and proof.get('qualified_graphics_session') == packet['graphics_session'],\n            'Explicit qualified graphics session must match the packet exactly')\n"


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class LearnerV3Tests(unittest.TestCase):
    def test_reverse_three_seams_recovers_sealed_v2_exactly(self):
        self.assertEqual(sha(OLD), '77a9d15cf69faf2f4e3e6a6edc6cc788c9a5478d81bb8da4451b99336ed3e326')
        source = NEW.read_text()
        self.assertEqual(source.count(GUARD),1)
        source = source.replace(GUARD, '')
        source = source.replace("READER = HERE/'e2b_chat_fp32_attention_v3_readout.py'", "READER = HERE/'e2b_chat_fp32_attention_v2_readout.py'")
        source = source.replace("proof.get('schema') == 'e2b_actual_chat_FP32_attention_independent_readout_v3'", "proof.get('schema') == 'e2b_actual_chat_FP32_attention_independent_readout_v2'")
        self.assertEqual(source, OLD.read_text())

    def test_session_exact_missing_empty_or_mismatched(self):
        tree = ast.parse(NEW.read_text())
        preflight = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'preflight')
        guard = next(n for n in preflight.body if isinstance(n, ast.Expr) and 'Explicit qualified graphics session' in ast.unparse(n))
        code = compile(ast.Module(body=[guard], type_ignores=[]),str(NEW),'exec')
        # Synthetic declarations only; no actual PID/session is validated here.
        session = {'pid':8219,'start_ticks':123,'UID':1000,'boot_id':'synthetic-only',
            'argv_sha256':'synthetic-only','cwd':'/synthetic','exe':'/synthetic/python',
            'allowed_training_graphics_gpus':[0],'expected_sole_compute_uuid':'synthetic-excluded-GPU6'}
        exec(code,{'require':require,'packet':{'graphics_session':session},'proof':{'qualified_graphics_session':dict(session)}})
        for packet,proof in [({},{}),({'graphics_session':{}},{'qualified_graphics_session':{}}),
            ({'graphics_session':session},{'qualified_graphics_session':{**session,'start_ticks':124}}),
            ({'graphics_session':session},{'qualified_graphics_session':{**session,'allowed_training_graphics_gpus':[2]}}),
            ({'graphics_session':session},{'qualified_graphics_session':None})]:
            with self.assertRaisesRegex(ValueError,'match the packet exactly'):
                exec(code,{'require':require,'packet':packet,'proof':proof})

    def test_actual_owner_failure_rejects_before_later_gates(self):
        tree=ast.parse(NEW.read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='preflight')
        scope={'Path':Path,'sha':sha,'json':json,'require':require,
            'ARITHMETIC':'default_BF16_body_FP32_attention_FP32_head_stable_selected_VJP_v1'}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(NEW),'exec'),scope)
        failed=HERE.parents[1]/'results/training_perf/gpu_queue/jobs/e2b_actual_chat_FP32_attention_density_v2/independent-owner-failure-prefix-v2.json'
        packet={'density_qualification':{'path':str(failed),'sha256':sha(failed)}}
        with self.assertRaisesRegex(ValueError,'NEW actual two-chat'):
            scope['preflight'](packet,{})


if __name__=='__main__':unittest.main()
