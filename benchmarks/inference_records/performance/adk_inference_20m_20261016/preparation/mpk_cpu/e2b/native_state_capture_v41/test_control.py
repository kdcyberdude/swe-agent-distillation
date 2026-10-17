"""Preserve native request math and reject export before original335 passes."""
import ast
from dataclasses import dataclass
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock,patch
import state_controller
import run as driver

HERE = Path(__file__).resolve().parent
ORIGINAL = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_native_state_control_v2/inputs')
CAPTURE = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_native_boundary_candidate_v37')


class Tests(unittest.TestCase):
    def test_original_worker_after_removing_explicit_capture_setup_is_identical(self):
        def worker(path):return next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='worker')
        old=worker(ORIGINAL/'inference_e2b_state_control.py')
        new=worker(HERE/'state_controller.py')
        class RemoveCapture(ast.NodeTransformer):
            def visit_Assign(self,node):
                text=ast.unparse(node)
                if text.startswith("config['worker_cls'] =") or text.startswith('capture = export_capture(') or text=="row['stop_reason'] = reply.outputs[0].stop_reason":return None
                return self.generic_visit(node)
            def visit_If(self,node):
                if ast.unparse(node.test)=='calls == 4' and len(node.body)==1 and isinstance(node.body[0],ast.Expr) and "collective_rpc('boundary_arm')" in ast.unparse(node.body[0]):return None
                return self.generic_visit(node)
            def visit_keyword(self,node):
                if node.arg=='native_capture':return None
                if node.arg=='scope':node.value=ast.Constant(value='reporting scope')
                return self.generic_visit(node)
        old=RemoveCapture().visit(old);new=RemoveCapture().visit(new)
        self.assertEqual(ast.dump(old),ast.dump(new))

    def test_frozen_observer_and_native_dependencies_are_unchanged(self):
        for name in ('observer.py','identity.py','native_worker.py','inventory.json'):
            self.assertEqual((HERE/name).read_bytes(),(CAPTURE/name).read_bytes())
        for name in ('inference_e2b_native_identity.py','inference_e2b_native_state.py','inference_e2b_offline_batch_control.py','inference_bench.py'):
            self.assertEqual((HERE/name).read_bytes(),(ORIGINAL/name).read_bytes())

    def test_mismatched_native_target_prevents_take_and_payload_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'reference.json';path.write_text(json.dumps(dict(token_ids=[1]*335,text='original',finish_reason='stop')))
            llm=Mock()
            with self.assertRaisesRegex(ValueError,'335-token reference'):
                state_controller.export_capture(llm,Path(directory),path,dict(token_ids=[2]*377,text='changed',finish_reason='stop'))
            llm.collective_rpc.assert_not_called()
            self.assertFalse((Path(directory)/'materialized_BF16.pt').exists())

    def test_export_uses_original334_count_and_actual_final_consumed_position(self):
        target=dict(token_ids=[1]*335,text='original',finish_reason='stop',actual_prompt_token_ids=[2]*123)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'reference.json';path.write_text(json.dumps({k:v for k,v in target.items() if k!='actual_prompt_token_ids'}))
            llm=Mock();llm.collective_rpc.return_value=[]
            with self.assertRaisesRegex(ValueError,'Six actual materialized'):
                state_controller.export_capture(llm,Path(directory),path,target)
            llm.collective_rpc.assert_called_once_with('boundary_take',args=(456,334))

    def test_wrong_label_or_output_cannot_use_the_entry(self):
        with patch.object(driver.base,'read_spec',return_value=dict(label='different',output=str(driver.OUTPUT))):
            with self.assertRaises(ValueError):driver.read_spec(Path('spec'),'hash')
        with patch.object(driver.base,'read_spec',return_value=dict(label=driver.LABEL,output=str(driver.OUTPUT)+'-different')):
            with self.assertRaises(ValueError):driver.read_spec(Path('spec'),'hash')

    def test_complete_native_response_shape_reaches_original334_take(self):
        data=json.loads((CAPTURE/'spec.json').read_text())
        public=json.loads(Path(data['input']).read_text());reference=json.loads(Path(data['reference']).read_text())
        @dataclass
        class Metrics:
            is_corrupted:bool=False
            num_preemptions:int=0
        class NativeFixture:
            def __init__(self,**config):self.calls=0
            def generate(self,prompts,*args,**kwargs):
                self.calls+=1
                result=reference if self.calls==4 else dict(token_ids=[1],text='fixture',finish_reason='stop',stop_reason=None)
                return [SimpleNamespace(prompt_token_ids=p['prompt_token_ids'],metrics=Metrics(),outputs=[SimpleNamespace(**{'stop_reason':None,**result},logprobs=None)]) for p in prompts]
            def collective_rpc(self,name,args=()):
                if name=='boundary_take':
                    if args!=(len(public['requests'][2]['prompt_token_ids'])+333,334):raise AssertionError('Wrong final native position/count')
                    raise RuntimeError('reached original334 native take')
                if name!='boundary_arm':raise AssertionError('Unexpected pre-request RPC')
                return [dict(armed=True)]
        vllm=SimpleNamespace(LLM=NativeFixture,SamplingParams=lambda **kw:kw)
        with tempfile.TemporaryDirectory() as directory,patch.dict('sys.modules',vllm=vllm),patch.dict(os.environ,CUDA_VISIBLE_DEVICES=state_controller.original.UUID):
            args=SimpleNamespace(output=Path(directory)/'generation',reference=data['reference'])
            with self.assertRaisesRegex(RuntimeError,'reached original334 native take'):
                state_controller.worker(args,public)
            rows=[json.loads(s) for s in (args.output/'outputs.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),9);self.assertIn('stop_reason',rows[-1])


if __name__=='__main__':unittest.main()
