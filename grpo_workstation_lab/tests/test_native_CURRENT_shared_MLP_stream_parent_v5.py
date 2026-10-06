"""Focused fresh namespace/Python import tests; no actual payload or GPU access."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
import grpo_workstation_lab.tests.test_native_CURRENT_shared_MLP_stream_parent_v4 as inherited
import launch_native_CURRENT_shared_MLP_stream_cycle_parent_v5 as parent


class CPU(inherited.CPU):
    def setUp(self):
        self.module_binding_v5=patch.object(inherited,'parent',parent);self.module_binding_v5.start()
        super().setUp()

    def tearDown(self):super().tearDown();self.module_binding_v5.stop()

    def test_generated_environment_prefix_and_unconsumed_namespace(self):
        captured=[]
        original=parent._environment_build
        def capture(args):
            manifest,ready=original(args)
            if manifest is not None:captured.append(manifest)
            return manifest,ready
        with patch.object(parent,'_environment_build',side_effect=capture):self.generated_build('candidate')
        manifest=captured[0];command=manifest['command'];boundary=command.index('/usr/bin/python3')
        self.assertEqual(manifest['id'],'RESUMNATIVEK6UPDATECURRENTFAST2')
        self.assertEqual(manifest['resource_request']['ports'],[29838])
        self.assertEqual(command[:boundary].count(parent.COORDINATOR_PYTHONPATH),1)
        self.assertEqual(command[boundary:],manifest['coordinator_command'])
        self.assertEqual(manifest['shared_gpu_builder_command'][1],parent.__file__)
        self.assertEqual(manifest['shared_gpu_builder_command'][3],str(parent.G/'experiments'/manifest['id']/'manifest.json'))
        self.assertIs(vars(parent)['__parent_source'],vars(vars(parent)['__environment_source_v5'])['__parent_source'])

    def test_actual_SystemPython_provider_import_in_fixed_environment_without_CUDA(self):
        base={key:value for key,value in os.environ.items() if key!='PYTHONPATH'}
        base.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        missing=subprocess.run(['/usr/bin/python3','-c','import torch'],env=base,capture_output=True,text=True,timeout=30)
        self.assertNotEqual(missing.returncode,0)
        self.assertIn("No module named 'torch'",missing.stderr)
        code="""import json,sys
from pathlib import Path
root=Path(sys.argv[1]);lab=root/'grpo_workstation_lab'
def refuse_payload(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)):
        path=Path(args[0]).resolve()
        if path.is_relative_to(root/'models') or path.is_relative_to(lab/'experiments'):
            raise AssertionError('Actual payload access forbidden in import fixture')
sys.addaudithook(refuse_payload)
sys.path.insert(0,str(lab/'adapters'))
import torch
assert not torch.cuda.is_initialized()
def refuse_CUDA(*args,**kwargs):raise AssertionError('CUDA initialization forbidden')
torch.cuda._lazy_init=refuse_CUDA
import shared_frozen_native_provider_v1 as provider
assert provider.native._CPU_CACHE=={} and provider.native._GPU_CACHE=={}
assert not torch.cuda.is_initialized()
print(json.dumps({'provider_imported':True,'CUDA_initialized':False,'actual_payload_reads':0}))
"""
        fixed={**base,'PYTHONPATH':parent.COORDINATOR_PYTHONPATH.split('=',1)[1]}
        result=subprocess.run(['/usr/bin/python3','-c',code,str(parent.R)],cwd=parent.G/'orchestration',
            env=fixed,capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),{'provider_imported':True,'CUDA_initialized':False,'actual_payload_reads':0})

if __name__=='__main__':unittest.main()
