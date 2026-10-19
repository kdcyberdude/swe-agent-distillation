"""CPU regression of exact pinned graph API and conservative SM120 patch."""
import importlib.util
from pathlib import Path
import re
import subprocess
import unittest

HERE=Path(__file__).parent
BASE=Path('/alex/gemma_swe_artifacts/mirage_inference_20261015/mirage')
spec=importlib.util.spec_from_file_location('api', HERE/'reproduce_api.py')
api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)

class SourceContracts(unittest.TestCase):
    def test_exact_python_graph_api_failures(self):
        self.assertEqual(len(api.reproduce()['results']),9)
    def test_generic_paged_attention_actual_abi_mismatch(self):
        source=(BASE/'src/kernel/task_register.cc').read_text()
        body=source.split('int TaskRegister::register_paged_attention_task(',1)[1].split('int TaskRegister::',1)[0]
        required=int(re.search(r'assert\(params.size\(\) == (\d+)\)',body)[1])
        self.assertEqual(required,10)
        self.assertIn('int group_id = params[8]',body)
        full=next(x for x in api.reproduce()['results'] if x['cc']==89 and x['op']=='paged_full')
        self.assertEqual(len(full['tasks'][0][1]),6)
        self.assertNotEqual(len(full['tasks'][0][1]),required)
    def test_patch_applies_without_modifying_checkout(self):
        p=subprocess.run(['git','-C',str(BASE),'apply','--check',str((HERE/'sm120_shared_memory.patch').resolve())],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
    def test_attention_semantics_not_established_by_abi_fix(self):
        src=(BASE/'include/mirage/persistent_kernel/tasks/ampere/multitoken_paged_attention_4_16.cuh').read_text()
        self.assertIn('1.0f / sqrtf(static_cast<float>(HEAD_DIM))',src)
        signature=(BASE/'include/mirage/persistent_kernel/tasks/ampere/multitoken_paged_attention.cuh').read_text().split('{',1)[0]
        self.assertNotIn('window_size',signature)

if __name__=='__main__':unittest.main()
