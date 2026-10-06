"""Complete source graph and identical generated fresh mechanics."""
import ast
import os
from pathlib import Path
import sys
import unittest

LAB=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration')]
import launch_native_CURRENT_shared_MLP_stream_fresh_parent_v2 as parent
import torch

class CPU(unittest.TestCase):
    def test_every_transitive_local_source_pinned(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'');self.assertFalse(torch.cuda.is_initialized())
        pins=parent.source_pins();directories=(LAB/'adapters',LAB/'orchestration',LAB/'tests',LAB.parent/'benchmarks')
        pending=[Path(parent.__file__),parent.WORKER];seen=set()
        while pending:
            path=pending.pop().resolve()
            if path in seen:continue
            seen.add(path);self.assertTrue(str(path.relative_to(LAB.parent)) in pins,str(path.relative_to(LAB.parent)))
            for node in ast.walk(ast.parse(path.read_text())):
                names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
                for name in names:
                    for directory in directories:
                        candidate=directory/(name.split('.')[0]+'.py')
                        if candidate.is_file():pending.append(candidate);break
        self.assertGreater(len(seen),240);self.assertFalse(torch.cuda.is_initialized())

    def test_runtime_generated_code_unchanged_and_packet_bound(self):
        for name in ('prepare_learner','checkpoint_identity','_original_CURRENT_preflight','_bound_run','restore_mode'):
            self.assertIs(getattr(parent.worker,name).__code__,getattr(parent.worker._fresh_source_v2,name).__code__)
            self.assertIs(getattr(parent.worker,name).__globals__,vars(parent.worker))
        self.assertEqual(parent.PARENT_PACKET,parent.worker.RESTORE_PACKET)
        self.assertTrue(str(parent.PARENT_PACKET).endswith('fresh_v2_CPU_candidate.json'))
        self.assertIn('import native_CURRENT_shared_MLP_stream_fresh_restore_worker_v2 as restore',
            next(value for value in parent.validate_manifest_without_writing.__code__.co_consts if isinstance(value,str) and 'import native_CURRENT' in value))

if __name__=='__main__':unittest.main()
