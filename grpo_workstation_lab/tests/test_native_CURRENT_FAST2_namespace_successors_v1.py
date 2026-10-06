"""Only synthetic namespace/source/rank fixtures; no runtime or actual payloads."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(LAB/'orchestration'),str(LAB/'adapters'),str(LAB/'tests')]
import root_close_native_CURRENT_shared_MLP_stream_cycle_v2 as update
import root_close_native_CURRENT_original_factory_fresh_v3 as close
import launch_native_CURRENT_shared_MLP_stream_fresh_parent_v3 as parent
from test_root_close_native_CURRENT_shared_MLP_stream_cycle_v1 import fixture
from test_root_close_native_CURRENT_original_factory_fresh_v2 import CPU as OriginalFresh


class CPU(unittest.TestCase):
    def test_update_natural_closure_bodies_and_fresh_identity(self):
        original=vars(update)['__namespace_source_v2']
        for name in ('validate_identity','validate_rows','natural_terminal','retire_exact_lease','rehash_artifacts','execute','main'):
            self.assertIs(getattr(update,name).__code__,getattr(original,name).__code__)
            self.assertIs(getattr(update,name).__globals__,vars(update))
        for arm in ('baseline','candidate'):update.validate_rows(*fixture(arm))
        fast2=LAB/'experiments/RESUMNATIVEK6UPDATECURRENTFAST2'
        self.assertEqual(update.artifact_path(fast2),fast2)
        with self.assertRaises(RuntimeError):update.artifact_path(LAB/'experiments/RESUMNATIVEK6UPDATECURRENTFAST1')
        with patch.object(update,'execute') as execute:
            result=update.main(['--artifact',str(fast2)])
            self.assertEqual(result['runtime_actions'],0);execute.assert_not_called()

    def test_fresh_original_epochs_rank_guards_and_namespace_preserved(self):
        old=vars(close)['__namespace_source_v3']
        for name in ('validate_rank','_original_validate','_original_close','close','main'):
            self.assertIs(getattr(close,name).__code__,getattr(old,name).__code__)
            self.assertIs(getattr(close,name).__globals__,vars(close))
        self.assertEqual(close.IDS['RESUMNATIVEK6RESTOREV6CURRENTFAST2'],'candidate')
        self.assertNotIn('RESUMNATIVEK6RESTOREV6CURRENTFAST1',close.IDS)
        row,started,manifest,owner,metadata=OriginalFresh().fixture();close._epochs.clear()
        close.validate_rank(0,row,started,manifest,owner,metadata,'4'*64)
        with self.assertRaisesRegex(RuntimeError,'distinct'):close.validate_rank(0,row,started,manifest,owner,metadata,'4'*64)
        close._epochs.clear();row['uuid']='wrongGPU'
        with self.assertRaisesRegex(RuntimeError,'physical GPU'):close.validate_rank(0,row,started,manifest,owner,metadata,'4'*64)

    def test_parent_changes_one_namespace_constant_and_retains_worker_packet(self):
        original=vars(parent)['__namespace_parent_source_v3']
        restored=parent._build_fast2.__code__.replace(co_consts=tuple('RESUMNATIVEK6RESTOREV6CURRENTFAST1'
            if value=='RESUMNATIVEK6RESTOREV6CURRENTFAST2' else value for value in parent._build_fast2.__code__.co_consts))
        self.assertEqual(restored,original.build.__code__)
        self.assertIs(parent.WORKER,original.WORKER);self.assertEqual(parent.PARENT_PACKET,parent.worker.RESTORE_PACKET)
        self.assertIs(parent.source_pins,original.source_pins)
        self.assertEqual(parent._build_fast2.__globals__['PORT'],parent.PORT)
        for name in ('_original_build','execute','main','_old_validate_manifest'):
            self.assertIs(getattr(parent,name).__globals__,vars(parent))

    def test_namespace_source_sidecar_before_original_CPU_preflight(self):
        evidence={'CPU_candidate':{'path':'namespace_CPU_fixture','sha256':'0'*64},
            'independent_source_review':{'path':'namespace_review_fixture','sha256':'1'*64},
            'source_sha256':{'new_namespace_source_fixture.py':'2'*64}}
        manifest={'source_sha256':{'old_worker_fixture.py':'3'*64},'restore_CPU_candidate':{'old':'original699'},
            'independent_restore_source_review':{'old':'original699'}}
        with patch.object(parent,'_namespace_evidence',evidence),patch.object(parent,'_old_validate_manifest') as original:
            parent.validate_manifest_without_writing(manifest)
            self.assertEqual(manifest['namespace_CPU_candidate'],evidence['CPU_candidate'])
            self.assertEqual(manifest['restore_CPU_candidate'],{'old':'original699'})
            original.assert_called_once_with(manifest)
        with patch.object(parent,'_namespace_evidence',None),patch.object(parent,'_old_validate_manifest') as original:
            with self.assertRaisesRegex(RuntimeError,'must precede'):parent.validate_manifest_without_writing(manifest)
            original.assert_not_called()

    def test_real_namespace_packet_review_source_hash_gate(self):
        with tempfile.TemporaryDirectory(dir=LAB/'tests',prefix='CURRENT_namespace_CPU_') as directory:
            root=Path(directory);source=root/'source.py';source.write_text('# actual bounded source fixture\nx=1\n')
            pins={str(source.relative_to(parent.R)):parent.p.sha(source)}
            packet=root/'packet.json';packet.write_text(json.dumps({'kind':'native_CURRENT_FAST2_namespace_successors_v1_CPU_readiness',
                'status':'pass_CPU_source_scope_only','source_sha256':pins}))
            review=root/'review.json';review.write_text(json.dumps({'kind':'native_CURRENT_FAST2_namespace_successors_v1_independent_source_review',
                'status':'pass','independent_review':True,'source_sha256':pins,
                'reviewed_packet':{'path':str(packet),'sha256':parent.p.sha(packet)}}))
            with patch.object(parent,'NAMESPACE_PACKET',packet),patch.object(parent,'NAMESPACE_REVIEW',review):
                proof=parent.namespace_source_gate()
                self.assertEqual(proof['source_sha256'][str(source.relative_to(parent.R))],pins[str(source.relative_to(parent.R))])
                source.write_text('# changed bounded source fixture\nx=2\n')
                with self.assertRaises(RuntimeError):parent.namespace_source_gate()
        with patch.object(parent,'namespace_source_gate',side_effect=RuntimeError('SOURCE_FIRST')),patch.object(parent,'_build_fast2') as original:
            with self.assertRaisesRegex(RuntimeError,'SOURCE_FIRST'):parent.build(type('Args',(),{'update':Path('/CPU_fixture')})())
            original.assert_not_called()

    def test_fresh_direct_default_dry_has_no_payload_or_runtime(self):
        result=subprocess.run(['/usr/bin/python3',parent.__file__,'--id','RESUMNATIVEK6RESTOREV6CURRENTFAST2'],
            cwd=LAB/'orchestration',capture_output=True,text=True,timeout=30,
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1',
                'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'})
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertFalse(json.loads(result.stdout)['launch_admitted'])

if __name__=='__main__':unittest.main()
