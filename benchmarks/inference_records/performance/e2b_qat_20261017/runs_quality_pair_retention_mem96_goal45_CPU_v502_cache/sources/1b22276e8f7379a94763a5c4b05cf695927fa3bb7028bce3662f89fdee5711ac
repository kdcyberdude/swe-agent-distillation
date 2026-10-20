"""Reject stale/wrong-depth composition evidence and preserve native entry binding."""
import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest

import inference_adk_qat_fd_run as original_fd
import inference_adk_qat_mtp1_adk as entry


class Admission(unittest.TestCase):
    def fixture(self,directory):
        source = directory/'closure.py'
        source.write_text('original matching one-draft closure\n')
        expected = entry.sha(source)
        row = dict(joint_MTP1_M32_witness_passed=True,closure_source_sha256=expected,
            fresh_comparison=dict(passed=True,cases=[dict(passed=True) for _ in range(5)]),
            fresh_reconciliation=dict(completed_requests=10),
            original_receipt=dict(exit_code=0,reason='completed',timed_out=False))
        witness = directory/'witness.json'
        proof = dict(joint_MTP1_M32_witness_passed=True,per_architecture=[
            dict(copy.deepcopy(row),architecture=arch) for arch in ('sm120','sm89')])
        witness.write_text(json.dumps(proof))
        spec = dict(joint_MTP1_M32_witness=str(witness),joint_MTP1_M32_witness_sha256=entry.sha(witness),
            joint_MTP1_M32_closure_source=str(source),joint_MTP1_M32_closure_sha256=expected)
        return proof,spec,witness,source

    def test_matching_joint_evidence_and_original_descriptor_function(self):
        with tempfile.TemporaryDirectory() as temporary:
            _,spec,_,_ = self.fixture(Path(temporary))
            entry.validate_joint(spec)
        self.assertIs(entry.admit,original_fd.admit)

    def test_invalid_depth_architecture_comparison_or_accounting_rejected(self):
        for mutation in ('four_draft_only','missing_architecture','duplicate_architecture',
                         'failed_case','missing_case','missing_request','wrong_closure'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as temporary:
                proof,spec,witness,_ = self.fixture(Path(temporary))
                row = proof['per_architecture'][0]
                if mutation=='four_draft_only':
                    proof['joint_MTP4_M32_witness_passed']=proof.pop('joint_MTP1_M32_witness_passed')
                elif mutation=='missing_architecture':
                    proof['per_architecture'].pop()
                elif mutation=='duplicate_architecture':
                    proof['per_architecture'][1]['architecture']='sm120'
                elif mutation=='failed_case':
                    row['fresh_comparison']['cases'][0]['passed']=False
                elif mutation=='missing_case':
                    row['fresh_comparison']['cases'].pop()
                elif mutation=='missing_request':
                    row['fresh_reconciliation']['completed_requests']=9
                else:
                    row['closure_source_sha256']='0'*64
                witness.write_text(json.dumps(proof))
                spec['joint_MTP1_M32_witness_sha256']=entry.sha(witness)
                with self.assertRaises(ValueError):
                    entry.validate_joint(spec)

    def test_changed_witness_or_closure_bytes_rejected(self):
        for changed in ('witness','source'):
            with self.subTest(changed=changed),tempfile.TemporaryDirectory() as temporary:
                _,spec,witness,source = self.fixture(Path(temporary))
                path = witness if changed=='witness' else source
                path.write_text(path.read_text()+'\n')
                with self.assertRaises(ValueError):
                    entry.validate_joint(spec)

    def test_reject_noninteger_or_other_depth_before_arguments_or_GPU(self):
        for depth in (0,2,4,True,'1',1.0):
            with self.subTest(depth=depth),self.assertRaises(ValueError):
                entry.main(draft_tokens=depth)

    def test_failed_or_incomplete_native_receipt_is_rejected(self):
        for mutation in ('missing','failed','timed_out','resource','reason'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as temporary:
                proof,spec,witness,_ = self.fixture(Path(temporary))
                row = proof['per_architecture'][0]
                if mutation=='missing': row.pop('original_receipt')
                elif mutation=='failed': row['original_receipt']['exit_code']=1
                elif mutation=='timed_out': row['original_receipt']['timed_out']=True
                elif mutation=='resource': row['original_receipt']['resource_violation']='memory'
                else: row['original_receipt']['reason']='terminated'
                witness.write_text(json.dumps(proof))
                spec['joint_MTP1_M32_witness_sha256']=entry.sha(witness)
                with self.assertRaises(ValueError):entry.validate_joint(spec)

    def test_one_draft_flags_and_immutable_assistant(self):
        for mutation in ('valid','two','synthetic','scheduler','observer','assistant'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as temporary:
                directory=Path(temporary)
                _,spec,_,_=self.fixture(directory)
                files=[]
                for index in range(6):
                    path=directory/('assistant'+str(index));path.write_bytes(str(index).encode())
                    files.append(dict(name=path.name,bytes=path.stat().st_size,sha256=entry.sha(path)))
                spec.update(prepared=str(directory),step_observer_source='inference_adk_qat_mtp1_scheduler.py',
                    assistant=dict(revision='2d874ef7d29f9a30599a1e4b3c1cbc9595f005df',directory=str(directory),files=files))
                native=dict(method='mtp',model='/assistant',num_speculative_tokens=1,
                    quantization=None,rejection_sample_method='standard')
                scheduler='inference_adk_qat_mtp1_scheduler.Mtp1ObservedScheduler'
                if mutation=='two': native['num_speculative_tokens']=2
                elif mutation=='synthetic': native['rejection_sample_method']='synthetic'
                elif mutation=='scheduler': scheduler='inference_adk_qat_mtp_scheduler.MtpObservedScheduler'
                elif mutation=='observer': spec['step_observer_source']='inference_adk_qat_mtp_scheduler.py'
                elif mutation=='assistant': (directory/'assistant0').write_bytes(b'changed')
                (directory/'run-config.json').write_text(json.dumps(dict(vllm_extra_args=[
                    '--speculative-config',json.dumps(native),'--scheduler-cls',scheduler])))
                if mutation=='valid': entry.validate_inputs(spec)
                else:
                    with self.assertRaises(ValueError):entry.validate_inputs(spec)

    def test_real_native_call_binds_one_and_restores_all_other_source(self):
        path = Path(entry.__file__).with_name('inference_adk_qat_shared_git_adk.py')
        tree,_ = entry.native_entry_tree(entry.sha(path))
        call = next(node for node in ast.walk(tree) if isinstance(node,ast.Call)
                    and isinstance(node.func,ast.Name) and node.func.id=='main')
        observed = []
        namespace = dict(main=lambda **kwargs:observed.append(kwargs))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.Expr(call)],type_ignores=[])),
                     '<actual-native-one-draft-call>','exec'),namespace)
        self.assertEqual(observed,[dict(draft_tokens=1)])
        call.keywords[0].value=ast.Constant(4)
        imported = next(n for n in ast.walk(tree) if isinstance(n,ast.ImportFrom) and n.module=='inference_adk_qat_mtp1_adk')
        imported.module='inference_adk_qat_mtp_adk'
        self.assertEqual(ast.dump(tree,include_attributes=False),
                         ast.dump(ast.parse(path.read_text()),include_attributes=False))


if __name__=='__main__':
    unittest.main()
