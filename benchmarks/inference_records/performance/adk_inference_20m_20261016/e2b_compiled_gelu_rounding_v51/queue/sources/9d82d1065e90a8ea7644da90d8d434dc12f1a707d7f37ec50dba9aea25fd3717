"""Bind external native activations without changing GPU code."""
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import screen

HERE=Path(__file__).resolve().parent


class Tests(unittest.TestCase):
    def fixture(self,root):
        records=root/'records/e2b_native_previous_copy_v45';(records/'generation').mkdir(parents=True)
        payload=root/'private/materialized_BF16.pt';payload.parent.mkdir();payload.write_bytes(b'opaque activation fixture, never loaded')
        audit=records/'closed_audit.json'
        audit.write_text(json.dumps(dict(passed=True,native335_exact=True,replay_count=334,materialized_boundaries=6,
            registered_model_tensors_equal=621,observed_extra_count=335,Mirage_executed=False)))
        for name in ('outputs.jsonl','bindings.json'):(records/'generation'/name).write_text('[]\n')
        retention=records/'retention.json'
        retention.write_text(json.dumps(dict(files=[dict(stored_path='generation/'+name,sha256=screen.sha(records/'generation'/name)) for name in ('outputs.jsonl','bindings.json')],external_tensor_payloads=[dict(path=str(payload),sha256=screen.sha(payload),bytes=payload.stat().st_size)])))
        paths=[audit,retention,payload,records/'generation/outputs.jsonl',records/'generation/bindings.json']
        return records,payload,dict(native_audit=str(audit),native_capture_payload=str(payload),source_sha256={str(p):screen.sha(p) for p in paths})

    def test_external_payload_is_hash_bound_and_never_copied_into_records(self):
        with tempfile.TemporaryDirectory() as directory:
            records,payload,spec=self.fixture(Path(directory))
            with patch.object(screen,'NATIVE_RECORDS',records),patch.object(screen,'NATIVE_PAYLOAD',payload):
                screen.validate_capture_evidence(spec)
                payload.write_bytes(b'changed activation fixture')
                with self.assertRaisesRegex(ValueError,'external native activation payload changed'):screen.validate_capture_evidence(spec)
            self.assertFalse(list(records.rglob('*.pt')))

    def test_foreign_capture_or_changed_response_cannot_reuse_native_closure(self):
        with tempfile.TemporaryDirectory() as directory:
            records,payload,spec=self.fixture(Path(directory))
            with patch.object(screen,'NATIVE_RECORDS',records),patch.object(screen,'NATIVE_PAYLOAD',payload):
                with self.assertRaisesRegex(ValueError,'closed V45'):screen.validate_capture_evidence(dict(spec,native_audit=str(records/'foreign.json')))
                (records/'generation/outputs.jsonl').write_text('changed response\n')
                with self.assertRaisesRegex(ValueError,'response/binding record changed'):screen.validate_capture_evidence(spec)

    def test_gpu_operation_and_capture_reader_are_identical_to_v46(self):
        def functions(path):return {n.name:ast.dump(n) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
        old=functions(HERE.parent/'compiled_gelu_reader_v46/screen.py');new=functions(HERE/'screen.py')
        for name in ('worker','read_capture','validate_capture_evidence'):self.assertEqual(old[name],new[name])


if __name__=='__main__':unittest.main()
