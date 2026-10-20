"""Preserve payload guards and require precisely the declared unequal lane set."""
import ast
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import inference_adk_qat_extra5090_load_audit as balanced


class BalancedLoad(unittest.TestCase):
    def fixture(self,directory):
        snapshots=[]
        for rank,count in enumerate(balanced.BATCHES):
            for lane in range(count):
                folder=directory/f'r{rank}-lane{lane}';folder.mkdir()
                payload=(json.dumps(dict(type='start',model_started_ns=(100+lane)*10**9))+'\n').encode()
                (folder/'provider_calls.jsonl').write_bytes(payload)
                digest=hashlib.sha256(payload).hexdigest()
                manifest=dict(snapshot_sha256=f'snapshot-{rank}-{lane}',files={'provider_calls.jsonl':dict(
                    stored_paths=['provider_calls.jsonl'],sha256=digest,bytes=len(payload))})
                (folder/'retention_manifest.json').write_text(json.dumps(manifest))
                snapshots.append(dict(source_directory=f'/work/task--r{rank}-lane{lane}',
                    manifest=str(folder/'retention_manifest.json'),snapshot_sha256=manifest['snapshot_sha256']))
        index=directory/'index.json';index.write_text(json.dumps(dict(snapshots=snapshots)))
        occupancy=directory/'occupancy.json';occupancy.write_text(json.dumps(dict(
            window=dict(start_monotonic=580,end_monotonic=700))))
        return snapshots,index,occupancy

    def test_exact_fixed_total_offers_and_original_timestamps(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);_,index,occupancy=self.fixture(directory)
            with redirect_stdout(io.StringIO()):balanced.run(index,occupancy,480,directory/'out')
            result=json.loads((directory/'out/completion.json').read_text())
            self.assertTrue(result['passed'])
            self.assertEqual([row['declared_lanes'] for row in result['per_rank']],list(balanced.BATCHES))
            self.assertEqual(sum(row['lanes_with_provider_start'] for row in result['per_rank']),816)
            self.assertEqual(sum(row['offered_by_measurement_start'] for row in result['per_rank']),816)
            self.assertEqual(result['per_rank'][0]['first_offer_seconds']['median'],71.5)
            self.assertEqual(result['per_rank'][2]['first_offer_seconds']['median'],63.5)
            self.assertTrue(json.loads((directory/'out/balanced_binding.json').read_text())['exact_original_AST_inverse'])

    def test_missing_or_extra_affinity_rejected(self):
        for kind in ('missing','extra'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as temporary:
                directory=Path(temporary);snapshots,index,occupancy=self.fixture(directory)
                if kind=='missing':snapshots.pop()
                else:
                    extra=deepcopy(snapshots[0]);extra['source_directory']='/work/task--r2-lane128';snapshots.append(extra)
                index.write_text(json.dumps(dict(snapshots=snapshots)))
                with self.assertRaisesRegex(ValueError,'actor affinities'):
                    balanced.run(index,occupancy,480,directory/'out')

    def test_original_payload_hash_guard_remains(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);_,index,occupancy=self.fixture(directory)
            (directory/'r0-lane0/provider_calls.jsonl').write_text('tampered\n')
            with self.assertRaisesRegex(ValueError,'provider bytes changed'):
                balanced.run(index,occupancy,480,directory/'out')

    def test_actual_source_inverse_and_drift_rejection(self):
        source=Path(balanced.original.__file__).read_text();tree=balanced.transform(source)
        node=tree.body[0]
        changed=0
        for parent in ast.walk(node):
            if isinstance(parent,ast.Call) and isinstance(parent.func,ast.Name) and parent.func.id=='range':
                if len(parent.args)==1 and isinstance(parent.args[0],ast.Subscript):
                    parent.args[0]=ast.Constant(128);changed+=1
            if isinstance(parent,ast.keyword) and parent.arg=='declared_lanes':
                parent.value=ast.Constant(128);changed+=1
        self.assertEqual(changed,2)
        original=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='run')
        self.assertEqual(ast.dump(node,include_attributes=False),ast.dump(original,include_attributes=False))
        with self.assertRaisesRegex(ValueError,'lane guards changed'):
            balanced.transform(source.replace('range(128)','range(127)'))


if __name__=='__main__':
    unittest.main()
