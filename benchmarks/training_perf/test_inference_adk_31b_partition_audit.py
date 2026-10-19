"""Independent auditor replay of real CPU controller files; no GPU claims."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import test_inference_adk_31b_partition_screen as fixtures

PATH=Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation/audit_partition.py'
loader=importlib.util.spec_from_file_location('partition_audit_CPU',PATH);audit=importlib.util.module_from_spec(loader)
import sys
sys.path.insert(0,str(PATH.parent));loader.loader.exec_module(audit)


class PartitionAudit(unittest.TestCase):
    def fixture(self,root):
        fixtures.PartitionScreen().run_case(root)
        spec=dict(reference_requests=str(root/'inputs.jsonl'),datasets=[dict(name='retrieval',path=str(root/'public.jsonl'),sha256=audit.sha(root/'public.jsonl'))],
            overrides=dict(model='fixture'),pp_layer_partition=[12,12,8,9,7,12],
            long_context_sources_sha256={str(root/name):audit.sha(root/name) for name in ('inputs.jsonl','outputs.jsonl','grades.jsonl')})
        measurements={}
        for phase in audit.PHASES:
            r=json.loads((root/'partition_screen'/(phase+'.json')).read_text());elapsed=r['end_monotonic']-r['start_monotonic']
            # Independent integer reconstruction for five11-token and one10-token replies.
            work=13332845272104960
            measurements[phase]=dict(wall_seconds=elapsed,useful_FLOPs=work,useful_BF16_reference_MFU_pct=100*work/(elapsed*1124.1e12),
                uncached_prefill_tokens_per_full_wall_second=188934/elapsed,output_tokens_per_full_wall_second=65/elapsed,
                decode_queries_excluding_first_per_full_wall_second=59/elapsed)
        return spec,measurements

    def test_replay_controller_files_with_original_actual_work(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'valid';spec,measurements=self.fixture(root);result=audit.evaluate(root,spec,measurements)
            self.assertTrue(result['short_quality_screen_passed']);self.assertTrue(result['loaded_all60_layers_verified'])
            self.assertFalse(result['full_candidate_quality_qualified']);self.assertFalse(result['sustained_50pct_qualified'])

    def test_reject_wrong_numerator_rate_or_missing_raw_reply(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'invalid';spec,measurements=self.fixture(root)
            for field in ('useful_FLOPs','output_tokens_per_full_wall_second'):
                changed=copy.deepcopy(measurements);changed['partition_before'][field]+=1
                with self.subTest(field=field),self.assertRaises(ValueError):audit.evaluate(root,spec,changed)
            path=root/'partition_screen/responses.jsonl';path.write_text('\n'.join(path.read_text().splitlines()[:-1])+'\n')
            with self.assertRaises(ValueError):audit.evaluate(root,spec,measurements)

    def test_reject_unexecuted_layer_and_incorrect_public_answer(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'invalid';spec,measurements=self.fixture(root);path=root/'partition_screen/placement_after.json'
            original=path.read_text();value=json.loads(original);value['results'][0]['actual_layer_indices'].pop();path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):audit.evaluate(root,spec,measurements)
            path.write_text(original);path=root/'partition_screen/responses.jsonl';rows=[json.loads(l) for l in path.read_text().splitlines()]
            rows[0]['reply']['choices'][0]['text']='####0';path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):audit.evaluate(root,spec,measurements)

    def test_intentional_SIGINT_requires_complete_exports_and_rejects_kill(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'window.json').write_text(json.dumps(dict(cleanup_after={})))
            for name in ('gb20x','ad10x'):
                (root/(name+'.sqlite')).write_bytes(b'fixture');(root/(name+'.log')).write_text('Generated:\n\t'+str(root/(name+'.sqlite'))+'\n')
            (root/'collector_exit.json').write_text(json.dumps(dict(gb20x=130,ad10x=130)))
            self.assertTrue(audit.collector_closure(root)['intentional_SIGINT_shutdown'])
            (root/'collector_exit.json').write_text(json.dumps(dict(gb20x=-9,ad10x=130)))
            with self.assertRaises(ValueError):audit.collector_closure(root)
            (root/'collector_exit.json').write_text(json.dumps(dict(gb20x=130,ad10x=130)));(root/'gb20x.log').write_text('Generating...')
            with self.assertRaises(ValueError):audit.collector_closure(root)


if __name__=='__main__':unittest.main()
