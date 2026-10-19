import importlib.util
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation';sys.path.insert(0,str(HERE))
loader=importlib.util.spec_from_file_location('cache_replay_audit',HERE/'audit_cache_replay.py');audit=importlib.util.module_from_spec(loader);loader.loader.exec_module(audit)


class Audit(unittest.TestCase):
    def fixture(self):
        requests=[dict(call=i,index=index,payload=dict(prompt=[index])) for i,index in enumerate((85,408,340,828,829,830,831),1)]
        responses=[dict(reply=dict(choices=[dict(token_ids=[r['index']],text=str(r['index']),finish_reason='stop')])) for r in requests]
        return requests,responses

    def test_identical_and_changed_source_response_are_distinguished(self):
        requests,responses=self.fixture();trial_requests=requests*3;trial_responses=responses*3
        pairs=audit.source_matches(trial_requests,trial_responses,requests,responses);self.assertEqual(len(pairs),21);self.assertTrue(all(r['source_tokens_text_finish_identical'] for r in pairs))
        changed=[dict(reply=dict(choices=[dict(c['reply']['choices'][0])])) for c in responses];changed[-1]['reply']['choices'][0]['text']='changed'
        self.assertFalse(audit.source_matches(requests,changed,requests,responses)[-1]['source_tokens_text_finish_identical'])

    def test_missing_or_changed_original_prefix_rejected(self):
        requests,responses=self.fixture()
        with self.assertRaises(ValueError):audit.source_matches(requests,responses,requests[:-1],responses[:-1])
        requests[0]['index']=1
        with self.assertRaises(ValueError):audit.source_matches(requests,responses,requests,responses)


if __name__=='__main__':unittest.main()
