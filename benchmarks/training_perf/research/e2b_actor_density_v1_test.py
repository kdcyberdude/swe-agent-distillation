"""CPU-only transport/gate/cleanup tests; no actor, base weights or CUDA."""
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_density_test_worker',HERE/'e2b_actor_density_v1.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


def response(body,tokens=(40,41)):
    prompt=body['prompt'];ids=prompt+list(tokens) if body['echo'] else list(tokens)
    values=[None]+[-.2]*(len(ids)-1) if body['echo'] else [-.2]*len(ids)
    return {'model':body['model'],'id':'fixture-only','choices':[{'index':0,'token_ids':list(tokens),
        'prompt_token_ids':prompt,'finish_reason':'length','stop_reason':None,
        'prompt_logprobs':[None]+[{str(t):{'logprob':-.2}} for t in prompt[1:]],
        'logprobs':{'tokens':[f'token_id:{t}' for t in ids],'token_logprobs':values}}],
        'usage':{'prompt_tokens':len(prompt),'completion_tokens':len(tokens),'total_tokens':len(ids) if body['echo'] else len(prompt)+len(tokens)}}


class DensityTests(unittest.TestCase):
    def setUp(self):self.case={'input_ids':[2,10,11],'seed':7,'resum_segment_index':0}
    def test_exact_raw_sample_and_echo(self):
        body=worker.request_body(self.case,'base');parsed=worker.parse_response(body,response(body))
        self.assertEqual(parsed['generated_token_ids'],[40,41]);self.assertEqual(parsed['raw_generated_logprobs'],[-.2,-.2])
        body=worker.request_body(self.case,'base',echo=True,sampled=[40,41]);parsed=worker.parse_response(body,response(body,(42,)))
        self.assertEqual(parsed['raw_prompt_logprobs'],[None,-.2,-.2,-.2,-.2])
    def test_prompt_token_shift_count_finish_and_score_rejection(self):
        body=worker.request_body(self.case,'base')
        for mutate in [lambda r:r.update(model='other'),lambda r:r['choices'][0]['prompt_token_ids'].append(99),
            lambda r:r['usage'].update(completion_tokens=1),lambda r:r['choices'][0].update(finish_reason='error'),
            lambda r:r['choices'][0]['logprobs']['tokens'].reverse(),lambda r:r['choices'][0]['logprobs']['token_logprobs'].__setitem__(0,float('nan'))]:
            candidate=copy.deepcopy(response(body));mutate(candidate)
            with self.assertRaises(ValueError):worker.parse_response(body,candidate)
    def test_independent_echo_prompt_logprobs(self):
        body=worker.request_body(self.case,'base',echo=True,sampled=[40]);candidate=response(body,(42,))
        candidate['choices'][0]['prompt_logprobs'][3]['40']['logprob']=-.21
        with self.assertRaises(ValueError):worker.parse_response(body,candidate)
    def test_predeclared_error_gates(self):
        self.assertTrue(worker.comparisons([-.2,-.2],[-.21,-.21])['passed'])
        self.assertFalse(worker.comparisons([-.2]*10,[-.301]+[-.2]*9)['passed'])
        self.assertFalse(worker.comparisons([-.2,-.2],[-.23,-.23])['passed'])
        with self.assertRaises(ValueError):worker.comparisons([-.2],[float('nan')])
    def test_installed_request_sampling_protocol(self):
        from vllm.entrypoints.openai.completion.protocol import CompletionRequest
        request=CompletionRequest(**worker.request_body(self.case,'base'))
        sampled=request.to_sampling_params(32)
        self.assertEqual((sampled.temperature,sampled.top_p,sampled.top_k,sampled.min_p),(1.,1.,0,0.))
        self.assertEqual((sampled.presence_penalty,sampled.frequency_penalty,sampled.repetition_penalty),(0.,0.,1.))
        self.assertEqual((sampled.logprobs,sampled.min_tokens,sampled.max_tokens,sampled.seed),(0,0,32,7))
    def test_environment_scrubs_provider_keys(self):
        old=os.environ.get('FIXTURE_API_KEY');os.environ['FIXTURE_API_KEY']='fixture-value'
        self.assertNotIn('FIXTURE_API_KEY',worker.clean_env())
        if old is None:os.environ.pop('FIXTURE_API_KEY')
        else:os.environ['FIXTURE_API_KEY']=old
    def test_cleanup_own_descendants_after_parent_exit(self):
        # Isolate cleanup in a process so the test runner is not itself its child.
        script="""import ctypes,importlib.util,json,os,pathlib,subprocess,sys,time
ctypes.CDLL(None).prctl(36,1,0,0,0)
s=importlib.util.spec_from_file_location('worker',sys.argv[1]);w=importlib.util.module_from_spec(s);s.loader.exec_module(w)
p=subprocess.Popen([sys.executable,'-c','import subprocess,sys; p=subprocess.Popen([sys.executable,\"-c\",\"import time;time.sleep(30)\"]);print(p.pid,flush=True)'],stdout=subprocess.PIPE,text=True,start_new_session=True)
child=int(p.stdout.readline());p.wait();time.sleep(.05);proof=w.stop_owned((p,));time.sleep(.05)
print(json.dumps({'child':child,'alive':pathlib.Path('/proc/'+str(child)).exists(),'proof':proof}))
"""
        result=subprocess.run([sys.executable,'-c',script,str(HERE/'e2b_actor_density_v1.py')],check=True,capture_output=True,text=True,timeout=10)
        proof=json.loads(result.stdout);self.assertFalse(proof['alive']);self.assertIn(proof['child'],[r['pid'] for r in proof['proof']])


if __name__=='__main__':unittest.main()
