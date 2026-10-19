import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import inference_adk_31b_policy_prefix as policy


def workers():
    return [dict(worker_rank=i,compiler_policy=dict(deterministic=True,batch_invariant=True,deterministic_env='1',batch_invariant_env='1',
        effective_deterministic=True,global_deterministic=False,
        vllm_batch_invariant=False,vllm_batch_invariant_env='0',model_dtype='torch.bfloat16')) for i in range(6)]


class NativePolicy(unittest.TestCase):
    def test_launch_injects_native_flags_and_replaces_only_observer(self):
        def base(benchmark,spec,cache):
            benchmark.normalize=lambda config,prepared=None:dict(vllm_extra_args=['--scheduler-cls','native_budget','--worker-extension-cls','old.PartitionWitness'])
            benchmark.docker_command=lambda *args:['docker','run','--entrypoint','python','frozen_image']
        benchmark=SimpleNamespace()
        with patch.object(policy.replay.diagnostic.canary.target,'configure',base):policy.configure(benchmark,{},None)
        config=benchmark.normalize({});self.assertEqual(config['vllm_extra_args'],['--scheduler-cls','native_budget','--worker-extension-cls',policy.EXTENSION])
        command=benchmark.docker_command(config,None,None,None);self.assertEqual(command[-3:],['--entrypoint','python','frozen_image'])
        self.assertEqual(command[2:-3],['-e','TORCHINDUCTOR_DETERMINISTIC=1','-e','TORCHINDUCTOR_BATCH_INVARIANT=1','-e','VLLM_BATCH_INVARIANT=0'])

    def test_missing_or_wrong_actual_worker_policy_stops_before_quality(self):
        cases=[workers()[:-1],workers(),workers(),workers()];cases[1][-1]['compiler_policy']['effective_deterministic']=False
        cases[2][-1]['compiler_policy']['vllm_batch_invariant']=True;cases[3][-1]['worker_rank']=0
        for rows in cases:
            with self.subTest(rows=rows),tempfile.TemporaryDirectory() as name,patch.object(policy,'post',return_value=dict(results=rows)),patch.object(policy.replay,'screen') as screen:
                with self.assertRaises(ValueError):policy.screen([],dict(port=0),Path(name),None,clock=lambda:0,spec={})
                screen.assert_not_called();self.assertTrue((Path(name)/'native_policy/before.json').exists())

    def test_dynamo_restored_flag_preserves_effective_batch_invariant_policy(self):
        rows=workers()
        for row in rows:row['compiler_policy']['deterministic']=False
        policy.verify_policy(rows)
        rows[-1]['compiler_policy']['batch_invariant']=False
        with self.assertRaises(ValueError):policy.verify_policy(rows)

    def test_both_worker_observations_surround_unmodified_prefix(self):
        calls=[]
        def observe(*args):calls.append('observe');return dict(results=workers())
        def prefix(*args,**kwargs):calls.append('prefix');(args[2]/'prefix_replay').mkdir();return dict(completed=True,promoted=False)
        with tempfile.TemporaryDirectory() as name,patch.object(policy,'post',observe),patch.object(policy.replay,'screen',prefix),patch.object(policy.replay.diagnostic.canary.target.partition,'verify_placement'):
            result=policy.screen([],dict(port=0),Path(name),None,clock=lambda:0,spec=dict(pp_layer_partition=[]))
            self.assertEqual(calls,['observe','prefix','observe']);self.assertTrue(result['native_compiler_policy_verified_on_all_workers'])
            self.assertEqual(json.loads((Path(name)/'summary.json').read_text()),result)


if __name__=='__main__':unittest.main()
