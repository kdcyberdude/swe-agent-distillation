"""Independent CPU source/negative-case review; fixtures are not runtime proofs."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB/'tests'),str(LAB/'adapters'),str(LAB/'orchestration')]
import torch
import test_PP1_three_actor_K6_v1 as author

V6,V5,V4 = author.learner,author.single,author.original
C,M = author.compatibility,author.multi
PACKET_SHA = 'ec12b347d08db3b9b7391ec87240f9958cd324829957aa0d4aab4c0f62dbcf4c'


class PeerReview(unittest.TestCase):
    def setUp(self):
        self.fixture=author.ThreeActorCPU('test_bundle_rejects_owner_epoch_policy_and_assignment_substitution')
        self.fixture.setUp();self.addCleanup(self.fixture.tearDown)

    def test_exact_sealed_source_map_core_globals_and_effective_entry_runner_pointers(self):
        self.assertIsNotNone(PACKET_SHA)
        self.assertEqual(hashlib.sha256(V6.SOURCE_RECORD.read_bytes()).hexdigest(),PACKET_SHA)
        packet=json.loads(V6.SOURCE_RECORD.read_text())
        for relative,digest in packet['source_sha256'].items():
            self.assertEqual(hashlib.sha256((LAB.parent/relative).read_bytes()).hexdigest(),digest,relative)
        for name in ('_update','paper_segment_loss','native_surrogate_value','backward_segment','guarded_optimizer_step',
                     'save_adapter','restore_resume','save_rank_state','audit_rollout_parity','independent_head_values','update'):
            self.assertIs(getattr(V6,name).__code__,getattr(V5,name).__code__,name)
            self.assertIs(getattr(V6,name).__globals__,V6.__dict__,name)
        for module,name in ((author.producer,'prepare'),(author.capture,'main'),(author.entry,'main'),
                            (author.entry,'_original_run_attempt'),(author.entry,'_original_agent_case'),
                            (author.update,'_cpu_ready_v4'),(author.parallel,'launch')):
            self.assertIs(getattr(module,name).__globals__,module.__dict__,(module.__name__,name))
        self.assertIs(author.producer.learner,V6)
        self.assertIs(author.parallel.parent.lease,author.lease)
        self.assertIs(author.parallel.parent.launch_owned.__globals__,author.parallel.parent.__dict__)

    def test_every_original_contract_field_and_unknown_drift_are_refused(self):
        for previous in (V4,V5):
            C.contract_delta(previous.CONTRACT,V6.CONTRACT)
            for key in V6.CONTRACT:
                with self.subTest(previous=previous.CONTRACT['kind'],field=key),self.assertRaises(ValueError):
                    C.contract_delta(previous.CONTRACT,{**V6.CONTRACT,key:{'peer_unexpected':True}})
            with self.assertRaises(ValueError):C.contract_delta(previous.CONTRACT,{**V6.CONTRACT,'unknown_checkpoint_drift':True})

    def test_mean_and_max_strict_gates_independently_reject_all_original_actions(self):
        group,proof,path=self.fixture.multi_proof()
        with patch.object(author.pp1,'verify_call',side_effect=self.fixture.verified):V6.verify_native_values(path)
        self.assertEqual(len(V6._NATIVE_VALUES),group['total_raw_agent_calls'])
        self.assertEqual(sum(map(len,V6._NATIVE_VALUES.values())),group['total_raw_agent_actions'])
        self.assertTrue(any(episode['reward']==0 for episode in group['episodes']))
        schedule=[(rollout,segment,0.,True) for rollout in self.fixture.rollouts for segment in rollout.segments]
        baseline=copy.deepcopy(V6._NATIVE_VALUES)
        for label in ('mean_only','max_only'):
            values=copy.deepcopy(baseline)
            if label=='mean_only':values={key:[value+.03 for value in row] for key,row in values.items()}
            else:values[next(iter(values))][0]+=.2
            errors=[]
            for rollout in self.fixture.rollouts:
                for index,segment in enumerate(rollout.segments):
                    behavior=[value for value,active in zip(segment.old_logprobs,segment.action_mask) if active]
                    errors.extend(abs(left-right) for left,right in zip(values[(rollout.rollout_id,index)],behavior,strict=True))
            mean,maximum=sum(errors)/len(errors),max(errors)
            if label=='mean_only':self.assertGreater(mean,.02);self.assertLess(maximum,.1)
            else:self.assertLess(mean,.02);self.assertGreater(maximum,.1)
            V6._NATIVE_VALUES=values;V6._AUDIT_DIRECTORY=self.fixture.directory/('peer-'+label)
            with patch.object(V6.old.resum,'adapter_state',side_effect=self.fixture.state),self.assertRaisesRegex(RuntimeError,'policy parity failed'):
                V6.audit_rollout_parity(self.fixture.policy,schedule,'cpu')
        V6._NATIVE_VALUES=baseline

    def test_six_iterations_36_unique_prescribed_seeds_three_original_queue_assignments(self):
        plan=json.loads(author.collector.PLAN.read_text())
        first=plan['first_training_iteration']['seeds']
        self.assertEqual(first,list(range(2026100480,2026100486)))
        all_seeds=list(first);bundle=author.fixture_bundle()
        for iteration in range(2,7):
            seed_base=2026100470+10*iteration
            args=SimpleNamespace(id='CPUPEER3K6ITER'+str(iteration),iteration=iteration,task='fastapi_14301',
                seed_base=seed_base,parallel_attempts=3,episode_seconds=3000,model_receipt=author.gate.MODEL_RECEIPT,
                first_cycle=None,launch_review=None,learner_review=None,single_launch_review=None)
            manifest=author.collector.build(args,bundle)
            seeds=[row['seed'] for row in manifest['episodes']]
            self.assertEqual(seeds,list(range(seed_base,seed_base+6)));all_seeds.extend(seeds)
            self.assertEqual(manifest['actor_queues'],[[0,3],[1,4],[2,5]])
            self.assertEqual(manifest['command'][3],str(author.collector.ENTRY))
            for row in manifest['episodes']:
                self.assertEqual(row['argv'][1],str(author.collector.RUNNER))
                binding=M.attempt_binding(bundle,row['attempt_index'])
                self.assertEqual(row['argv'][row['argv'].index('--base-url')+1],binding['acting']['base_url'])
            with self.assertRaises(ValueError):author.collector.build(SimpleNamespace(**{**vars(args),'seed_base':seed_base+1}),bundle)
        self.assertEqual(len(all_seeds),36);self.assertEqual(len(set(all_seeds)),36)

    def test_owner_epoch_policy_percase_order_missing_failed_rollout_and_response_ID_substitution(self):
        group,proof,path=self.fixture.multi_proof()
        case,item=group['all_agent_cases'][0],proof['cases'][0]
        M.case_binding(group,proof['actor_binding_bundle'],case,item)
        for mutate in (lambda x:x.update(acting_binding_sha256='0'*64),lambda x:x.update(acting_actor_index=1)):
            changed=copy.deepcopy(item);mutate(changed)
            with self.assertRaises(ValueError):M.case_binding(group,proof['actor_binding_bundle'],case,changed)
        for mutate in (lambda p:p['cases'].reverse(),lambda p:p['cases'].pop(),
            lambda p:p['actor_binding_bundle']['actors'][1]['acting']['original_service_owner'].update(main_start_ticks=99)):
            changed=copy.deepcopy(proof);mutate(changed);path.write_text(json.dumps(changed))
            with patch.object(author.pp1,'verify_call',side_effect=self.fixture.verified),self.assertRaises(ValueError):V6.verify_native_values(path)
        path.write_text(json.dumps(proof))
        with patch.object(author.pp1,'verify_call',side_effect=lambda *args:{**self.fixture.verified(*args),'response_id':'duplicate-original-response'}),self.assertRaises(ValueError):
            V6.verify_native_values(path)
        changed=copy.deepcopy(group);changed['episodes'].pop(next(i for i,row in enumerate(changed['episodes']) if row['reward']==0))
        with self.assertRaises(ValueError):M.validate_group_bundle(changed,changed['actor_binding_bundle'])

    def test_actual_effective_resource_predicates_refuse_RAM221_CPU49_Docker4(self):
        comparisons=[node for node in ast.walk(author.parallel._tree) if isinstance(node,ast.Compare)]
        selected={}
        for node in comparisons:
            value=ast.unparse(node)
            if value.startswith('ram + add_ram <='):selected['RAM']=node
            elif value.startswith('cpu + sum('):selected['CPU']=node
            elif value.startswith('docker + sum('):selected['Docker']=node
        self.assertEqual(set(selected),{'RAM','CPU','Docker'})
        namespace={'mem':{'MemTotal':256},'os':SimpleNamespace(cpu_count=lambda:48),'ram':0,'cpu':0,'docker':0,
                   'manifests':[{'resource_request':{'cpu_threads':48,'docker_slots':3}}],'add_ram':220}
        for label,node in selected.items():
            expression=compile(ast.Expression(node),'<actual-source-resource-gate>','eval')
            self.assertTrue(eval(expression,namespace),label)
            changed=copy.deepcopy(namespace)
            if label=='RAM':changed['add_ram']=221
            elif label=='CPU':changed['manifests'][0]['resource_request']['cpu_threads']=49
            else:changed['manifests'][0]['resource_request']['docker_slots']=4
            self.assertFalse(eval(expression,changed),label)

    def test_real_CPU_six_state_V5_checkpoint_refuses_missing_rank5_without_extra_step(self):
        policy=torch.nn.Module()
        for name in ('q_proj','v_proj'):
            projection=torch.nn.Module()
            projection.lora_A=torch.nn.Linear(2,32,bias=False,dtype=torch.bfloat16)
            projection.lora_B=torch.nn.Linear(32,2,bias=False,dtype=torch.bfloat16)
            policy.add_module(name,projection)
        optimizer=torch.optim.AdamW(policy.parameters(),lr=1e-5)
        sum(parameter.float().square().sum() for parameter in policy.parameters()).backward();optimizer.step()
        output=self.fixture.directory/'peer-real-V5-export'
        V5.configure_policy_factory(V6.CONTRACT['policy_factory'])
        adapter_sha=V5.save_adapter(policy,output,V5.BASE)
        states={str(rank):V5.save_rank_state(optimizer,output,rank,'cpu') for rank in range(6)}
        group,proof,native=self.fixture.proof();proof['density_basis']=V6.HEAD_MODE
        native.write_text(json.dumps(proof))
        metadata={'contract':V5.CONTRACT,'base_sha256':'a'*64,'policy_version':'iteration-1','adapter_sha256':adapter_sha,
            'applied_prepared_sha256':[V6.old.file_sha256(self.fixture.path)],'updates_completed':1,
            'source_sha256':json.loads(V5.SOURCE_RECORD.read_text())['source_sha256'],'rank_state_sha256':states,
            'runtime_contract':{**V5.CONTRACT,'policy_version':'base','next_policy_version':'iteration-1',
                'prepared_sha256':V6.old.file_sha256(self.fixture.path),'native_current_values_path':str(native),
                'native_current_values_sha256':V6.old.file_sha256(native),
                'acting_calls':group['total_raw_agent_calls'],'action_tokens':group['total_raw_agent_actions']}}
        (output/'training_state.json').write_text(json.dumps(metadata))
        fixture_source=self.fixture.directory/'peer-CPU-only-source.json'
        fixture_source.write_text(json.dumps({'kind':'PP1_three_actor_K6_v1_CPU_candidate','CPU_checks_status':'pass',
            'CUDA_initialized':False,'source_sha256':{str(Path(V6.__file__).relative_to(V6.ROOT)):V6.old.file_sha256(Path(V6.__file__))}}))
        with patch.object(V6,'SOURCE_RECORD',fixture_source):
            receipt=C.make_compatibility(output,fixture_source)
            self.assertEqual(set(receipt['rank_state_sha256']),set(map(str,range(6))))
            self.assertEqual(receipt['optimizer_steps'],0)
            rank5=output/'rng-rank5.pt';rank5.unlink()
            with self.assertRaises((FileNotFoundError,ValueError)):
                C.make_compatibility(output,fixture_source)
        self.assertTrue(all(int(state['step'])==1 for state in optimizer.state.values()))


if __name__=='__main__':unittest.main()
