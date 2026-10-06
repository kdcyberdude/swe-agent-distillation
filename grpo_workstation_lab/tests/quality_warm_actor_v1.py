"""Focused warmowner/namespace/queue/capture checks; no service or GPU action."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path[:0]=[str(G/'orchestration'),str(G/'adapters')]
import quality_warm_actor_parent_v1 as root
import quality_warm_capture_v1 as capture
import quality_warm_sync_v1 as sync

class Focused(unittest.TestCase):
    def test_fresh_actual_manifests(self):
        for stage,ident,timeout in [('sync','QUALITYWARMACTORSYNC1',600),('quality','QUALITYWARMACTORPILOT1',3900)]:
            c,m,pins,entries=root.build(stage)
            self.assertEqual(m['id'],ident);self.assertEqual(m['unit'],'grpo-lab-'+ident.lower()+'.service')
            self.assertEqual(m['command'][-1],str(G/'experiments'/ident/'manifest.json'))
            self.assertEqual(m['resource_request']['artifact_root'],str(G/'experiments'/ident))
            self.assertEqual(m['resource_request']['timeout_seconds'],timeout)
            self.assertEqual(m['resource_request']['uses_live_service'],'grpo-lab-long32ksummaryactor1.service')
            self.assertEqual(m['resource_request']['timeout_stop_seconds'],90)
            self.assertFalse(m['optimizer_admission']);self.assertFalse(m['canonical_matched_policy_qualified'])
    def test_prespecified_fourqueue(self):
        _,m,_,_=root.build('quality');rows=m['quality_commands']
        self.assertEqual([(x['task_number'],x['arm'],x['seed']) for x in rows],[(1,'base',2026100200),(1,'candidate',2026100200),(78,'candidate',2026100201),(78,'base',2026100201)])
        self.assertEqual(m['episode_timeout_seconds'],900);self.assertEqual(m['cleanup_timeout_seconds'],60)
        for ordinal,row in enumerate(rows):
            args=row['argv'];self.assertEqual(args[args.index('--max-steps')+1],'24')
            self.assertEqual(args[args.index('--context')+1],'32768')
            self.assertEqual(args[args.index('--base-url')+1],'http://127.0.0.1:8028/v1')
            self.assertEqual(Path(args[args.index('--output-dir')+1]).name,f'attempt_{ordinal:02d}_seed_{row["seed"]}')
            if row['arm']=='candidate':self.assertEqual(args[args.index('--policy-checkpoint')+1],root.EXPORT_SHA)
    def test_capture_endpoint_and_policy(self):
        _,m,_,_=root.build('quality')
        for row in m['quality_commands']:
            with patch.dict(os.environ,row['required_environment']):capture.bind(row['argv'])
        self.assertEqual(capture.frozen.capture2.EXPECTED_SERVICE_URL,'http://127.0.0.1:8028/v1')
        row=m['quality_commands'][0];bad=list(row['argv']);bad[bad.index('--base-url')+1]='http://127.0.0.1:8023/v1'
        with patch.dict(os.environ,row['required_environment']),self.assertRaises(ValueError):capture.bind(bad)
    def test_runtime_bound_and_exactowner(self):
        self.assertEqual(root.duration_seconds('2h'),7200);self.assertEqual(root.duration_seconds('1h 5min 1s'),3901)
        with self.assertRaises(RuntimeError):root.duration_seconds('infinity')
        owner={'unit':'grpo-lab-long32ksummaryactor1.service','main_pid':123,'invocation_id':'inv','control_group':'cg'}
        raw='ActiveState=active\nMainPID=123\nInvocationID=inv\nControlGroup=cg\nRuntimeMaxUSec=2h\nActiveEnterTimestampMonotonic=8000000000\n'
        with patch.object(root.subprocess,'check_output',return_value=raw),patch.object(root.time,'monotonic',return_value=10000):
            proof=root.runtime_remaining(owner);self.assertEqual(proof['remaining_seconds'],5200);self.assertEqual(proof['required_remaining_seconds'],4080)
        with patch.object(root.subprocess,'check_output',return_value=raw.replace('MainPID=123','MainPID=124')):
            with self.assertRaises(RuntimeError):root.runtime_remaining(owner)
    def test_neutral_primitive_namespace_only(self):
        self.assertEqual(sync._native_join.__code__,sync.frozen.join.__code__)
        self.assertIs(sync._native_join.__globals__['actor'],root.actors.actor)
        self.assertEqual(sync.run.__code__.co_code,sync.frozen.run.__code__.co_code)
        self.assertEqual(sync.run.__code__.co_consts,tuple('QUALITYWARMACTORSYNC1' if v=='POSTUPDATESYNCPROBE27V1' else 'http://127.0.0.1:8028/v1' if v=='http://127.0.0.1:8026/v1' else v for v in sync.frozen.run.__code__.co_consts))
    def test_exact_recorded_abort_gate(self):
        pins={}
        with patch.object(root.p.Ops,'show',return_value={'ActiveState':'inactive','MainPID':'0'}):
            root.episode2_terminal(pins)
        self.assertEqual(len(pins),3)
        self.assertEqual(pins['grpo_workstation_lab/experiments/LONG32KSUMMARYEPISODE2/parent_root_cause_abort_and_terminal_cleanup_v1.json'],
            'cf30d1c1fdef43246cc5abf798a5a308264a9cec753bebc767e32dbdb6f35f89')
        with patch.object(root.p.Ops,'show',return_value={'ActiveState':'active','MainPID':'511588'}):
            with self.assertRaises(RuntimeError):root.episode2_terminal({})

if __name__=='__main__':unittest.main()
