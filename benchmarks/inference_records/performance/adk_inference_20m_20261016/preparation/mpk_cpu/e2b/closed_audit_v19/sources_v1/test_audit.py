"""Synthetic unit fixtures only, never actual GPU evidence."""
import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import audit
class Tests(unittest.TestCase):
    def rows(self):return {name:{'module':name,'kind':kind,'dispatch':sorted(dispatches)[0],'completed_native_invocations':335,'actual_epoch':1,'actual_position':445} for name,(kind,dispatches) in audit.expected().items()}
    def test_exact8(self):self.assertEqual(audit.validate_observer(self.rows(),112)['records'],8)
    def test_missing_extra_kind_module_dispatch(self):
        for mode in ('missing','extra','kind','module','dispatch'):
            rows=self.rows();key=next(iter(rows))
            if mode=='missing':del rows[key]
            elif mode=='extra':rows['unrecognized']=dict(rows[key])
            else:rows[key][mode]='wrong'
            with self.assertRaises(ValueError):audit.validate_observer(rows,112)
    def test_stale_epoch_count_position_bool(self):
        for field,value in (('actual_epoch',0),('actual_epoch',True),('actual_epoch',2),('completed_native_invocations',334),('completed_native_invocations',335.),('actual_position',444),('actual_position',445.)):
            rows=self.rows();rows[next(iter(rows))][field]=value
            with self.assertRaises(ValueError):audit.validate_observer(rows,112)
    def test_durable_hash_and_actual_prompt_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);prompt=[5]*112;row={'call':4,'dataset':'gsm8k','index':85,'actual_prompt_token_ids':prompt,'token_ids':[3]*335};others=[{'call':1,'dataset':'gsm8k','index':i} for i in range(8)]
            (root/'native_controls.jsonl').write_text('\n'.join(json.dumps(r) for r in [*others,row])+'\n');provenance=root/'native_observer_provenance.json';provenance.write_text(json.dumps(self.rows()));public=root/'public.json';public.write_text(json.dumps({'requests':[{'dataset':'gsm8k','index':85,'prompt_token_ids':prompt}]}));spec={'input_path':str(public),'source_sha256':{str(public):audit.sha(public)}};result={'evidence_sha256':{}}
            self.assertEqual(audit.observer_artifacts(root,spec,result)['actual_position'],445);self.assertEqual(result['evidence_sha256'][str(provenance)],audit.sha(provenance))
            public.write_text('{}')
            with self.assertRaises(ValueError):audit.observer_artifacts(root,spec,result)
    def test_unclosed_parent_before_worker_read(self):
        with tempfile.TemporaryDirectory() as directory:
            receipt=Path(directory)/'receipt.json';receipt.write_text('{}')
            with self.assertRaisesRegex(ValueError,'not closed'):audit.closed_audit('NO_WORKER','NO_SPEC','none',receipt)
    def test_failed_parent_partial_checks_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);spec=root/'spec.json';spec.write_text(json.dumps({'queue_label':'fixture','output_dir':str(root)}));receipt=root/'receipt.json';receipt.write_text(json.dumps({'finished_utc':'closed','label':'fixture'}));base={'checks':{'terminal_success':{'passed':False,'error':'timeout'},'per_operation_numerical':{'passed':False,'error':'partial'}},'evidence_sha256':{},'limitations':[]}
            with patch.object(audit,'base_module',return_value=SimpleNamespace(closed_audit=lambda *args:copy.deepcopy(base))):result=audit.closed_audit(root/'generation',spec,audit.sha(spec),receipt)
            self.assertFalse(result['short_model_milestone_passed']);self.assertIn('per_operation_numerical',result['checks']);self.assertFalse(result['checks']['observer_provenance']['passed'])
if __name__=='__main__':unittest.main()
