"""All successful closures here are explicit synthetic CPU fixtures, never GPU evidence."""
import copy,hashlib,json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from admission import require_parent,sha
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='resident_v17_SYNTHETIC_',dir=ART)
        self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.write('source.py',{'fixture':'NOT A GPU RESULT'})
        source={str(self.root/'source.py'):sha(self.root/'source.py')}
        factory={'queue_label':'SYNTHETIC-CPU-PARENT','GPU_uuid':'SYNTHETIC','role':'e2b-fullgraph','context_length':32768,'compaction_tokens':24576,'source_sha256':source}
        self.write('factory.json',factory);self.write('numerical.json',factory)
        sources={**source,**{str(self.root/name):sha(self.root/name) for name in ('factory.json','numerical.json')}}
        parent={'schema':'e2b-onepass-admission/v1','GPU_uuid':'SYNTHETIC','queue_label':'SYNTHETIC-CPU-PARENT','bundle':str(self.root),'source_sha256':sources,'factory_spec_path':str(self.root/'factory.json'),'numerical_factory_spec_path':str(self.root/'numerical.json')}
        self.write('spec.json',parent)
        self.spec={'GPU_uuid':'SYNTHETIC','onepass_queue_receipt':str(self.root/'receipt.json'),'onepass_queue_label':parent['queue_label'],'onepass_spec_path':str(self.root/'spec.json'),'onepass_spec_sha256':sha(self.root/'spec.json'),'onepass_candidate_dir':str(self.root),'onepass_source_sha256':sources,'onepass_closed_audit':str(self.root/'audit.json')}
        command=['python3','SYNTHETIC_CPU_ONLY.py','--spec',self.spec['onepass_spec_path'],'--spec-sha256',self.spec['onepass_spec_sha256']]
        self.spec['onepass_command']=command
        receipt={'label':parent['queue_label'],'finished_utc':'SYNTHETIC-CLOSED','exit_code':0,'timed_out':False,'command':command}
        self.write('receipt.json',receipt)
        checks=('terminal_success','fresh_native335','per_operation_numerical','full35_layer_graph','numerical_chain_trace','full35_layer_first_step_trace','natural_generation')
        audit={'receipt':receipt,'short_model_milestone_passed':True,'checks':{key:{'passed':True} for key in checks},'evidence_sha256':{str(self.root/name):sha(self.root/name) for name in ('receipt.json','spec.json','factory.json','numerical.json')}}
        self.write('audit.json',audit);self.repin_audit()
    def write(self,name,row):(self.root/name).write_text(json.dumps(row,indent=2)+'\n')
    def read(self,name):return json.loads((self.root/name).read_text())
    def repin_audit(self):self.spec['onepass_closed_audit_sha256']=sha(self.root/'audit.json')
    def test_valid_SYNTHETIC_closure_only(self):self.assertTrue(require_parent(self.spec)['short_model_milestone_passed'])
    def test_unclosed_failed_timedout_bool_exit_before_audit_reads(self):
        for update in ({'finished_utc':None},{'exit_code':1},{'timed_out':True},{'exit_code':False},{'timed_out':None}):
            with self.subTest(update=update):
                receipt=self.read('receipt.json');receipt.update(update);self.write('receipt.json',receipt)
                args={**self.spec,'onepass_closed_audit':'NOT_READ'}
                with self.assertRaises(ValueError):require_parent(args)
                self.setUp()
    def test_wrong_parent_or_command(self):
        for key,value in [('label','OTHER'),('command',['wrong-command'])]:
            with self.subTest(key=key):
                receipt=self.read('receipt.json');receipt[key]=value;self.write('receipt.json',receipt)
                with self.assertRaises(ValueError):require_parent(self.spec)
                self.setUp()
    def test_wrong_audit_receipt_or_raw_bytes(self):
        audit=self.read('audit.json');audit['receipt']['label']='OTHER';self.write('audit.json',audit);self.repin_audit()
        with self.assertRaisesRegex(ValueError,'another receipt'):require_parent(self.spec)
        self.setUp();path=self.root/'receipt.json';path.write_text(path.read_text()+'\n')
        with self.assertRaisesRegex(ValueError,'raw-byte SHA'):require_parent(self.spec)
    def test_edited_audit_spec_source_and_factory(self):
        for name in ('audit.json','spec.json','source.py','factory.json'):
            with self.subTest(name=name):
                path=self.root/name;path.write_text(path.read_text()+'\n')
                with self.assertRaises(ValueError):require_parent(self.spec)
                self.setUp()
    def test_audit_spec_evidence_mismatch(self):
        audit=self.read('audit.json');audit['evidence_sha256'][self.spec['onepass_spec_path']]='0'*64
        self.write('audit.json',audit);self.repin_audit()
        with self.assertRaisesRegex(ValueError,'candidate spec differs'):require_parent(self.spec)
    def test_actual_failed_V4_rejected_without_worker_read(self):
        path=Path('benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-32k-mpk-fullgraph-screen-native030-20261017-v4/receipt.json')
        args={**self.spec,'onepass_queue_receipt':str(path),'onepass_closed_audit':'MUST_NOT_BE_READ'}
        with self.assertRaisesRegex(ValueError,'failed/timed out'):require_parent(args)
if __name__=='__main__':unittest.main()
