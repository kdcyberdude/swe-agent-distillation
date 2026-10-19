"""Synthetic auditor unit fixtures only; actual MPK graph remains pending."""
import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.parent))
from plan import prepare
from audit import audit
INVALID=2**63-2
def fixture():
    p=prepare(5376,21504,170,101376,symbolic=True);cap=1024;tasks=[]
    def d(name,shape,stride,offset=0):return dict(base_ptr=name,dims=shape,strides=stride,offset=offset)
    def task(ty,inputs,outputs):tasks.append(dict(task_type=ty,inputs=inputs,outputs=outputs,trigger_event=len(tasks),dependent_event=len(tasks)-1 if tasks else INVALID,task_offset=0,request_id=0,kv_idx=0,merge_task_offset=0))
    for t in p['tasks']:
        task(133,[d('qat_A',[1,21504],[21504,1]),d('qat_B_original_repacked',[1344,10752],[10752,1]),d('qat_scales_original_permuted',[672,5376],[5376,1]),d('qat_output',[1,5376],[5376,1])],[d('qat_partials',[1,cap],[cap,1],r*cap*4) for r in t['output_rows']])
    for col,begin in enumerate(p['tile_row_offsets']):
        end=p['tile_row_offsets'][col+1] if col+1<84 else p['partials']['shape'][0]
        task(132,[d('qat_partials',[end-begin,cap],[cap,1],begin*cap*4)],[d('qat_reduced',[1,cap],[cap,1],col*cap*4)])
        task(134,[d('qat_reduced',[1,cap],[cap,1],col*cap*4)],[d('qat_output',[1,64],[5376,1],col*128)])
    events=[dict(event_type=903) for _ in tasks];events[-1]['event_type']=910
    return dict(all_tasks=tasks,all_events=events),p
class AuditorTests(unittest.TestCase):
    def test_valid_serial_dependency_fixture(self):
        g,p=fixture();self.assertTrue(audit(g,p)['passed'])
    def test_missing_native_dependency_rejected(self):
        g,p=fixture();next(t for t in g['all_tasks'] if t['task_type']==132)['dependent_event']=INVALID
        with self.assertRaisesRegex(ValueError,'producer dependency'):audit(g,p)
    def test_duplicate_row_and_wrong_BF16_stride_rejected(self):
        g,p=fixture();g['all_tasks'][1]['outputs'][0]['offset']=g['all_tasks'][0]['outputs'][0]['offset']
        with self.assertRaises(ValueError):audit(g,p)
        g,p=fixture();next(t for t in g['all_tasks'] if t['task_type']==134)['outputs'][0]['strides']=[64,1]
        with self.assertRaises(ValueError):audit(g,p)
if __name__=='__main__':unittest.main()
