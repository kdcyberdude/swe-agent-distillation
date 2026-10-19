"""Explicit synthetic metric fixtures only; no real MTP work claim."""
import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from mtp_metrics import validate_snapshots
sys.path.insert(0,str(Path(__file__).parents[1]/'native_capture_closed_audit_v20'))
from audit import mtp

def metrics(drafts=10,tokens=40,accepted=24,positions=(10,8,4,2)):
 names=('num_drafts','num_draft_tokens','num_accepted_tokens')
 rows=[{'name':'vllm:spec_decode_'+n,'labels':{'engine':'0'},'value':v} for n,v in zip(names,(drafts,tokens,accepted))]
 rows.append({'name':'vllm:spec_decode_num_accepted_tokens_per_pos','labels':{'engine':'0'},'values':list(positions)})
 return rows
class Tests(unittest.TestCase):
 def test_valid_four_positions_matches_independent_auditor(self):
  before=metrics(0,0,0,(0,0,0,0));after=metrics()
  self.assertEqual(validate_snapshots(before,after),mtp(before,after))
 def test_resets_missing_position_and_inconsistent_acceptance(self):
  for before,after in [(metrics(),metrics(1,4,0,(0,0,0,0))),(metrics(0,0,0,(0,0,0,0)),metrics(10,40,24,(10,8,6))),(metrics(0,0,0,(0,0,0,0)),metrics(10,40,25))]:
   with self.subTest(after=after):
    with self.assertRaises(ValueError):validate_snapshots(before,after)
    with self.assertRaises(ValueError):mtp(before,after)
 def test_bool_nan_or_duplicate_labels(self):
  for bad in (True,float('nan'),-1):
   rows=metrics();rows[0]['value']=bad
   with self.assertRaises(ValueError):validate_snapshots([],rows)
  rows=metrics();rows.append(copy.deepcopy(rows[0]))
  with self.assertRaises(ValueError):validate_snapshots([],rows)
if __name__=='__main__':unittest.main()
