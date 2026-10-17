import ast,unittest
from dataclasses import replace
from pathlib import Path
from inventory import audit
from materialized import Point,prepare_points
class Tests(unittest.TestCase):
 def test_eight_original_wrappers_24_exact_materialized_sites(self):
  rows=audit();self.assertEqual(len(rows),8);self.assertEqual(sum(len(r['points']) for r in rows),24)
  for row in rows:
   module,receipt=prepare_points(Path(row['path']).read_text(),row['sha256'],[Point(**{**p,'shape':tuple(p['shape']),'stride':tuple(p['stride'])}) for p in row['points']])
   self.assertTrue(receipt['native_AST_unchanged_after_removing_observation_calls'])
   for n in ast.walk(module):
    for _,value in ast.iter_fields(n):
     if isinstance(value,list):
      for i,child in enumerate(value):
       if isinstance(child,ast.Expr) and isinstance(child.value,ast.Call) and ast.unparse(child.value.func)=='__passive_boundary_copy__':
        self.assertIsInstance(value[i-1],ast.Expr);self.assertIsInstance(value[i-1].value,ast.Call)
 def test_alias_and_changed_native_launch_rejected(self):
  row=audit()[0];source=Path(row['path']).read_text();p=Point(**row['points'][0])
  for bad in (replace(p,buffer='buf8'),replace(p,launch=p.launch+' '),replace(p,dtype='torch.float32')):
   with self.assertRaises(ValueError):prepare_points(source,row['sha256'],[bad])
if __name__=='__main__':unittest.main()
