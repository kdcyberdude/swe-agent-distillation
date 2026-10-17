"""Synthetic stdlib checks only, not model evidence."""
import tempfile,unittest
from pathlib import Path
import audit
class Checks(unittest.TestCase):
 def test_original_grader(self):
  fn,path=audit.numeric_grader();self.assertEqual(str(fn('reason\n#### 1,234.5')),'1234.5');self.assertIsNone(fn('no final marker'))
 def test_graph_operation_count_is_AST_not_comment_count(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'graph.py';p.write_text('# copy_ copy_\ndef f(x,y):\n x.copy_(y)\n y.fill_(1)\n y.add_(1)\n');r=audit.graph_ops(p);self.assertEqual((r['copy_calls'],r['fill_calls'],r['add_mutations']),(1,1,1))
if __name__=='__main__':unittest.main()
