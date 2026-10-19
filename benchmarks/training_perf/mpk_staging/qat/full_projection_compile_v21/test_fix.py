import ast,hashlib,unittest
from pathlib import Path
from fix import BASE,REL,BEFORE,AFTER,fix,NATIVE
class ExactNativeMetadataFix(unittest.TestCase):
    def test_actual_header_and_unchanged_native_epilogue_body(self):
        old=(BASE/REL).read_text();new=fix(old)
        self.assertEqual(new.replace(AFTER,BEFORE),old)
        begin=old.index('  auto write_result =');self.assertEqual(old[begin:],new[new.index('  auto write_result ='):])
        self.assertIn('static constexpr auto b_type = vllm::ScalarType::from_id(b_type_id);',NATIVE.read_text())
        self.assertIn('static constexpr auto s_type = vllm::ScalarType::from_id(s_type_id);',NATIVE.read_text())
    def test_actual_fix_AST_has_single_surgical_replacement(self):
        tree=ast.parse((Path(__file__).parent/'fix.py').read_text());f=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='fix')
        returned=f.body[-1].value;self.assertIsInstance(returned,ast.Call);self.assertEqual(returned.func.attr,'replace')
        self.assertEqual([x.id for x in returned.args],['BEFORE','AFTER'])
        self.assertNotIn('__float',AFTER);self.assertNotIn('float2num',AFTER)
    def test_changed_original_declaration_rejected(self):
        with self.assertRaises(ValueError):fix((BASE/REL).read_text().replace(BEFORE,'',1))
if __name__=='__main__':unittest.main()
