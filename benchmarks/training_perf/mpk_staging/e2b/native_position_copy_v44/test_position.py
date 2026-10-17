"""Keep native wrapper code unchanged and count only334 actual useful positions."""
import ast
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent


class Tests(unittest.TestCase):
    def test_observer_diff_is_only_replacing_five_copy_operations(self):
        old=ast.parse((HERE.parent/'native_private_pool_v43/observer.py').read_text())
        new=ast.parse((HERE/'observer.py').read_text())
        def method(tree):return next(n for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='Capture' for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='copy')
        before=method(old);after=method(new)
        start=next(i for i,n in enumerate(before.body) if ast.unparse(n)=="row['value'].copy_(source)")
        end=next(i for i,n in enumerate(before.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='key')
        original=before.body[start:end]
        start_new=next(i for i,n in enumerate(after.body) if isinstance(n,ast.ImportFrom) and n.module=='capture_copy')
        self.assertEqual(ast.unparse(after.body[start_new+1]),'copy_boundary(source, row, positions, self.epoch)')
        after.body[start_new:start_new+2]=original
        self.assertEqual(ast.dump(old),ast.dump(new))

    def test_actual_device_branch_accepts_only_epoch1_positions112_through445(self):
        tree=ast.parse((HERE/'capture_copy.py').read_text())
        kernel=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='copy_kernel')
        branch=next(n for n in kernel.body if isinstance(n,ast.If))
        condition=compile(ast.Expression(branch.test),'actual_device_copy_predicate','eval')
        for epoch in (0,1,2):
            observed=[position for position in range(0,448) if eval(condition,{},dict(epoch=epoch,position=position))]
            self.assertEqual(observed,list(range(112,446)) if epoch==1 else [])
        names=[ast.unparse(n.func) for n in ast.walk(kernel) if isinstance(n,ast.Call)]
        self.assertEqual(names.count('tl.store'),4)
        self.assertNotIn('tl.atomic_add',names)
        self.assertFalse(any(isinstance(n,ast.Attribute) and n.attr in ('to','exp','tanh') for n in ast.walk(kernel)))


if __name__=='__main__':unittest.main()
