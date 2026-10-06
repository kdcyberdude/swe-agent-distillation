"""Evaluate actual generated admission fields consumed by the frozen builder."""
import ast
import copy
import tempfile
import unittest
from unittest.mock import patch
import grpo_workstation_lab.tests.test_native_CURRENT_shared_MLP_stream_parent_v1 as fixture
import launch_native_CURRENT_shared_MLP_stream_cycle_parent_v2 as parent


class CPU(fixture.CPU):
    def setUp(self):
        self.binding=patch.object(fixture,'parent',parent); self.binding.start()

    def tearDown(self): self.binding.stop()

    def test_actual_generated_builder_admission_dictionary(self):
        call=next(node for node in ast.walk(parent._execution) if isinstance(node,ast.Call)
            and ast.unparse(node.func)=='p.create' and len(node.args)==2
            and ast.unparse(node.args[0])=="artifact / 'parent_admission_v1.json'")
        artifact=parent.G/'experiments/RESUMNATIVEK6UPDATECURRENTFAST1'
        manifest={'source_sha256':{'truthful_frozen_provider':'source'}}
        row=eval(compile(ast.fix_missing_locations(ast.Expression(copy.deepcopy(call.args[1]))),parent.__file__,'eval'),
            {'artifact':artifact,'manifest':manifest,'p':type('P',(),{'sha':staticmethod(lambda path:'0'*64)}),
             'CAPACITY':parent.CAPACITY,'link':lambda path:{'path':str(path),'sha256':'0'*64}})
        self.assertTrue(row['root_authorized_once'])
        self.assertFalse(row['production_admission']); self.assertFalse(row['input_consumption'])
        self.assertEqual(row['source_sha256'],manifest['source_sha256'])
        self.assertEqual(row['optimizer_steps_authorized'],1)
        self.assertTrue(row['whole_group_native_current_strict_passed'])
        original=copy.deepcopy(call.args[1])
        removed={}
        for index in reversed(range(len(original.keys))):
            if original.keys[index].value in ('production_admission','input_consumption','source_sha256'):
                removed[original.keys.pop(index).value]=original.values.pop(index)
        old=next(node.args[1] for node in ast.walk(parent.previous._execute_tree) if isinstance(node,ast.Call)
            and ast.unparse(node.func)=='p.create' and len(node.args)==2
            and ast.unparse(node.args[0])=="artifact / 'parent_admission_v1.json'")
        self.assertEqual(ast.dump(original,include_attributes=False),ast.dump(old,include_attributes=False))
        self.assertEqual(len(removed),3)

    def test_preclip_create_only_before_actual_launch_boundary(self):
        body=parent._execution.body[0].body
        index=next(i for i,node in enumerate(body) if isinstance(node,ast.Expr)
            and ast.unparse(node).startswith("(artifact / manifest['controlled_arm'] / 'preclip').mkdir"))
        launch=next(i for i,node in enumerate(body) if isinstance(node,ast.Assign)
            and ast.unparse(node.value).startswith('c.launch_owned'))
        self.assertLess(index,launch)
        with tempfile.TemporaryDirectory() as directory:
            artifact=parent.Path(directory)
            block=ast.Module(body=[copy.deepcopy(body[index])],type_ignores=[])
            code=compile(ast.fix_missing_locations(block),parent.__file__,'exec')
            namespace={'artifact':artifact,'manifest':{'controlled_arm':'candidate'}}
            exec(code,namespace)
            self.assertTrue((artifact/'candidate'/'preclip').is_dir())
            with self.assertRaises(FileExistsError): exec(code,namespace)


if __name__=='__main__': unittest.main()
