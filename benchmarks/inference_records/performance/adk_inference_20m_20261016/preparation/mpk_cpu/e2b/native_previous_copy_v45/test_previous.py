"""Retain actual previous334/445 and current335/446 records without relabeling."""
import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import observer
import audit

HERE=Path(__file__).resolve().parent


class Scalar:
    def __init__(self,value):self.value=value
    def item(self):return self.value
    def cpu(self):return self.value


def capture():
    result=observer.Capture.__new__(observer.Capture);result.armed=True;result.bindings={};result.rows={}
    for layer in (0,15):
        for kind in ('norm_output','gate_output','gelu_output'):
            result.rows[layer,kind]=dict(value=Scalar('extra446'),count=Scalar(335),epoch=Scalar(1),position=Scalar(446),
                captured=True,armed_host_calls=0,previous=dict(value=Scalar('native445'),count=Scalar(334),epoch=Scalar(1),position=Scalar(445)))
    return result


class Tests(unittest.TestCase):
    def test_only_declared_capacity_delta_is_allowed_in_runtime_settings(self):
        old=dict(parallel_config=dict(worker_cls='Worker'),cache_config=dict(num_gpu_blocks=20000,block_size=16,gpu_memory_utilization=.8),torch=dict(precision='highest'))
        current=dict(parallel_config=dict(worker_cls='NativeBoundaryWorker'),cache_config=dict(num_gpu_blocks=19000,block_size=16,gpu_memory_utilization=.8),torch=dict(precision='highest'))
        result=audit.validate_settings(current,old)
        self.assertEqual((result['actual_blocks'],result['reference_blocks']),(19000,20000))
        self.assertEqual(current['cache_config']['num_gpu_blocks'],19000)
        for section,key,value in (('cache_config','num_gpu_blocks',12000),('cache_config','gpu_memory_utilization',.79),('torch','precision','high')):
            changed={name:dict(values) for name,values in current.items()};changed[section][key]=value
            with self.subTest(section=section,key=key),self.assertRaises(ValueError):audit.validate_settings(changed,old)

    def fake_torch(self):
        return SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda:SimpleNamespace(synchronize=lambda:None)),
            isfinite=lambda value:SimpleNamespace(all=lambda:Scalar(True)))

    def test_take_exports_real_previous_metadata_and_preserves_extra_observation(self):
        with patch.dict(sys.modules,torch=self.fake_torch()):values,bindings=capture().take(445,334)
        self.assertEqual(len(values),6)
        for row in values.values():
            self.assertEqual((row['value'],row['count'],row['epoch'],row['position']),('native445',334,1,445))
            self.assertEqual((row['observed_count'],row['observed_position']),(335,446))

    def test_wrong_previous_or_current_metadata_cannot_pass_original334_gate(self):
        for side,key,value in (('previous','count',333),('previous','count',335),('previous','epoch',0),('previous','position',444),('previous','position',446),('current','count',334),('current','count',336),('current','epoch',0),('current','position',445),('current','position',447)):
            c=capture();row=c.rows[0,'norm_output'];selected=row['previous'] if side=='previous' else row;selected[key]=Scalar(value)
            with self.subTest(side=side,key=key,value=value),patch.dict(sys.modules,torch=self.fake_torch()),self.assertRaises(ValueError):c.take(445,334)

    def test_all_original_observation_code_except_explicit_previous_storage_and_take_is_unchanged(self):
        old=ast.parse((HERE.parent/'native_private_pool_v43/observer.py').read_text())
        new=ast.parse((HERE/'observer.py').read_text())
        class RemovePrevious(ast.NodeTransformer):
            def visit_FunctionDef(self,node):
                if node.name=='take':return None
                return self.generic_visit(node)
            def visit_keyword(self,node):
                if node.arg=='previous':return None
                return self.generic_visit(node)
            def visit_For(self,node):
                if ast.unparse(node.target)=='field':
                    if ast.unparse(node.iter)!="('value', 'count', 'epoch', 'position')":raise AssertionError('Unexpected previous copy')
                    if ast.unparse(node.body[0])!="row['previous'][field].copy_(row[field])":raise AssertionError('Previous must retain actual current bytes')
                    return None
                return self.generic_visit(node)
            def visit_Expr(self,node):
                if "row['previous']" in ast.unparse(node):return None
                return self.generic_visit(node)
        old=RemovePrevious().visit(old);new=RemovePrevious().visit(new)
        self.assertEqual(ast.dump(old),ast.dump(new))


if __name__=='__main__':unittest.main()
