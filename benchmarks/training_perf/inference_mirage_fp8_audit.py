"""Fuse replay counters and exact quantized-input snapshots into Mirage output.

Only instrumentation is added. The generated matmul, scale products and FP32
accumulation statements remain unchanged. Instrumented speed needs a new gate.
"""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def instrument(source):
    tree=ast.parse(source)
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
    if len(functions)!=1 or len(functions[0].args.args)!=5:
        raise ValueError('Require one original five-pointer Mirage FP8 kernel')
    function=functions[0]
    pointers={function.args.args[1].arg:'mirage_last_a',function.args.args[3].arg:'mirage_last_scale'}
    class Pointer(ast.NodeTransformer):
        def __init__(self,old,new):self.old,self.new=old,new
        def visit_Name(self,node):
            return ast.copy_location(ast.Name(id=self.new,ctx=node.ctx),node) if node.id==self.old else node
    class Snapshots(ast.NodeTransformer):
        def __init__(self):self.seen=[]
        def visit_Assign(self,node):
            value=node.value
            if not (isinstance(value,ast.Call) and isinstance(value.func,ast.Attribute)
                    and isinstance(value.func.value,ast.Name) and value.func.value.id=='tl'
                    and value.func.attr=='load'):
                return node
            names={n.id for n in ast.walk(value.args[0]) if isinstance(n,ast.Name)}
            targets=[name for name in pointers if name in names]
            if not targets:return node
            if len(targets)!=1 or len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):
                raise ValueError('Ambiguous input load for the snapshot')
            old=targets[0];self.seen.append(old)
            pointer=Pointer(old,pointers[old]).visit(copy.deepcopy(value.args[0]))
            mask=next((copy.deepcopy(k.value) for k in value.keywords if k.arg=='mask'),ast.Constant(None))
            statement=ast.parse('if tl.program_id(0) == 0:\n    tl.store(PLACEHOLDER, VALUE, mask=MASK)').body[0]
            call=statement.body[0].value
            call.args=[pointer,ast.Name(id=node.targets[0].id,ctx=ast.Load())];call.keywords=[ast.keyword(arg='mask',value=mask)]
            return [node,statement]
    snapshots=Snapshots();snapshots.visit(function)
    if sorted(snapshots.seen)!=sorted(pointers):
        raise ValueError('Require exactly one activation and scale load site')
    function.args.args += [ast.arg(arg=name,annotation=ast.Attribute(value=ast.Name(id='tl',ctx=ast.Load()),attr='tensor',ctx=ast.Load()))
                           for name in ('mirage_hits','mirage_last_a','mirage_last_scale')]
    function.body.insert(0,ast.parse("if tl.program_id(0) == 0:\n    tl.atomic_add(mirage_hits, 1, sem='relaxed')").body[0])
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)+'\n'


def derive(parent,output):
    manifest=json.loads((parent/'manifest.json').read_text())
    if not manifest['completed']:raise ValueError('Require completed Mirage export')
    output.mkdir(parents=True,exist_ok=False);records=[]
    for record in manifest['records']:
        source=parent/record['source']
        if sha(source)!=record['source_sha256']:raise ValueError('Original generated source changed')
        target=output/(source.stem+'_audit.py');target.write_text(instrument(source.read_text()))
        records.append(record|dict(source=target.name,source_sha256=sha(target),audit=True,
            parent_source=str(source),parent_source_sha256=record['source_sha256']))
    (output/'manifest.json').write_text(json.dumps(dict(completed=True,gpu_executed=False,records=records,
        parent_manifest=str(parent/'manifest.json'),parent_manifest_sha256=sha(parent/'manifest.json'),
        instrumenter_sha256=sha(Path(__file__)),scope='Fused device replay counter plus original FP8 input/FP32 scale snapshots. Arithmetic AST retained; CPU/GPU semantics and instrumented cold performance still require qualification.'),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();derive(args.parent,args.output)
