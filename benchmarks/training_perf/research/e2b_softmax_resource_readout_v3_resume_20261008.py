"""Exact archived-provenance aliases; original softmax math/timing gates reused."""
import ast
from pathlib import Path

import e2b_softmax_resource_readout_resume_20261008 as basis

HERE=Path(__file__).resolve().parent
BASIS=HERE/'e2b_softmax_resource_readout_resume_20261008.py'
BASIS_SHA='5e58d3846d3483ba61090305bb029f2880f67c03d39a785841eefb67d32e434f'
basis.require(basis.sha(BASIS)==BASIS_SHA,'Frozen stdlib reader changed')
basis.PREP=HERE/'e2b_softmax_resource_preparation_v3.json'
basis.CPU_PREP=HERE/'e2b_softmax_resource_readout_preparation_v3.json'
basis.CPU_ADMITTED=HERE/'e2b_softmax_resource_readout_admitted_plan_v3.json'
basis.GPU_PLAN=HERE/'e2b_softmax_resource_admitted_plan_v3.json'
basis.LABEL='e2b_softmax_resource_head_interleave_resume_20261008_gpu5_v3'


def provenance_digest(manifest,plan,path):
    if path in manifest['source_sha256']:return manifest['source_sha256'][path]
    pin=plan['external_source_archive'][path];alias=Path(pin['path'])
    basis.require(Path(path).is_absolute() and alias.is_relative_to(HERE/'e2b_softmax_resource_provenance_resume_20261008')
        and manifest['source_sha256'][str(alias)]==pin['sha256'],'Original compiled dependency must bind exact local archive bytes')
    return pin['sha256']


tree=ast.parse(BASIS.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='analyze')
matches=0
for value in ast.walk(node):
    if isinstance(value,ast.For) and ast.dump(value.iter)==ast.dump(ast.parse("compiled['source_sha256'].items()",mode='eval').body):
        old="manifest['source_sha256'][path]";replacement=ast.parse('provenance_digest(manifest,plan,path)',mode='eval').body
        class Alias(ast.NodeTransformer):
            def visit_Subscript(self,item):
                global matches
                if ast.dump(item)==ast.dump(ast.parse(old,mode='eval').body):matches+=1;return ast.copy_location(replacement,item)
                return self.generic_visit(item)
        Alias().visit(value)
basis.require(matches==1,'Exactly one compiled dependency provenance lookup seam')
single=ast.Module(body=[node],type_ignores=[]);ast.fix_missing_locations(single)
namespace=dict(basis.__dict__);namespace['provenance_digest']=provenance_digest
exec(compile(single,str(BASIS)+':project-local-provenance','exec'),namespace)
basis.analyze=namespace['analyze']
# Public names used by the unchanged synthetic archive proof.
require=basis.require;read=basis.read;sha=basis.sha;archived=basis.archived;blocks=basis.blocks;proof=basis.proof;analyze=basis.analyze
PREP=basis.PREP;CPU_PREP=basis.CPU_PREP;CPU_ADMITTED=basis.CPU_ADMITTED;GPU_PLAN=basis.GPU_PLAN;ROOT=basis.ROOT;LABEL=basis.LABEL;UUID=basis.UUID


if __name__=='__main__':basis.main()
