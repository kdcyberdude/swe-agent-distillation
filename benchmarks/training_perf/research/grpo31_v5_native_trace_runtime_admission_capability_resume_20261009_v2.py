"""Exact frozen CPU capability v1 with explicit kernel CPU affinity and evidence."""
import ast
import copy
import hashlib
from pathlib import Path

ORIGINAL = Path(__file__).with_name('grpo31_v5_native_trace_runtime_admission_capability_resume_20261009_v1.py')
ORIGINAL_SHA256 = '9790edea4e6bf3869cef29d1327fe80345600089780e14fd4d5fccacb9a09f07'


def prepared_tree():
    raw=ORIGINAL.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ORIGINAL_SHA256:
        raise ValueError('Frozen original CPU capability source changed')
    tree=ast.parse(raw);baseline=copy.deepcopy(tree);changes=[]
    counts=dict(systemd_affinity=0,property_query=0,property_guard=0,
                startup_affinity=0,post_stop_affinity=0,child_affinity_guard=0)
    for node in ast.walk(tree):
        if isinstance(node,ast.List) and any(isinstance(value,ast.Constant) and value.value=='--property=AllowedCPUs=46' for value in node.elts):
            changes.append((node,'elts',node.elts[:]))
            node.elts=node.elts[:1]+[ast.Constant('--property=CPUAffinity=46')]+node.elts[1:]
            counts['systemd_affinity']+=1
        if isinstance(node,ast.List) and any(isinstance(value,ast.Constant) and value.value=='MemoryMax' for value in node.elts):
            changes.append((node,'elts',node.elts[:]))
            node.elts=node.elts+[ast.Constant('-p'),ast.Constant('CPUAffinity')]
            counts['property_query']+=1
        if isinstance(node,ast.Call) and ast.unparse(node.func)=='require' and node.args and isinstance(node.args[0],ast.BoolOp):
            test=ast.unparse(node.args[0])
            if "properties.get('AllowedCPUs')" in test:
                changes.append((node.args[0],'values',node.args[0].values[:]))
                node.args[0].values=node.args[0].values+[ast.parse("properties.get('CPUAffinity') == '46'",mode='eval').body]
                counts['property_guard']+=1
            if "app['invocation_id'] == invocation" in test:
                changes.append((node.args[0],'values',node.args[0].values[:]))
                node.args[0].values=node.args[0].values+[ast.parse("app['CPU_affinity'] == [46]",mode='eval').body]
                counts['child_affinity_guard']+=1
        if isinstance(node,ast.Assign) and len(node.targets)==1 and ast.unparse(node.targets[0])=='original' and isinstance(node.value,ast.Call) and ast.unparse(node.value.func)=='dict':
            changes.append((node.value,'keywords',node.value.keywords[:]))
            node.value.keywords=node.value.keywords+[ast.keyword(arg='CPU_affinity',value=ast.parse('sorted(os.sched_getaffinity(0))',mode='eval').body)]
            counts['startup_affinity']+=1
        if isinstance(node,ast.Call) and ast.unparse(node.func)=='write' and node.args and ast.unparse(node.args[0])=="output / 'app-after-stop.json'":
            value=node.args[1]
            changes.append((value,'keywords',value.keywords[:]))
            value.keywords=value.keywords+[ast.keyword(arg='CPU_affinity',value=ast.parse('sorted(os.sched_getaffinity(0))',mode='eval').body)]
            counts['post_stop_affinity']+=1
    if any(count!=1 for count in counts.values()):
        raise ValueError('Exactly six explicit CPU-affinity/evidence seams required: '+str(counts))
    transformed=copy.deepcopy(tree)
    for node,key,old in reversed(changes):
        setattr(node,key,old)
    if ast.dump(tree,include_attributes=False)!=ast.dump(baseline,include_attributes=False):
        raise ValueError('Whole original capability inverse failed')
    return ast.fix_missing_locations(transformed),dict(counts,
        whole_original_source_AST_inverse=True,strict_affinity_guard_unchanged=True,
        original_ownership_cleanup_and_report_guards_unchanged=True)


TREE, SOURCE_SEAMS = prepared_tree()
BOUND = dict(__file__=str(Path(__file__).resolve()),__name__='_grpo31_CPU_capability_affinity_v2')
exec(compile(TREE,str(ORIGINAL),'exec'),BOUND)


if __name__=='__main__':
    BOUND['main']()
