"""Read-only queue schema/full controller predicate checker; no dispatch."""
import hashlib,importlib.util
from pathlib import Path
H=Path(__file__).resolve().parent
p=H/'sft31-astra-reverse-prefetch-resume-20261011-manifest-check-v2.py'
PIN='6d580360d54a8a262af665aea4ec49cde3a08d3be921dfc0a515e61968bd2dc6'
if hashlib.sha256(p.read_bytes()).hexdigest()!=PIN:raise ValueError('Frozen complete manifest checker')
s=importlib.util.spec_from_file_location('prior_manifest_checker',p);prior=importlib.util.module_from_spec(s);s.loader.exec_module(prior)
source=p.read_text().replace('sft31-astra-reverse-prefetch-resume-20261011-','sft31-astra-current-attention-graph-training-resume-20261011-').replace("'controller-v2.py'","'controller-v4.py'")
namespace={**vars(prior),'__name__':'held_graph_manifest_checker','__file__':__file__}
exec(compile(source,__file__+':identity_only','exec'),namespace)
validate_serialized=namespace['validate_serialized']
if __name__=='__main__':
 import ast
 node=next(n for n in ast.parse(source).body if isinstance(n,ast.If) and ast.unparse(n.test)=="__name__ == '__main__'")
 exec(compile(ast.Module(body=[node],type_ignores=[]),__file__+':read_only_main','exec'),namespace)
