"""Original closed depth reader; actual global-page repaired native2 route only."""
import ast
from pathlib import Path
original=__import__('baseline32k-large-grpo-depth-sweep-closed-readout-v1')
source=Path(original.__file__).read_text()
changes=[('baseline32k-large-grpo-native-depth-sweep-v1','baseline32k-large-grpo-native-depth-sweep-v2'),
    ("PREFIX+args.closed+'-readout-v1.json'","PREFIX+args.closed+'-readout-v2.json'")]
revised=source
for before,after in changes:
    original.require(revised.count(before)==1,'Exact natural-closure/publication route only')
    revised=revised.replace(before,after,1)
inverse=revised
for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
original.require(inverse==source,'Whole readout inverse; controls/operand/resource mathematics unchanged')
if __name__=='__main__':
    namespace=dict(__name__='__main__',__file__=__file__)
    exec(compile(ast.parse(revised),__file__+':closed_native2_route','exec'),namespace)
