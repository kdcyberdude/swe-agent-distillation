"""Same calibrated paired window reader; actual learner retry2 job only."""
import ast
previous=__import__('baseline32k-large-grpo-depth-window-closed-readout-v1')
source=previous.revised
changes=[('baseline32k-large-grpo-learner-depth-window-v1','baseline32k-large-grpo-learner-depth-window-v2'),
    ("PREFIX+args.closed+'-readout-v1.json'","PREFIX+args.closed+'-readout-v2.json'")]
revised=source
for before,after in changes:
    previous.previous.original.require(revised.count(before)==1,'Exact actual job/publication route')
    revised=revised.replace(before,after,1)
inverse=revised
for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
previous.previous.original.require(inverse==source,'Whole source inverse; original controls/window/metric/resource gates unchanged')
if __name__=='__main__':
    namespace=dict(__name__='__main__',__file__=__file__)
    exec(compile(ast.parse(revised),__file__+':actual_learner2','exec'),namespace)
