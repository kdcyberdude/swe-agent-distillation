"""Same closed-control gates; route the actual learner2 job after failed authority1."""
import ast
prior=__import__('baseline32k-large-grpo-layer0-attention-seam-readout-v2')
old='baseline32k-large-grpo-learner-layer0-attention-seam-v1'
new='baseline32k-large-grpo-learner-layer0-attention-seam-v2'
output="PREFIX+args.closed+'-readout-v2.json'"
changed="PREFIX+args.closed+'-readout-v3.json'"
prior.prior.require(prior.revised.count(old)==1 and prior.revised.count(output)==1,'Exact actual job/publication route')
source=prior.revised.replace(old,new).replace(output,changed)
prior.prior.require(source.replace(new,old).replace(changed,output)==prior.revised,
    'Full readout source inverse; controls/operand/error/resource maths unchanged')
if __name__=='__main__':
    namespace=dict(vars(prior.prior),__name__='__main__',__file__=__file__,current_process_peak=prior.current_process_peak)
    exec(compile(ast.parse(source),__file__+':actual_learner2','exec'),namespace)
