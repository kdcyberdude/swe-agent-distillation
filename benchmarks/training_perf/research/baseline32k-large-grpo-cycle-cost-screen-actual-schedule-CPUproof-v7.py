"""Execute actual inherited fullK6 schedule and native wave21 selector on CPU."""
import ast,inspect
from types import FunctionType
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-actual-schedule-CPUproof-v5')
source=inspect.getsource(prior.main)
before="        assert row[0] is flat[rank][0] and row[1] is flat[rank][1] and row[3] is True"
after="""        if rank<2:
            assert row[0] is flat[126+rank][0] and row[1] is flat[126+rank][1] and row[3] is True
        else:
            assert row[0] is flat[0][0] and row[1].input_ids==flat[0][1].input_ids[:2] and row[3] is False
        assert description['parallel_wave_index']==21"""
assert source.count(before)==1
source=source.replace(before,after).replace('cost-screen-worker-v5','cost-screen-worker-v7')
before="    assert worker.routed_screen.replace(worker.new_call,worker.call)==worker.screen_source\n    assert worker.routed_parity.replace(worker.new_signature,worker.signature).replace(worker.receipt,'')==worker.parity_source"
after="    assert worker.screen.__code__ is worker.prior.screen.__code__\n    assert worker.scoped_parity is worker.prior.scoped_parity"
assert source.count(before)==1
source=source.replace(before,after).replace('actual_native_parallel_schedule_CPUproof_v5','actual_native_parallel_long_wave_selector_CPUproof_v7')
source=source.replace('(2*2**30,2*2**30)','(512*2**20,512*2**20)').replace('signal.alarm(90)','signal.alarm(60)')
source=source.replace('first_wave=first','selected_wave=21,selected_native_rows=first')
source=source.replace('        actual_GPU_gradient_or_performance_evidence=False,',
    '        measured_first_wave6_prerequisite_passed=None,dispatch_HOLD=True,\n        actual_GPU_gradient_or_performance_evidence=False,')
ns=dict(vars(prior),__file__=__file__)
exec(compile(ast.parse(source),__file__+':actual_full_K6_wave21','exec'),ns)
main=FunctionType(ns['main'].__code__,ns,'main')
if __name__=='__main__':main()
