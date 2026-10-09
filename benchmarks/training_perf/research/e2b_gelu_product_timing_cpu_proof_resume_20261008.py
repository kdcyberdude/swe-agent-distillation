"""Tiny CPU interface/protocol proof; no tensor payload or current timing reads."""
import copy
import json
import os
from pathlib import Path
import resource
import sys
import time
import types

import e2b_gelu_product_timing_resume_20261008 as worker
import e2b_gelu_product_timing_readout_resume_20261008 as reader
from e2b_fused_norm_timing_v2_resume_20261008 import sha, SCHEDULE
from e2b_fused_norm_timing_readout_resume_20261008 import raw_summary


def main():
    began = time.monotonic(); checks = []
    def check(name, value):
        assert value, name
        checks.append(name)
    def rejected(name, fn):
        try: fn()
        except (ValueError, AssertionError): checks.append(name)
        else: raise AssertionError(name)
    module = worker.prepared()
    plan = {'reserved_physical_GPUs':list(range(6)), 'execution_order':[4,1], 'iterations_per_block':128,
        'ABBA_cycles':3,'warmups_per_arm':4,'CPU_affinity_mode':'inherit_queue_exact_two',
        'resources':copy.deepcopy(reader.RESOURCES),'max_allocator_GiB':1.5,
        'uuids':['u0','u1','u2','u3','u4','u5'],'device_capabilities':{'4':[8,9],'1':[12,0]},
        'case':{'original_tensor_metadata':{n:{'stride':[48488448,6144,1]} for n in ('G','U')}}}
    module.protocol(plan); checks.append('same_exclusive_128_three_ABBA_four_warmup_caps')
    for key, value in [('execution_order',[2,1]),('ABBA_cycles',2),('iterations_per_block',64),('max_allocator_GiB',2)]:
        wrong = copy.deepcopy(plan); wrong[key] = value
        rejected('reject_' + key,lambda:module.protocol(wrong))
    wrong = copy.deepcopy(plan); wrong['resources']['timeout_seconds'] = 181
    rejected('reject_budget_increase',lambda:module.protocol(wrong))
    check('source_port_operands_only_G_U',"gZ" not in repr(module.run_device.__code__.co_consts))
    check('source_port_complete_forward_call',module.complete_apis is worker.complete_apis)
    check('source_port_original_time_block',module.time_block.__module__ == 'e2b_fused_norm_timing_v2_resume_20261008')
    check('default_off_no_Torch', 'torch' not in sys.modules)
    events = []
    class Value:
        def __init__(self, name): self.name = name
        def contiguous(self): events.append('pack_' + self.name); return self
        def __mul__(self, other): events.append(('mul',self.name,other.name)); return Value('Z')
    fake = types.ModuleType('torch.nn.functional')
    def gelu(value, approximate):
        assert value.name == 'G' and approximate == 'tanh'
        events.append('gelu_tanh'); return Value('A')
    fake.gelu = gelu; sys.modules['torch.nn.functional'] = fake
    class Kernel:
        def forward(self, gate, up):
            assert gate.name == 'G' and up.name == 'U'
            events.append('forward'); return Value('A'), Value('Z')
    try:
        calls = {'native':0,'candidate':0}; apis = worker.complete_apis(Value('G'),Value('U'),Kernel(),calls)
        a,z = apis['native'](); check('native_fresh_A_Z_order',a.name == 'A' and z.name == 'Z' and a is not z)
        a,z = apis['candidate'](); apis['candidate']()
        check('candidate_per_call_G_U_packing',events.count('pack_G') == events.count('pack_U') == 2)
        check('native_tanh_BF16_A_product_contract',events[:2] == ['gelu_tanh',('mul','A','U')])
        check('complete_API_counts',calls == {'native':1,'candidate':2})
    finally: del sys.modules['torch.nn.functional']
    blocks = [{'arm':arm,'cycle':cycle,'position':position,'iterations':128,
        'cuda_event_ms':256. if arm == 'native' else 128.,'synchronized_wall_ms':300. if arm == 'native' else 160.}
        for cycle in range(3) for position,arm in enumerate(SCHEDULE)]
    value = {'physical_GPU':4,'UUID':'u4','actual_CUDA_UUID':'u4','capability':[8,9],
        'shape':worker.SHAPE,'elements_per_output':48488448,
        'packing':{n:{'original_stride':[48488448,6144,1],'packed_stride':[48488448,6144,1],
            'materialized':False,'packing_in_every_candidate_call':True} for n in ('G','U')},
        'blocks':blocks,'early_stopped_clearly_slower':False,'calls':{'native':772,'candidate':772},
        'autograd_calls':0,'optimizer_or_training_calls':0,'complete_outputs_per_call':2,
        'warmup_and_compile_seconds':1.,'peak_allocator_bytes':600000000,'device_wall_seconds':4.,'summary':raw_summary(blocks)}
    assess = reader.device_reader(); check('independent_event_wall_all_cycles_gain',assess(value,plan,4)['complete_API_gain_gate_pass'])
    for key, changed in [('calls',{'native':771,'candidate':772}),('autograd_calls',1),('complete_outputs_per_call',1),
            ('peak_allocator_bytes',2*2**30),('device_wall_seconds',91.),('physical_GPU',2),('packing',{})]:
        wrong = copy.deepcopy(value); wrong[key] = changed
        rejected('raw_reader_reject_' + key,lambda:assess(wrong,plan,4))
    wrong = copy.deepcopy(value); wrong['blocks'][1]['arm'] = 'native'
    rejected('raw_reader_reject_wrong_ABBA',lambda:assess(wrong,plan,4))
    wrong = copy.deepcopy(value); wrong['summary']['native_over_candidate']['cuda_event_ms'] = 4.
    rejected('raw_reader_reject_fabricated_gain',lambda:assess(wrong,plan,4))
    check('no_framework_or_GPU_import','torch' not in sys.modules and 'triton' not in sys.modules)
    result = {'schema':'e2b_gelu_product_complete_API_CPU_source_proof_v1','status':'PASS','checks':checks,
        'check_count':len(checks),'worker_sha256':sha(worker.__file__),'reader_sha256':sha(reader.__file__),
        'proof_source_sha256':sha(__file__),'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'GPU_calls':0,'framework_imports':0,'new_timing_outcomes_read':False,
        'scope':'Source-port exclusive caps, fake forward API calls and independent synthetic raw blocks only. Existing full-byte numerical readouts reused; no new tensor or GPU operation.'}
    path = Path(sys.argv[1])
    with path.open('x') as f: json.dump(result,f,indent=2,allow_nan=False); f.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'seconds':result['wall_seconds']}))


if __name__ == '__main__': main()
