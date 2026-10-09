"""Default-off complete forward API timing on the two admitted architectures."""
import ast
import hashlib
import json
from pathlib import Path
import types

HERE = Path(__file__).resolve().parent
BASIS = HERE / 'e2b_paired_mul_timing_resume_20261008.py'
BASIS_SHA = '9b89b68c31823a0f163dd1dd15e6a95b6b565e9b931b77fb9b9f2290eeb83064'
KERNEL_SHA = '8cf2edff3f9f5a0d60e5b9339a56d31520d053f6c4d8fd3cdad4dce14759b66c'
FIXTURE_SHA = '22fb1b2c5816ba0e9c47c86ce8a70ee84eb19c1db317e1aa1bbb7659a31defbc'
SHAPE = [1, 7892, 6144]


def accuracy_gate(plan):
    from e2b_fused_norm_timing_v2_resume_20261008 import require, read, sha
    links = plan['accuracy_admissions']
    require(set(links) == {'4', '1'}, 'Both exact original GELU architecture admissions required')
    for physical in (4, 1):
        link = links[str(physical)]
        require(sha(link['path']) == link['sha256'], 'Independent GELU result changed')
        value = read(link['path']); job = Path(value['job'])
        manifest, launch, receipt = [read(job / name) for name in ('job.json', 'launch.json', 'receipt.json')]
        require(value['schema'] == 'e2b_gelu_product_independent_operation_readout_v1'
                and value['status'] == 'FULL_A_Z_BYTES_EXACT_RETAINED_SCOPE'
                and value['all_required_operation_checks_pass'] is True
                and len(value['full_comparisons']) == 6 and all(v is True for v in value['full_comparisons'].values())
                and len(value['finite']) == 4 and all(v is True for v in value['finite'].values())
                and value['independently_compared_elements_per_output'] == 48488448
                and value['same_retained_inputs_only'] is True and value['autograd_qualified'] is False
                and value['performance_qualified'] is False and value['automatic_promotion'] is False,
                'Missing full original A/Z byte prerequisite')
        require(manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [physical]
                and launch['uuids'] == [plan['uuids'][physical]]
                and sha(job / 'job.json') == launch['job_sha256']
                and receipt['exit_code'] == 0 and receipt['reason'] == 'completed'
                and receipt['timed_out'] is False and not receipt.get('resource_violation'),
                'Numerical architecture receipt differs')
        source_path = job / 'sources' / value['source_plan_sha256']
        require(sha(source_path) == value['source_plan_sha256'], 'Archived numerical plan changed')
        source = read(source_path)
        require(source['GPU_capability'] == plan['device_capabilities'][str(physical)]
                and source['uuid'] == plan['uuids'][physical]
                and source['resources']['physical_GPU'] == physical
                and source['source_sha256'][str(HERE / 'e2b_gelu_product_resume_20261008.py')] == KERNEL_SHA
                and source['fixture'] == plan['fixture'] and source['fixture']['sha256'] == FIXTURE_SHA
                and value['original']['path'] == plan['fixture']['path']
                and value['original']['header_sha256'] == plan['fixture']['header_sha256'],
                'Actual numerical kernel/represented fixture/architecture differs')
    return links


def complete_apis(gate, up, kernel, calls):
    from torch.nn.functional import gelu
    def native_call():
        calls['native'] += 1
        activation = gelu(gate, approximate='tanh')
        return activation, activation * up
    def candidate_call():
        calls['candidate'] += 1
        return kernel.forward(gate.contiguous(), up.contiguous())
    return {'native': native_call, 'candidate': candidate_call}


def prepared():
    raw = BASIS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASIS_SHA:
        raise ValueError('Frozen complete-API timing basis changed')
    tree = ast.parse(raw)
    changes = {'physical': 0, 'order': 0, 'caps': 0, 'operands': 0, 'call': 0}
    class Port(ast.NodeTransformer):
        def visit_Tuple(self, node):
            if ast.dump(node, include_attributes=False) == ast.dump(ast.parse('(2,1)', mode='eval').body, include_attributes=False):
                changes['physical'] += 1
                return ast.copy_location(ast.parse('(4,1)', mode='eval').body, node)
            if isinstance(node.ctx, ast.Load) and [getattr(n, 'value', None) for n in node.elts] == ['A', 'U', 'gZ']:
                changes['operands'] += 1
                return ast.copy_location(ast.parse("('G','U')", mode='eval').body, node)
            return self.generic_visit(node)
        def visit_Dict(self, node):
            if [getattr(n, 'value', None) for n in node.keys] == ['0','1','2','3','4','5']:
                assert [n.value for n in node.values] == [64,2048,2048,64,64,64]
                node.values[2].value, node.values[4].value = 64, 2048
                changes['caps'] += 1
            return self.generic_visit(node)
        def visit_List(self, node):
            if [getattr(n, 'value', None) for n in node.elts] == [2, 1]:
                changes['order'] += 1
                node.elts[0].value = 4
            return self.generic_visit(node)
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id == 'complete_apis':
                changes['call'] += 1
                return ast.copy_location(ast.parse("complete_apis(operands['G'],operands['U'],kernel,calls)", mode='eval').body, node)
            return self.generic_visit(node)
        def visit_Constant(self, node):
            replacements = {
                'c3560f254a573116a659201f7cde60805ff53f0f75eeee887392412b616257bc': KERNEL_SHA,
                'e2b_paired_mul_timing_preparation_v1': 'e2b_gelu_product_timing_preparation_v1',
                'e2b_paired_mul_timing_runtime_v1': 'e2b_gelu_product_timing_runtime_v1',
                'e2b_paired_mul_complete_timing_v1': 'e2b_gelu_product_complete_timing_v1',
                'paired-mul-timing-runtime.json': 'gelu-product-timing-runtime.json',
                'paired-mul-timing.json': 'gelu-product-timing.json',
                'FAIL_RETAINED': 'NOT_ASSERTED_GELU_FORWARD',
                'Native tuple(gZ*U,gZ*A), two fresh BF16 output allocations; candidate percall contiguous packing+kernel.backward and two fresh outputs. CUDAevents include launch/stream gaps; synchronized wall includes Python dispatch/allocation/endwait.':
                    'Native GELU(tanh) rounds A to BF16 then A*U returns fresh A/Z. Candidate per-call G/U contiguous packing and kernel.forward returns fresh A/Z. Event and synchronized wall include dispatch/allocation/endwait; no autograd.',
                'Both architecture-specific independent full-byte primitive gates required; original narrow nativeNorm incoming only, no wider/newincoming claim.':
                    'Both architecture-specific independent full original A/Z byte gates required. Only retained narrow G/U forward domain; no backward or wider/newinput claim.',
            }
            if isinstance(node.value, str) and node.value in replacements:
                node.value = replacements[node.value]
            return node
    tree = Port().visit(tree); ast.fix_missing_locations(tree)
    assert changes == {'physical': 2, 'order': 2, 'caps': 1, 'operands': 1, 'call': 1}, changes
    module = types.ModuleType('_sealed_gelu_forward_complete_API_timing')
    module.__file__ = str(Path(__file__).resolve())
    exec(compile(tree, str(BASIS) + ':GELU-forward-complete-API', 'exec'), module.__dict__)
    module.accuracy_gate, module.complete_apis = accuracy_gate, complete_apis
    return module


if __name__ == '__main__':
    prepared().main()
