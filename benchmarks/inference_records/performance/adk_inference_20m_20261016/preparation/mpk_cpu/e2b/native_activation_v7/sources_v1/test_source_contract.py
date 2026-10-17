"""Stdlib-only source and BF16 boundary fixtures, not CUDA/inference evidence."""
import ast,hashlib,json,math,struct
from pathlib import Path
from types import SimpleNamespace
import unittest
HERE=Path(__file__).resolve().parent

def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def bf16(x):
    bits=struct.unpack('<I',struct.pack('<f',x))[0]
    bits=(bits+0x7fff+((bits>>16)&1))&0xffff0000
    return struct.unpack('<f',struct.pack('<I',bits))[0]
def gelu(x):return f32(f32(f32(.5*x)*f32(1+math.tanh(f32(f32(math.sqrt(2/math.pi))*f32(x+f32(f32(.044715)*f32(f32(x*x)*x))))))))
class NativeActivation(unittest.TestCase):
    def test_official_pins_and_local_python_bytes(self):
        for row in json.loads((HERE/'official_sources.json').read_text()):
            self.assertEqual(hashlib.sha256((HERE/'upstream'/row['path']).read_bytes()).hexdigest(),row['sha256'])
        self.assertTrue(all(row['identical'] for row in json.loads((HERE/'local_bindings.json').read_text())))
    def test_scalar_and_packed_bf16_boundary_precedes_gating(self):
        text=(HERE/'upstream/csrc/libtorch_stable/activation_kernels.cu').read_text()
        scalar=text.split('__device__ __forceinline__ T gelu_tanh_kernel',1)[1].split('template <typename packed_t>',1)[0]
        self.assertIn('return (T)(0.5f * f * (1.0f + ::tanhf(inner)));',scalar)
        packed=text.split('packed_gelu_tanh_kernel(const packed_t&',1)[1].split('}  // namespace vllm',1)[0]
        self.assertIn('return cast_to_packed<packed_t>(fval);',packed)
        compute=text.split('__device__ __forceinline__ packed_t packed_compute',1)[1].split('} else {',1)[0]
        self.assertLess(compute.index('cast_to_float2(PACKED_ACT_FN(gate, alpha))'),compute.index('activated.x *= u.x + beta;'))
        call=text.split('void gelu_tanh_and_mul',1)[1].split('namespace vllm',1)[0]
        self.assertIn('vllm::packed_gelu_tanh_kernel, true, false',call)
    def test_bf16_boundary_cannot_be_removed_fixture(self):
        differences=[]
        for i in range(-512,513):
            x=bf16(i/128)
            for up in (.25,.75,1.5,3.):
                staged=bf16(f32(bf16(gelu(x))*up));fused=bf16(f32(gelu(x)*up))
                if staged!=fused:differences.append((x,up,staged,fused))
        self.assertTrue(differences)
        # CPU algebra fixture proves removing boundary changes represented values;
        # CPU libm/explicit rounding is not a CUDA native-bit oracle.
    def test_actual_dispatch_source_does_not_fix_runtime_choice(self):
        tree=ast.parse((HERE/'upstream/vllm/model_executor/custom_op.py').read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CustomOp')
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='dispatch_forward')
        fn.decorator_list=[];fn.returns=None
        for arg in fn.args.args:arg.annotation=None
        config=SimpleNamespace(enabled_custom_ops=set(),disabled_custom_ops=set())
        platform=SimpleNamespace(**{n:(lambda:False) for n in ('is_rocm','is_cpu','is_tpu','is_xpu','is_out_of_tree')})
        ns={'get_cached_compilation_config':lambda:config,'current_platform':platform}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(HERE),'exec'),ns)
        class Op:
            name='gelu_and_mul';_enforce_enable=False
            def enabled(self):return self.enable
            def maybe_compile(self,fn,enable):return fn
            def forward_native(self):pass
            def forward_cuda(self):pass
        op=Op();op.enable=False
        self.assertEqual(ns['dispatch_forward'](op,False),op.forward_native)
        op.enable=True
        self.assertEqual(ns['dispatch_forward'](op,False),op.forward_cuda)
if __name__=='__main__':unittest.main()
