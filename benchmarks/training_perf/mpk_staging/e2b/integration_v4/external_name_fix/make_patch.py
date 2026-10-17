from pathlib import Path
import difflib
import sys
root=Path(sys.argv[1]);here=Path(__file__).resolve().parent
path='python/mirage/mpk/persistent_kernel.py';before=(root/path).read_text()
start=before.index('    def attach_input(');stop=before.index('    def new_tensor(',start)
old=before[start:stop]
new=old.replace('        dims = tuple([d for d in torch_tensor.shape])', '''        # Validate the canonical C++/runtime binding key BEFORE graph mutation.
        if not isinstance(name, str) or not name:
            raise ValueError("attach_input requires a nonempty logical tensor name")
        safe_name = name.replace('.', '_')
        cpp_keywords = set((
            "alignas alignof and and_eq asm auto bitand bitor bool break case catch "
            "char char16_t char32_t class compl const constexpr const_cast continue "
            "decltype default delete do double dynamic_cast else enum explicit export "
            "extern false float for friend goto if inline int long mutable namespace "
            "new noexcept not not_eq nullptr operator or or_eq private protected public "
            "register reinterpret_cast return short signed sizeof static static_assert "
            "static_cast struct switch template this thread_local throw true try typedef "
            "typeid typename union unsigned using virtual void volatile wchar_t while xor xor_eq"
        ).split())
        if not safe_name.isascii() or not safe_name.isidentifier() or safe_name in cpp_keywords:
            raise ValueError("attach_input name is not a supported C++ identifier")
        if safe_name in self._model_tensors:
            raise ValueError("attach_input canonical tensor name already bound: " + safe_name)
        dims = tuple([d for d in torch_tensor.shape])''')
a='''        # FIXME: currently assert that name is not None
        assert name is not None
        self.kn_graph.attach_torch_tensor(t, torch_tensor, name)
        # Track tensor for kernel reuse - tensor pointer can be passed at runtime
        self._model_tensors[name] = torch_tensor
        # Sanitize name for C++ codegen (dots are illegal in identifiers)
        safe_name = name.replace('.', '_')
        self.kn_graph.attach_torch_tensor(t, torch_tensor, safe_name)
'''
b='''        # Use ONE canonical name consistently for codegen and pointer lookup.
        self.kn_graph.attach_torch_tensor(t, torch_tensor, safe_name)
        self._model_tensors[safe_name] = torch_tensor
'''
if old.count(a)!=1:raise ValueError('unexpected original attach_input source')
new=new.replace(a,b);after=before[:start]+new+before[stop:]
patch=''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/'+path,tofile='b/'+path))
(here/'external_input_canonical_name.patch').write_text(patch)
