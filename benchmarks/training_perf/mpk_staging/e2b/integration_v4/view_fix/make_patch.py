"""Patch Graph::view only; preserve make_view's narrow/split stride semantics."""
from pathlib import Path
import difflib
import sys
root=Path(sys.argv[1]);here=Path(__file__).resolve().parent
path='src/kernel/view.cc'
before=(root/path).read_text()
old='''  // Pure reshape — no additional byte offset within the parent.
  return make_view(input, new_shape, /*additional_byte_offset=*/0);
'''
new='''  bool same_shape = input.num_dims == (int)new_shape.size();
  for (int i = 0; same_shape && i < input.num_dims; i++) {
    same_shape = input.dim[i] == new_shape[i];
  }
  if (!same_shape) {
    // A reshape is metadata-only: never silently copy a noncontiguous view.
    // Size-one axes need no particular stride; they contain one element.
    size_t contiguous_stride = 1;
    for (int i = input.num_dims - 1; i >= 0; i--) {
      if (input.dim[i] > 1 && input.stride[i] != contiguous_stride) {
        throw std::runtime_error(
            "Graph::view: reshape requires contiguous input storage");
      }
      contiguous_stride *= input.dim[i];
    }
  }
  DTensor result = make_view(input, new_shape, /*additional_byte_offset=*/0);
  if (!same_shape) {
    // Same-rank reshapes need NEW dense strides, unlike narrow/split windows.
    size_t contiguous_stride = 1;
    for (int i = result.num_dims - 1; i >= 0; i--) {
      result.stride[i] = contiguous_stride;
      contiguous_stride *= result.dim[i];
    }
  }
  return result;
'''
if before.count(old)!=1:raise ValueError('unexpected pinned Graph::view source')
after=before.replace(old,new)
patch=''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/'+path,tofile='b/'+path))
(here/'graph_view_contiguous_reshape.patch').write_text(patch)
