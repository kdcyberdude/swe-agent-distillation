#include <torch/extension.h>
#include <vector>

namespace py=pybind11;

struct Snapshot {
  at::Tensor owner;
  void const* pointer;
  void const* storage_pointer;
  size_t storage_bytes;
  int64_t offset;
  int64_t element_bytes;
  std::vector<int64_t> sizes,strides;
  at::ScalarType dtype;
  c10::Device device;

  explicit Snapshot(at::Tensor value):owner(value),pointer(value.const_data_ptr()),
    storage_pointer(value.storage().data_ptr().get()),storage_bytes(value.storage().nbytes()),
    offset(value.storage_offset()),element_bytes(value.element_size()),
    sizes(value.sizes().vec()),strides(value.strides().vec()),dtype(value.scalar_type()),device(value.device()) {}

  bool matches(at::Tensor const& value) const {
    return value.device()==device && value.scalar_type()==dtype && value.element_size()==element_bytes &&
      value.sizes()==at::IntArrayRef(sizes) && value.strides()==at::IntArrayRef(strides) &&
      value.storage_offset()==offset && value.const_data_ptr()==pointer &&
      value.storage().data_ptr().get()==storage_pointer && value.storage().nbytes()==storage_bytes;
  }
};

class MetadataGuard {
  std::vector<py::str> names;
  std::vector<Snapshot> values;
  Snapshot position;
public:
  MetadataGuard(py::dict const& tensors,at::Tensor const& position_tensor):position(position_tensor) {
    for(auto item:tensors) {
      names.emplace_back(py::cast<py::str>(item.first));
      values.emplace_back(py::cast<at::Tensor>(item.second));
    }
  }
  void check(py::dict const& tensors,at::Tensor const& position_tensor) const {
    TORCH_CHECK(tensors.size()==values.size(),"native tensor mapping changed");
    for(size_t i=0;i<values.size();++i) {
      TORCH_CHECK(tensors.contains(names[i]),"native tensor name changed");
      TORCH_CHECK(values[i].matches(py::cast<at::Tensor>(tensors[names[i]])),"native tensor metadata changed: ",py::cast<std::string>(names[i]));
    }
    TORCH_CHECK(position.matches(position_tensor),"position tensor metadata changed");
  }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME,module) {
  py::class_<MetadataGuard>(module,"MetadataGuard")
    .def(py::init<py::dict const&,at::Tensor const&>())
    .def("check",&MetadataGuard::check);
}
