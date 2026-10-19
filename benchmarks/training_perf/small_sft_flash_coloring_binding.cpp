#include <torch/extension.h>
#include <vector>

std::vector<at::Tensor> small_sft_colored_backward(
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("backward", &small_sft_colored_backward);
}
