#include "persistent_kernel.cuh"
#include <nlohmann/json.hpp>
#include <fstream>
#include <filesystem>
using json = nlohmann::json;
using namespace mirage::runtime;

// Global variable for runtime JSON path (referenced by Python for kernel reuse)
std::string g_task_graph_json_path;

size_t get_event_id(int my_gpu_id, size_t event_pos, bool nvshmem_event) {
  size_t event_id = ((static_cast<size_t>(my_gpu_id) << 32) | event_pos);
  if (nvshmem_event) {
    event_id = event_id | EVENT_NVSHMEM_TAG;
  }
  return event_id;
}

void construct_task_graph(int num_gpus,
                          int my_gpu_id,
                          std::vector<FullTaskDesc> &all_tasks,
                          std::vector<EventDesc> &all_events,
                          std::vector<TaskId> &first_tasks,
                          std::map<std::string, void*> const &all_tensors) {
    std::string json_path = g_task_graph_json_path;
    if (json_path.empty()) {
        // Fall back to __FILE__ based path for backward compatibility
        std::filesystem::path file_path(__FILE__);
        json_path = file_path.parent_path().string()+"/task_graph.json";
    }
    std::ifstream json_file(json_path);
    if (!json_file.is_open()) {
        fprintf(stderr, "ERROR: Failed to open task graph JSON file: %s\n", json_path.c_str());
        abort();
    }
  nlohmann::json json_task_graph;
  json_file >> json_task_graph;
  for (json const &task : json_task_graph["all_tasks"]) {
    FullTaskDesc task_desc(static_cast<TaskType>(task.at("task_type")),
                task.at("variant_id"));
    task_desc.task_metadata.request_id = task.at("request_id").get<int>();
    task_desc.task_metadata.expert_offset = task.at("expert_offset").get<int>();
    task_desc.task_metadata.kv_idx = task.at("kv_idx").get<int>();
    task_desc.task_metadata.merge_task_offset = task.at("merge_task_offset").get<int>();
    task_desc.task_metadata.task_offset = task.at("task_offset").get<int>();
    if (task.at("trigger_event").is_number_integer()) {
      task_desc.trigger_event = task.at("trigger_event").get<unsigned long long int>();
    }
    else {
      assert(false);
    }
    if (task.at("dependent_event").is_number_integer()) {
      task_desc.dependent_event = task.at("dependent_event").get<unsigned long long int>();
    }
    else {
      assert(false);
    }
    task_desc.num_inputs = 0;
    for (json const &tensor : task["inputs"]) {
      TensorDesc input;
      std::string name = tensor.at("base_ptr").get<std::string>();
      assert(all_tensors.find(name) != all_tensors.end());
      off_t offset = tensor.at("offset").get<off_t>();
      input.base_ptr = static_cast<char*>(all_tensors.at(name))+offset;
      assert(tensor.at("dims").size() == tensor.at("strides").size());
      input.num_dims = tensor.at("dims").size();
      input.data_type = tensor.at("data_type").get<int>();
      for (int i = 0; i < input.num_dims; i++) {
        input.dim[i] = tensor["dims"][i].get<int>();
        input.stride[i] = tensor["strides"][i].get<int>();
      }
      task_desc.inputs[task_desc.num_inputs++] = input;
    }
    task_desc.num_outputs = 0;
    for (json const &tensor : task["outputs"]) {
      TensorDesc output;
      std::string name = tensor.at("base_ptr").get<std::string>();
      assert(all_tensors.find(name) != all_tensors.end());
      off_t offset = tensor.at("offset").get<off_t>();
      output.base_ptr = static_cast<char*>(all_tensors.at(name))+offset;
      assert(tensor.at("dims").size() == tensor.at("strides").size());
      output.num_dims = tensor.at("dims").size();
      output.data_type = tensor.at("data_type").get<int>();
      for (int i = 0; i < output.num_dims; i++) {
        output.dim[i] = tensor["dims"][i];
        output.stride[i] = tensor["strides"][i];
      }
      task_desc.outputs[task_desc.num_outputs++] = output;
    }
    #ifdef MPK_ENABLE_TMA
    if (task.at("task_type") > TASK_HOPPER_TASK_BEGIN && task.at("task_type") < TASK_HOPPER_TASK_END) {
      create_tma_desc_by_task(task_desc);
    }
    if (task.at("task_type") > TASK_SM100_TMA_START_TASK && task.at("task_type") < TASK_SM100_TMA_END_TASK) {
      create_tma_desc_by_task(task_desc);
    }
    if (task.at("task_type") == TASK_MLA_DECODE_SM100 || task.at("task_type") == TASK_MLA_MTP_DECODE_SM100 || task.at("task_type") == TASK_MLA_MTP_DECODE_TP2_SM100 || task.at("task_type") == TASK_MLA_MTP_DECODE_TP4_SM100 || task.at("task_type") == TASK_MLA_MTP_DECODE_TP8_SM100 || task.at("task_type") == TASK_MLA_PREFILL_TP8_SM100) {
      create_tma_desc_by_task(task_desc);
    }
    if (task.at("task_type") == TASK_LINEAR_FP8_SM100 || task.at("task_type") == TASK_LINEAR_FP8_WITH_RESIDUAL_SM100) {
      create_tma_desc_by_task(task_desc);
    }
    #endif
    all_tasks.push_back(task_desc);
  }
  for (json const &e : json_task_graph["all_events"]) {
    EventType event_type = static_cast<EventType>(e.at("event_type").get<int>());
    int num_triggers = e.at("num_triggers").get<int>();
    int first_task_id = e.at("first_task_id").get<int>();
    int last_task_id = e.at("last_task_id").get<int>();
    all_events.push_back(EventDesc(event_type, num_triggers, first_task_id, last_task_id));
  }
  for (json const &t : json_task_graph["first_tasks"]) {
    first_tasks.push_back(t.get<int>());
  }
}

static void _init_persistent_kernel(std::vector<FullTaskDesc> &all_tasks,
                                    std::vector<EventDesc> &all_events,
                                  std::vector<TaskId> &first_tasks,
                                  int num_gpus,
                                  int my_gpu_id,
                                  std::map<std::string, void*> const &model_tensors) {
  assert(num_gpus = 1);
  std::map<std::string, void*> all_tensors;
  void *native_gate_up_6144;
  CUDA_CHECK(cudaMalloc(&native_gate_up_6144, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(native_gate_up_6144);
  #endif
  all_tensors["native_gate_up_6144"] = native_gate_up_6144;
  void *compiled_gelu_up_6144;
  CUDA_CHECK(cudaMalloc(&compiled_gelu_up_6144, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(compiled_gelu_up_6144);
  #endif
  all_tensors["compiled_gelu_up_6144"] = compiled_gelu_up_6144;
  void *native_gate_up_12288;
  CUDA_CHECK(cudaMalloc(&native_gate_up_12288, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(native_gate_up_12288);
  #endif
  all_tensors["native_gate_up_12288"] = native_gate_up_12288;
  void *compiled_gelu_up_12288;
  CUDA_CHECK(cudaMalloc(&compiled_gelu_up_12288, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(compiled_gelu_up_12288);
  #endif
  all_tensors["compiled_gelu_up_12288"] = compiled_gelu_up_12288;
  all_tensors["nullptr"] = nullptr;
  construct_task_graph(num_gpus, my_gpu_id, all_tasks, all_events, first_tasks, all_tensors);
  cudaDeviceSynchronize();
}

__device__ __forceinline__
void _execute_task(TaskDesc const* task_desc,
                   RuntimeConfig const &runtime_config) {
  if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 0) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 10, 6144, 0>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 1) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 10, 12288, 0>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
}
