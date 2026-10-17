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
  void *embed_tokens_weight;
  CUDA_CHECK(cudaMalloc(&embed_tokens_weight, 805306368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(embed_tokens_weight);
  #endif
  all_tensors["embed_tokens_weight"] = embed_tokens_weight;
  void *embed_tokens_per_layer_weight;
  CUDA_CHECK(cudaMalloc(&embed_tokens_per_layer_weight, 4697620480));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(embed_tokens_per_layer_weight);
  #endif
  all_tensors["embed_tokens_per_layer_weight"] = embed_tokens_per_layer_weight;
  void *per_layer_model_projection_weight;
  CUDA_CHECK(cudaMalloc(&per_layer_model_projection_weight, 27525120));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(per_layer_model_projection_weight);
  #endif
  all_tensors["per_layer_model_projection_weight"] = per_layer_model_projection_weight;
  void *per_layer_projection_norm_weight;
  CUDA_CHECK(cudaMalloc(&per_layer_projection_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(per_layer_projection_norm_weight);
  #endif
  all_tensors["per_layer_projection_norm_weight"] = per_layer_projection_norm_weight;
  void *layers_0_self_attn_qkv_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_0_self_attn_qkv_proj_weight, 7864320));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_self_attn_qkv_proj_weight);
  #endif
  all_tensors["layers_0_self_attn_qkv_proj_weight"] = layers_0_self_attn_qkv_proj_weight;
  void *layers_0_self_attn_k_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_0_self_attn_k_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_self_attn_k_norm_weight);
  #endif
  all_tensors["layers_0_self_attn_k_norm_weight"] = layers_0_self_attn_k_norm_weight;
  void *layers_0_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_0_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_0_self_attn_o_proj_weight"] = layers_0_self_attn_o_proj_weight;
  void *layers_0_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_0_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_0_self_attn_q_norm_weight"] = layers_0_self_attn_q_norm_weight;
  void *layers_0_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_0_mlp_gate_up_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_0_mlp_gate_up_proj_weight"] = layers_0_mlp_gate_up_proj_weight;
  void *layers_0_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_0_mlp_down_proj_weight, 18874368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_mlp_down_proj_weight);
  #endif
  all_tensors["layers_0_mlp_down_proj_weight"] = layers_0_mlp_down_proj_weight;
  void *layers_0_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_0_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_input_layernorm_weight);
  #endif
  all_tensors["layers_0_input_layernorm_weight"] = layers_0_input_layernorm_weight;
  void *layers_0_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_0_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_0_post_attention_layernorm_weight"] = layers_0_post_attention_layernorm_weight;
  void *layers_0_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_0_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_0_pre_feedforward_layernorm_weight"] = layers_0_pre_feedforward_layernorm_weight;
  void *layers_0_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_0_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_0_post_feedforward_layernorm_weight"] = layers_0_post_feedforward_layernorm_weight;
  void *layers_0_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_0_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_0_per_layer_input_gate_weight"] = layers_0_per_layer_input_gate_weight;
  void *layers_0_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_0_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_per_layer_projection_weight);
  #endif
  all_tensors["layers_0_per_layer_projection_weight"] = layers_0_per_layer_projection_weight;
  void *layers_0_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_0_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_0_post_per_layer_input_norm_weight"] = layers_0_post_per_layer_input_norm_weight;
  void *layers_1_self_attn_qkv_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_1_self_attn_qkv_proj_weight, 7864320));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_self_attn_qkv_proj_weight);
  #endif
  all_tensors["layers_1_self_attn_qkv_proj_weight"] = layers_1_self_attn_qkv_proj_weight;
  void *layers_1_self_attn_k_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_1_self_attn_k_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_self_attn_k_norm_weight);
  #endif
  all_tensors["layers_1_self_attn_k_norm_weight"] = layers_1_self_attn_k_norm_weight;
  void *layers_1_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_1_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_1_self_attn_o_proj_weight"] = layers_1_self_attn_o_proj_weight;
  void *layers_1_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_1_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_1_self_attn_q_norm_weight"] = layers_1_self_attn_q_norm_weight;
  void *layers_1_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_1_mlp_gate_up_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_1_mlp_gate_up_proj_weight"] = layers_1_mlp_gate_up_proj_weight;
  void *layers_1_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_1_mlp_down_proj_weight, 18874368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_mlp_down_proj_weight);
  #endif
  all_tensors["layers_1_mlp_down_proj_weight"] = layers_1_mlp_down_proj_weight;
  void *layers_1_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_1_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_input_layernorm_weight);
  #endif
  all_tensors["layers_1_input_layernorm_weight"] = layers_1_input_layernorm_weight;
  void *layers_1_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_1_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_1_post_attention_layernorm_weight"] = layers_1_post_attention_layernorm_weight;
  void *layers_1_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_1_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_1_pre_feedforward_layernorm_weight"] = layers_1_pre_feedforward_layernorm_weight;
  void *layers_1_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_1_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_1_post_feedforward_layernorm_weight"] = layers_1_post_feedforward_layernorm_weight;
  void *layers_1_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_1_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_1_per_layer_input_gate_weight"] = layers_1_per_layer_input_gate_weight;
  void *layers_1_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_1_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_per_layer_projection_weight);
  #endif
  all_tensors["layers_1_per_layer_projection_weight"] = layers_1_per_layer_projection_weight;
  void *layers_1_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_1_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_1_post_per_layer_input_norm_weight"] = layers_1_post_per_layer_input_norm_weight;
  void *layers_2_self_attn_qkv_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_2_self_attn_qkv_proj_weight, 7864320));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_self_attn_qkv_proj_weight);
  #endif
  all_tensors["layers_2_self_attn_qkv_proj_weight"] = layers_2_self_attn_qkv_proj_weight;
  void *layers_2_self_attn_k_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_2_self_attn_k_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_self_attn_k_norm_weight);
  #endif
  all_tensors["layers_2_self_attn_k_norm_weight"] = layers_2_self_attn_k_norm_weight;
  void *layers_2_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_2_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_2_self_attn_o_proj_weight"] = layers_2_self_attn_o_proj_weight;
  void *layers_2_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_2_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_2_self_attn_q_norm_weight"] = layers_2_self_attn_q_norm_weight;
  void *layers_2_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_2_mlp_gate_up_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_2_mlp_gate_up_proj_weight"] = layers_2_mlp_gate_up_proj_weight;
  void *layers_2_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_2_mlp_down_proj_weight, 18874368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_mlp_down_proj_weight);
  #endif
  all_tensors["layers_2_mlp_down_proj_weight"] = layers_2_mlp_down_proj_weight;
  void *layers_2_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_2_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_input_layernorm_weight);
  #endif
  all_tensors["layers_2_input_layernorm_weight"] = layers_2_input_layernorm_weight;
  void *layers_2_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_2_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_2_post_attention_layernorm_weight"] = layers_2_post_attention_layernorm_weight;
  void *layers_2_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_2_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_2_pre_feedforward_layernorm_weight"] = layers_2_pre_feedforward_layernorm_weight;
  void *layers_2_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_2_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_2_post_feedforward_layernorm_weight"] = layers_2_post_feedforward_layernorm_weight;
  void *layers_2_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_2_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_2_per_layer_input_gate_weight"] = layers_2_per_layer_input_gate_weight;
  void *layers_2_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_2_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_per_layer_projection_weight);
  #endif
  all_tensors["layers_2_per_layer_projection_weight"] = layers_2_per_layer_projection_weight;
  void *layers_2_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_2_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_2_post_per_layer_input_norm_weight"] = layers_2_post_per_layer_input_norm_weight;
  void *layers_3_self_attn_qkv_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_3_self_attn_qkv_proj_weight, 7864320));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_self_attn_qkv_proj_weight);
  #endif
  all_tensors["layers_3_self_attn_qkv_proj_weight"] = layers_3_self_attn_qkv_proj_weight;
  void *layers_3_self_attn_k_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_3_self_attn_k_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_self_attn_k_norm_weight);
  #endif
  all_tensors["layers_3_self_attn_k_norm_weight"] = layers_3_self_attn_k_norm_weight;
  void *layers_3_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_3_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_3_self_attn_o_proj_weight"] = layers_3_self_attn_o_proj_weight;
  void *layers_3_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_3_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_3_self_attn_q_norm_weight"] = layers_3_self_attn_q_norm_weight;
  void *layers_3_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_3_mlp_gate_up_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_3_mlp_gate_up_proj_weight"] = layers_3_mlp_gate_up_proj_weight;
  void *layers_3_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_3_mlp_down_proj_weight, 18874368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_mlp_down_proj_weight);
  #endif
  all_tensors["layers_3_mlp_down_proj_weight"] = layers_3_mlp_down_proj_weight;
  void *layers_3_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_3_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_input_layernorm_weight);
  #endif
  all_tensors["layers_3_input_layernorm_weight"] = layers_3_input_layernorm_weight;
  void *layers_3_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_3_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_3_post_attention_layernorm_weight"] = layers_3_post_attention_layernorm_weight;
  void *layers_3_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_3_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_3_pre_feedforward_layernorm_weight"] = layers_3_pre_feedforward_layernorm_weight;
  void *layers_3_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_3_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_3_post_feedforward_layernorm_weight"] = layers_3_post_feedforward_layernorm_weight;
  void *layers_3_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_3_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_3_per_layer_input_gate_weight"] = layers_3_per_layer_input_gate_weight;
  void *layers_3_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_3_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_per_layer_projection_weight);
  #endif
  all_tensors["layers_3_per_layer_projection_weight"] = layers_3_per_layer_projection_weight;
  void *layers_3_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_3_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_3_post_per_layer_input_norm_weight"] = layers_3_post_per_layer_input_norm_weight;
  void *layers_4_self_attn_qkv_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_4_self_attn_qkv_proj_weight, 15728640));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_self_attn_qkv_proj_weight);
  #endif
  all_tensors["layers_4_self_attn_qkv_proj_weight"] = layers_4_self_attn_qkv_proj_weight;
  void *layers_4_self_attn_k_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_4_self_attn_k_norm_weight, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_self_attn_k_norm_weight);
  #endif
  all_tensors["layers_4_self_attn_k_norm_weight"] = layers_4_self_attn_k_norm_weight;
  void *layers_4_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_4_self_attn_o_proj_weight, 12582912));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_4_self_attn_o_proj_weight"] = layers_4_self_attn_o_proj_weight;
  void *layers_4_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_4_self_attn_q_norm_weight, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_4_self_attn_q_norm_weight"] = layers_4_self_attn_q_norm_weight;
  void *layers_4_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_4_mlp_gate_up_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_4_mlp_gate_up_proj_weight"] = layers_4_mlp_gate_up_proj_weight;
  void *layers_4_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_4_mlp_down_proj_weight, 18874368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_mlp_down_proj_weight);
  #endif
  all_tensors["layers_4_mlp_down_proj_weight"] = layers_4_mlp_down_proj_weight;
  void *layers_4_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_4_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_input_layernorm_weight);
  #endif
  all_tensors["layers_4_input_layernorm_weight"] = layers_4_input_layernorm_weight;
  void *layers_4_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_4_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_4_post_attention_layernorm_weight"] = layers_4_post_attention_layernorm_weight;
  void *layers_4_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_4_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_4_pre_feedforward_layernorm_weight"] = layers_4_pre_feedforward_layernorm_weight;
  void *layers_4_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_4_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_4_post_feedforward_layernorm_weight"] = layers_4_post_feedforward_layernorm_weight;
  void *layers_4_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_4_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_4_per_layer_input_gate_weight"] = layers_4_per_layer_input_gate_weight;
  void *layers_4_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_4_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_per_layer_projection_weight);
  #endif
  all_tensors["layers_4_per_layer_projection_weight"] = layers_4_per_layer_projection_weight;
  void *layers_4_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_4_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_4_post_per_layer_input_norm_weight"] = layers_4_post_per_layer_input_norm_weight;
  void *layers_5_self_attn_qkv_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_5_self_attn_qkv_proj_weight, 7864320));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_self_attn_qkv_proj_weight);
  #endif
  all_tensors["layers_5_self_attn_qkv_proj_weight"] = layers_5_self_attn_qkv_proj_weight;
  void *layers_5_self_attn_k_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_5_self_attn_k_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_self_attn_k_norm_weight);
  #endif
  all_tensors["layers_5_self_attn_k_norm_weight"] = layers_5_self_attn_k_norm_weight;
  void *layers_5_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_5_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_5_self_attn_o_proj_weight"] = layers_5_self_attn_o_proj_weight;
  void *layers_5_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_5_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_5_self_attn_q_norm_weight"] = layers_5_self_attn_q_norm_weight;
  void *layers_5_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_5_mlp_gate_up_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_5_mlp_gate_up_proj_weight"] = layers_5_mlp_gate_up_proj_weight;
  void *layers_5_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_5_mlp_down_proj_weight, 18874368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_mlp_down_proj_weight);
  #endif
  all_tensors["layers_5_mlp_down_proj_weight"] = layers_5_mlp_down_proj_weight;
  void *layers_5_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_5_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_input_layernorm_weight);
  #endif
  all_tensors["layers_5_input_layernorm_weight"] = layers_5_input_layernorm_weight;
  void *layers_5_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_5_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_5_post_attention_layernorm_weight"] = layers_5_post_attention_layernorm_weight;
  void *layers_5_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_5_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_5_pre_feedforward_layernorm_weight"] = layers_5_pre_feedforward_layernorm_weight;
  void *layers_5_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_5_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_5_post_feedforward_layernorm_weight"] = layers_5_post_feedforward_layernorm_weight;
  void *layers_5_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_5_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_5_per_layer_input_gate_weight"] = layers_5_per_layer_input_gate_weight;
  void *layers_5_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_5_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_per_layer_projection_weight);
  #endif
  all_tensors["layers_5_per_layer_projection_weight"] = layers_5_per_layer_projection_weight;
  void *layers_5_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_5_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_5_post_per_layer_input_norm_weight"] = layers_5_post_per_layer_input_norm_weight;
  void *layers_6_self_attn_qkv_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_6_self_attn_qkv_proj_weight, 7864320));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_self_attn_qkv_proj_weight);
  #endif
  all_tensors["layers_6_self_attn_qkv_proj_weight"] = layers_6_self_attn_qkv_proj_weight;
  void *layers_6_self_attn_k_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_6_self_attn_k_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_self_attn_k_norm_weight);
  #endif
  all_tensors["layers_6_self_attn_k_norm_weight"] = layers_6_self_attn_k_norm_weight;
  void *layers_6_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_6_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_6_self_attn_o_proj_weight"] = layers_6_self_attn_o_proj_weight;
  void *layers_6_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_6_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_6_self_attn_q_norm_weight"] = layers_6_self_attn_q_norm_weight;
  void *layers_6_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_6_mlp_gate_up_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_6_mlp_gate_up_proj_weight"] = layers_6_mlp_gate_up_proj_weight;
  void *layers_6_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_6_mlp_down_proj_weight, 18874368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_mlp_down_proj_weight);
  #endif
  all_tensors["layers_6_mlp_down_proj_weight"] = layers_6_mlp_down_proj_weight;
  void *layers_6_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_6_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_input_layernorm_weight);
  #endif
  all_tensors["layers_6_input_layernorm_weight"] = layers_6_input_layernorm_weight;
  void *layers_6_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_6_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_6_post_attention_layernorm_weight"] = layers_6_post_attention_layernorm_weight;
  void *layers_6_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_6_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_6_pre_feedforward_layernorm_weight"] = layers_6_pre_feedforward_layernorm_weight;
  void *layers_6_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_6_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_6_post_feedforward_layernorm_weight"] = layers_6_post_feedforward_layernorm_weight;
  void *layers_6_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_6_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_6_per_layer_input_gate_weight"] = layers_6_per_layer_input_gate_weight;
  void *layers_6_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_6_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_per_layer_projection_weight);
  #endif
  all_tensors["layers_6_per_layer_projection_weight"] = layers_6_per_layer_projection_weight;
  void *layers_6_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_6_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_6_post_per_layer_input_norm_weight"] = layers_6_post_per_layer_input_norm_weight;
  void *layers_7_self_attn_qkv_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_7_self_attn_qkv_proj_weight, 7864320));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_self_attn_qkv_proj_weight);
  #endif
  all_tensors["layers_7_self_attn_qkv_proj_weight"] = layers_7_self_attn_qkv_proj_weight;
  void *layers_7_self_attn_k_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_7_self_attn_k_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_self_attn_k_norm_weight);
  #endif
  all_tensors["layers_7_self_attn_k_norm_weight"] = layers_7_self_attn_k_norm_weight;
  void *layers_7_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_7_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_7_self_attn_o_proj_weight"] = layers_7_self_attn_o_proj_weight;
  void *layers_7_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_7_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_7_self_attn_q_norm_weight"] = layers_7_self_attn_q_norm_weight;
  void *layers_7_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_7_mlp_gate_up_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_7_mlp_gate_up_proj_weight"] = layers_7_mlp_gate_up_proj_weight;
  void *layers_7_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_7_mlp_down_proj_weight, 18874368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_mlp_down_proj_weight);
  #endif
  all_tensors["layers_7_mlp_down_proj_weight"] = layers_7_mlp_down_proj_weight;
  void *layers_7_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_7_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_input_layernorm_weight);
  #endif
  all_tensors["layers_7_input_layernorm_weight"] = layers_7_input_layernorm_weight;
  void *layers_7_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_7_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_7_post_attention_layernorm_weight"] = layers_7_post_attention_layernorm_weight;
  void *layers_7_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_7_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_7_pre_feedforward_layernorm_weight"] = layers_7_pre_feedforward_layernorm_weight;
  void *layers_7_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_7_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_7_post_feedforward_layernorm_weight"] = layers_7_post_feedforward_layernorm_weight;
  void *layers_7_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_7_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_7_per_layer_input_gate_weight"] = layers_7_per_layer_input_gate_weight;
  void *layers_7_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_7_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_per_layer_projection_weight);
  #endif
  all_tensors["layers_7_per_layer_projection_weight"] = layers_7_per_layer_projection_weight;
  void *layers_7_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_7_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_7_post_per_layer_input_norm_weight"] = layers_7_post_per_layer_input_norm_weight;
  void *layers_8_self_attn_qkv_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_8_self_attn_qkv_proj_weight, 7864320));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_self_attn_qkv_proj_weight);
  #endif
  all_tensors["layers_8_self_attn_qkv_proj_weight"] = layers_8_self_attn_qkv_proj_weight;
  void *layers_8_self_attn_k_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_8_self_attn_k_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_self_attn_k_norm_weight);
  #endif
  all_tensors["layers_8_self_attn_k_norm_weight"] = layers_8_self_attn_k_norm_weight;
  void *layers_8_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_8_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_8_self_attn_o_proj_weight"] = layers_8_self_attn_o_proj_weight;
  void *layers_8_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_8_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_8_self_attn_q_norm_weight"] = layers_8_self_attn_q_norm_weight;
  void *layers_8_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_8_mlp_gate_up_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_8_mlp_gate_up_proj_weight"] = layers_8_mlp_gate_up_proj_weight;
  void *layers_8_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_8_mlp_down_proj_weight, 18874368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_mlp_down_proj_weight);
  #endif
  all_tensors["layers_8_mlp_down_proj_weight"] = layers_8_mlp_down_proj_weight;
  void *layers_8_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_8_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_input_layernorm_weight);
  #endif
  all_tensors["layers_8_input_layernorm_weight"] = layers_8_input_layernorm_weight;
  void *layers_8_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_8_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_8_post_attention_layernorm_weight"] = layers_8_post_attention_layernorm_weight;
  void *layers_8_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_8_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_8_pre_feedforward_layernorm_weight"] = layers_8_pre_feedforward_layernorm_weight;
  void *layers_8_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_8_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_8_post_feedforward_layernorm_weight"] = layers_8_post_feedforward_layernorm_weight;
  void *layers_8_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_8_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_8_per_layer_input_gate_weight"] = layers_8_per_layer_input_gate_weight;
  void *layers_8_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_8_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_per_layer_projection_weight);
  #endif
  all_tensors["layers_8_per_layer_projection_weight"] = layers_8_per_layer_projection_weight;
  void *layers_8_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_8_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_8_post_per_layer_input_norm_weight"] = layers_8_post_per_layer_input_norm_weight;
  void *layers_9_self_attn_qkv_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_9_self_attn_qkv_proj_weight, 15728640));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_self_attn_qkv_proj_weight);
  #endif
  all_tensors["layers_9_self_attn_qkv_proj_weight"] = layers_9_self_attn_qkv_proj_weight;
  void *layers_9_self_attn_k_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_9_self_attn_k_norm_weight, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_self_attn_k_norm_weight);
  #endif
  all_tensors["layers_9_self_attn_k_norm_weight"] = layers_9_self_attn_k_norm_weight;
  void *layers_9_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_9_self_attn_o_proj_weight, 12582912));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_9_self_attn_o_proj_weight"] = layers_9_self_attn_o_proj_weight;
  void *layers_9_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_9_self_attn_q_norm_weight, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_9_self_attn_q_norm_weight"] = layers_9_self_attn_q_norm_weight;
  void *layers_9_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_9_mlp_gate_up_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_9_mlp_gate_up_proj_weight"] = layers_9_mlp_gate_up_proj_weight;
  void *layers_9_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_9_mlp_down_proj_weight, 18874368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_mlp_down_proj_weight);
  #endif
  all_tensors["layers_9_mlp_down_proj_weight"] = layers_9_mlp_down_proj_weight;
  void *layers_9_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_9_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_input_layernorm_weight);
  #endif
  all_tensors["layers_9_input_layernorm_weight"] = layers_9_input_layernorm_weight;
  void *layers_9_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_9_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_9_post_attention_layernorm_weight"] = layers_9_post_attention_layernorm_weight;
  void *layers_9_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_9_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_9_pre_feedforward_layernorm_weight"] = layers_9_pre_feedforward_layernorm_weight;
  void *layers_9_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_9_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_9_post_feedforward_layernorm_weight"] = layers_9_post_feedforward_layernorm_weight;
  void *layers_9_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_9_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_9_per_layer_input_gate_weight"] = layers_9_per_layer_input_gate_weight;
  void *layers_9_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_9_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_per_layer_projection_weight);
  #endif
  all_tensors["layers_9_per_layer_projection_weight"] = layers_9_per_layer_projection_weight;
  void *layers_9_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_9_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_9_post_per_layer_input_norm_weight"] = layers_9_post_per_layer_input_norm_weight;
  void *layers_10_self_attn_qkv_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_10_self_attn_qkv_proj_weight, 7864320));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_self_attn_qkv_proj_weight);
  #endif
  all_tensors["layers_10_self_attn_qkv_proj_weight"] = layers_10_self_attn_qkv_proj_weight;
  void *layers_10_self_attn_k_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_10_self_attn_k_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_self_attn_k_norm_weight);
  #endif
  all_tensors["layers_10_self_attn_k_norm_weight"] = layers_10_self_attn_k_norm_weight;
  void *layers_10_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_10_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_10_self_attn_o_proj_weight"] = layers_10_self_attn_o_proj_weight;
  void *layers_10_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_10_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_10_self_attn_q_norm_weight"] = layers_10_self_attn_q_norm_weight;
  void *layers_10_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_10_mlp_gate_up_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_10_mlp_gate_up_proj_weight"] = layers_10_mlp_gate_up_proj_weight;
  void *layers_10_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_10_mlp_down_proj_weight, 18874368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_mlp_down_proj_weight);
  #endif
  all_tensors["layers_10_mlp_down_proj_weight"] = layers_10_mlp_down_proj_weight;
  void *layers_10_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_10_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_input_layernorm_weight);
  #endif
  all_tensors["layers_10_input_layernorm_weight"] = layers_10_input_layernorm_weight;
  void *layers_10_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_10_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_10_post_attention_layernorm_weight"] = layers_10_post_attention_layernorm_weight;
  void *layers_10_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_10_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_10_pre_feedforward_layernorm_weight"] = layers_10_pre_feedforward_layernorm_weight;
  void *layers_10_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_10_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_10_post_feedforward_layernorm_weight"] = layers_10_post_feedforward_layernorm_weight;
  void *layers_10_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_10_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_10_per_layer_input_gate_weight"] = layers_10_per_layer_input_gate_weight;
  void *layers_10_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_10_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_per_layer_projection_weight);
  #endif
  all_tensors["layers_10_per_layer_projection_weight"] = layers_10_per_layer_projection_weight;
  void *layers_10_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_10_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_10_post_per_layer_input_norm_weight"] = layers_10_post_per_layer_input_norm_weight;
  void *layers_11_self_attn_qkv_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_11_self_attn_qkv_proj_weight, 7864320));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_self_attn_qkv_proj_weight);
  #endif
  all_tensors["layers_11_self_attn_qkv_proj_weight"] = layers_11_self_attn_qkv_proj_weight;
  void *layers_11_self_attn_k_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_11_self_attn_k_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_self_attn_k_norm_weight);
  #endif
  all_tensors["layers_11_self_attn_k_norm_weight"] = layers_11_self_attn_k_norm_weight;
  void *layers_11_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_11_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_11_self_attn_o_proj_weight"] = layers_11_self_attn_o_proj_weight;
  void *layers_11_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_11_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_11_self_attn_q_norm_weight"] = layers_11_self_attn_q_norm_weight;
  void *layers_11_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_11_mlp_gate_up_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_11_mlp_gate_up_proj_weight"] = layers_11_mlp_gate_up_proj_weight;
  void *layers_11_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_11_mlp_down_proj_weight, 18874368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_mlp_down_proj_weight);
  #endif
  all_tensors["layers_11_mlp_down_proj_weight"] = layers_11_mlp_down_proj_weight;
  void *layers_11_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_11_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_input_layernorm_weight);
  #endif
  all_tensors["layers_11_input_layernorm_weight"] = layers_11_input_layernorm_weight;
  void *layers_11_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_11_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_11_post_attention_layernorm_weight"] = layers_11_post_attention_layernorm_weight;
  void *layers_11_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_11_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_11_pre_feedforward_layernorm_weight"] = layers_11_pre_feedforward_layernorm_weight;
  void *layers_11_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_11_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_11_post_feedforward_layernorm_weight"] = layers_11_post_feedforward_layernorm_weight;
  void *layers_11_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_11_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_11_per_layer_input_gate_weight"] = layers_11_per_layer_input_gate_weight;
  void *layers_11_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_11_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_per_layer_projection_weight);
  #endif
  all_tensors["layers_11_per_layer_projection_weight"] = layers_11_per_layer_projection_weight;
  void *layers_11_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_11_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_11_post_per_layer_input_norm_weight"] = layers_11_post_per_layer_input_norm_weight;
  void *layers_12_self_attn_qkv_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_12_self_attn_qkv_proj_weight, 7864320));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_self_attn_qkv_proj_weight);
  #endif
  all_tensors["layers_12_self_attn_qkv_proj_weight"] = layers_12_self_attn_qkv_proj_weight;
  void *layers_12_self_attn_k_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_12_self_attn_k_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_self_attn_k_norm_weight);
  #endif
  all_tensors["layers_12_self_attn_k_norm_weight"] = layers_12_self_attn_k_norm_weight;
  void *layers_12_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_12_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_12_self_attn_o_proj_weight"] = layers_12_self_attn_o_proj_weight;
  void *layers_12_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_12_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_12_self_attn_q_norm_weight"] = layers_12_self_attn_q_norm_weight;
  void *layers_12_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_12_mlp_gate_up_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_12_mlp_gate_up_proj_weight"] = layers_12_mlp_gate_up_proj_weight;
  void *layers_12_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_12_mlp_down_proj_weight, 18874368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_mlp_down_proj_weight);
  #endif
  all_tensors["layers_12_mlp_down_proj_weight"] = layers_12_mlp_down_proj_weight;
  void *layers_12_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_12_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_input_layernorm_weight);
  #endif
  all_tensors["layers_12_input_layernorm_weight"] = layers_12_input_layernorm_weight;
  void *layers_12_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_12_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_12_post_attention_layernorm_weight"] = layers_12_post_attention_layernorm_weight;
  void *layers_12_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_12_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_12_pre_feedforward_layernorm_weight"] = layers_12_pre_feedforward_layernorm_weight;
  void *layers_12_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_12_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_12_post_feedforward_layernorm_weight"] = layers_12_post_feedforward_layernorm_weight;
  void *layers_12_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_12_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_12_per_layer_input_gate_weight"] = layers_12_per_layer_input_gate_weight;
  void *layers_12_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_12_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_per_layer_projection_weight);
  #endif
  all_tensors["layers_12_per_layer_projection_weight"] = layers_12_per_layer_projection_weight;
  void *layers_12_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_12_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_12_post_per_layer_input_norm_weight"] = layers_12_post_per_layer_input_norm_weight;
  void *layers_13_self_attn_qkv_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_13_self_attn_qkv_proj_weight, 7864320));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_self_attn_qkv_proj_weight);
  #endif
  all_tensors["layers_13_self_attn_qkv_proj_weight"] = layers_13_self_attn_qkv_proj_weight;
  void *layers_13_self_attn_k_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_13_self_attn_k_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_self_attn_k_norm_weight);
  #endif
  all_tensors["layers_13_self_attn_k_norm_weight"] = layers_13_self_attn_k_norm_weight;
  void *layers_13_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_13_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_13_self_attn_o_proj_weight"] = layers_13_self_attn_o_proj_weight;
  void *layers_13_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_13_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_13_self_attn_q_norm_weight"] = layers_13_self_attn_q_norm_weight;
  void *layers_13_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_13_mlp_gate_up_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_13_mlp_gate_up_proj_weight"] = layers_13_mlp_gate_up_proj_weight;
  void *layers_13_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_13_mlp_down_proj_weight, 18874368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_mlp_down_proj_weight);
  #endif
  all_tensors["layers_13_mlp_down_proj_weight"] = layers_13_mlp_down_proj_weight;
  void *layers_13_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_13_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_input_layernorm_weight);
  #endif
  all_tensors["layers_13_input_layernorm_weight"] = layers_13_input_layernorm_weight;
  void *layers_13_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_13_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_13_post_attention_layernorm_weight"] = layers_13_post_attention_layernorm_weight;
  void *layers_13_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_13_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_13_pre_feedforward_layernorm_weight"] = layers_13_pre_feedforward_layernorm_weight;
  void *layers_13_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_13_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_13_post_feedforward_layernorm_weight"] = layers_13_post_feedforward_layernorm_weight;
  void *layers_13_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_13_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_13_per_layer_input_gate_weight"] = layers_13_per_layer_input_gate_weight;
  void *layers_13_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_13_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_per_layer_projection_weight);
  #endif
  all_tensors["layers_13_per_layer_projection_weight"] = layers_13_per_layer_projection_weight;
  void *layers_13_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_13_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_13_post_per_layer_input_norm_weight"] = layers_13_post_per_layer_input_norm_weight;
  void *layers_14_self_attn_qkv_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_14_self_attn_qkv_proj_weight, 15728640));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_self_attn_qkv_proj_weight);
  #endif
  all_tensors["layers_14_self_attn_qkv_proj_weight"] = layers_14_self_attn_qkv_proj_weight;
  void *layers_14_self_attn_k_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_14_self_attn_k_norm_weight, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_self_attn_k_norm_weight);
  #endif
  all_tensors["layers_14_self_attn_k_norm_weight"] = layers_14_self_attn_k_norm_weight;
  void *layers_14_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_14_self_attn_o_proj_weight, 12582912));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_14_self_attn_o_proj_weight"] = layers_14_self_attn_o_proj_weight;
  void *layers_14_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_14_self_attn_q_norm_weight, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_14_self_attn_q_norm_weight"] = layers_14_self_attn_q_norm_weight;
  void *layers_14_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_14_mlp_gate_up_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_14_mlp_gate_up_proj_weight"] = layers_14_mlp_gate_up_proj_weight;
  void *layers_14_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_14_mlp_down_proj_weight, 18874368));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_mlp_down_proj_weight);
  #endif
  all_tensors["layers_14_mlp_down_proj_weight"] = layers_14_mlp_down_proj_weight;
  void *layers_14_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_14_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_input_layernorm_weight);
  #endif
  all_tensors["layers_14_input_layernorm_weight"] = layers_14_input_layernorm_weight;
  void *layers_14_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_14_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_14_post_attention_layernorm_weight"] = layers_14_post_attention_layernorm_weight;
  void *layers_14_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_14_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_14_pre_feedforward_layernorm_weight"] = layers_14_pre_feedforward_layernorm_weight;
  void *layers_14_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_14_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_14_post_feedforward_layernorm_weight"] = layers_14_post_feedforward_layernorm_weight;
  void *layers_14_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_14_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_14_per_layer_input_gate_weight"] = layers_14_per_layer_input_gate_weight;
  void *layers_14_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_14_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_per_layer_projection_weight);
  #endif
  all_tensors["layers_14_per_layer_projection_weight"] = layers_14_per_layer_projection_weight;
  void *layers_14_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_14_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_14_post_per_layer_input_norm_weight"] = layers_14_post_per_layer_input_norm_weight;
  void *layers_15_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_15_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_15_self_attn_q_proj_weight"] = layers_15_self_attn_q_proj_weight;
  void *layers_15_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_15_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_15_self_attn_o_proj_weight"] = layers_15_self_attn_o_proj_weight;
  void *layers_15_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_15_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_15_self_attn_q_norm_weight"] = layers_15_self_attn_q_norm_weight;
  void *layers_15_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_15_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_15_mlp_gate_up_proj_weight"] = layers_15_mlp_gate_up_proj_weight;
  void *layers_15_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_15_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_mlp_down_proj_weight);
  #endif
  all_tensors["layers_15_mlp_down_proj_weight"] = layers_15_mlp_down_proj_weight;
  void *layers_15_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_15_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_input_layernorm_weight);
  #endif
  all_tensors["layers_15_input_layernorm_weight"] = layers_15_input_layernorm_weight;
  void *layers_15_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_15_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_15_post_attention_layernorm_weight"] = layers_15_post_attention_layernorm_weight;
  void *layers_15_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_15_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_15_pre_feedforward_layernorm_weight"] = layers_15_pre_feedforward_layernorm_weight;
  void *layers_15_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_15_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_15_post_feedforward_layernorm_weight"] = layers_15_post_feedforward_layernorm_weight;
  void *layers_15_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_15_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_15_per_layer_input_gate_weight"] = layers_15_per_layer_input_gate_weight;
  void *layers_15_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_15_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_per_layer_projection_weight);
  #endif
  all_tensors["layers_15_per_layer_projection_weight"] = layers_15_per_layer_projection_weight;
  void *layers_15_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_15_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_15_post_per_layer_input_norm_weight"] = layers_15_post_per_layer_input_norm_weight;
  void *layers_16_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_16_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_16_self_attn_q_proj_weight"] = layers_16_self_attn_q_proj_weight;
  void *layers_16_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_16_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_16_self_attn_o_proj_weight"] = layers_16_self_attn_o_proj_weight;
  void *layers_16_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_16_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_16_self_attn_q_norm_weight"] = layers_16_self_attn_q_norm_weight;
  void *layers_16_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_16_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_16_mlp_gate_up_proj_weight"] = layers_16_mlp_gate_up_proj_weight;
  void *layers_16_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_16_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_mlp_down_proj_weight);
  #endif
  all_tensors["layers_16_mlp_down_proj_weight"] = layers_16_mlp_down_proj_weight;
  void *layers_16_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_16_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_input_layernorm_weight);
  #endif
  all_tensors["layers_16_input_layernorm_weight"] = layers_16_input_layernorm_weight;
  void *layers_16_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_16_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_16_post_attention_layernorm_weight"] = layers_16_post_attention_layernorm_weight;
  void *layers_16_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_16_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_16_pre_feedforward_layernorm_weight"] = layers_16_pre_feedforward_layernorm_weight;
  void *layers_16_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_16_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_16_post_feedforward_layernorm_weight"] = layers_16_post_feedforward_layernorm_weight;
  void *layers_16_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_16_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_16_per_layer_input_gate_weight"] = layers_16_per_layer_input_gate_weight;
  void *layers_16_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_16_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_per_layer_projection_weight);
  #endif
  all_tensors["layers_16_per_layer_projection_weight"] = layers_16_per_layer_projection_weight;
  void *layers_16_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_16_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_16_post_per_layer_input_norm_weight"] = layers_16_post_per_layer_input_norm_weight;
  void *layers_17_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_17_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_17_self_attn_q_proj_weight"] = layers_17_self_attn_q_proj_weight;
  void *layers_17_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_17_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_17_self_attn_o_proj_weight"] = layers_17_self_attn_o_proj_weight;
  void *layers_17_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_17_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_17_self_attn_q_norm_weight"] = layers_17_self_attn_q_norm_weight;
  void *layers_17_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_17_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_17_mlp_gate_up_proj_weight"] = layers_17_mlp_gate_up_proj_weight;
  void *layers_17_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_17_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_mlp_down_proj_weight);
  #endif
  all_tensors["layers_17_mlp_down_proj_weight"] = layers_17_mlp_down_proj_weight;
  void *layers_17_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_17_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_input_layernorm_weight);
  #endif
  all_tensors["layers_17_input_layernorm_weight"] = layers_17_input_layernorm_weight;
  void *layers_17_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_17_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_17_post_attention_layernorm_weight"] = layers_17_post_attention_layernorm_weight;
  void *layers_17_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_17_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_17_pre_feedforward_layernorm_weight"] = layers_17_pre_feedforward_layernorm_weight;
  void *layers_17_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_17_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_17_post_feedforward_layernorm_weight"] = layers_17_post_feedforward_layernorm_weight;
  void *layers_17_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_17_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_17_per_layer_input_gate_weight"] = layers_17_per_layer_input_gate_weight;
  void *layers_17_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_17_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_per_layer_projection_weight);
  #endif
  all_tensors["layers_17_per_layer_projection_weight"] = layers_17_per_layer_projection_weight;
  void *layers_17_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_17_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_17_post_per_layer_input_norm_weight"] = layers_17_post_per_layer_input_norm_weight;
  void *layers_18_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_18_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_18_self_attn_q_proj_weight"] = layers_18_self_attn_q_proj_weight;
  void *layers_18_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_18_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_18_self_attn_o_proj_weight"] = layers_18_self_attn_o_proj_weight;
  void *layers_18_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_18_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_18_self_attn_q_norm_weight"] = layers_18_self_attn_q_norm_weight;
  void *layers_18_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_18_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_18_mlp_gate_up_proj_weight"] = layers_18_mlp_gate_up_proj_weight;
  void *layers_18_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_18_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_mlp_down_proj_weight);
  #endif
  all_tensors["layers_18_mlp_down_proj_weight"] = layers_18_mlp_down_proj_weight;
  void *layers_18_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_18_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_input_layernorm_weight);
  #endif
  all_tensors["layers_18_input_layernorm_weight"] = layers_18_input_layernorm_weight;
  void *layers_18_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_18_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_18_post_attention_layernorm_weight"] = layers_18_post_attention_layernorm_weight;
  void *layers_18_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_18_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_18_pre_feedforward_layernorm_weight"] = layers_18_pre_feedforward_layernorm_weight;
  void *layers_18_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_18_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_18_post_feedforward_layernorm_weight"] = layers_18_post_feedforward_layernorm_weight;
  void *layers_18_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_18_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_18_per_layer_input_gate_weight"] = layers_18_per_layer_input_gate_weight;
  void *layers_18_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_18_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_per_layer_projection_weight);
  #endif
  all_tensors["layers_18_per_layer_projection_weight"] = layers_18_per_layer_projection_weight;
  void *layers_18_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_18_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_18_post_per_layer_input_norm_weight"] = layers_18_post_per_layer_input_norm_weight;
  void *layers_19_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_19_self_attn_q_proj_weight, 12582912));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_19_self_attn_q_proj_weight"] = layers_19_self_attn_q_proj_weight;
  void *layers_19_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_19_self_attn_o_proj_weight, 12582912));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_19_self_attn_o_proj_weight"] = layers_19_self_attn_o_proj_weight;
  void *layers_19_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_19_self_attn_q_norm_weight, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_19_self_attn_q_norm_weight"] = layers_19_self_attn_q_norm_weight;
  void *layers_19_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_19_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_19_mlp_gate_up_proj_weight"] = layers_19_mlp_gate_up_proj_weight;
  void *layers_19_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_19_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_mlp_down_proj_weight);
  #endif
  all_tensors["layers_19_mlp_down_proj_weight"] = layers_19_mlp_down_proj_weight;
  void *layers_19_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_19_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_input_layernorm_weight);
  #endif
  all_tensors["layers_19_input_layernorm_weight"] = layers_19_input_layernorm_weight;
  void *layers_19_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_19_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_19_post_attention_layernorm_weight"] = layers_19_post_attention_layernorm_weight;
  void *layers_19_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_19_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_19_pre_feedforward_layernorm_weight"] = layers_19_pre_feedforward_layernorm_weight;
  void *layers_19_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_19_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_19_post_feedforward_layernorm_weight"] = layers_19_post_feedforward_layernorm_weight;
  void *layers_19_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_19_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_19_per_layer_input_gate_weight"] = layers_19_per_layer_input_gate_weight;
  void *layers_19_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_19_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_per_layer_projection_weight);
  #endif
  all_tensors["layers_19_per_layer_projection_weight"] = layers_19_per_layer_projection_weight;
  void *layers_19_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_19_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_19_post_per_layer_input_norm_weight"] = layers_19_post_per_layer_input_norm_weight;
  void *layers_20_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_20_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_20_self_attn_q_proj_weight"] = layers_20_self_attn_q_proj_weight;
  void *layers_20_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_20_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_20_self_attn_o_proj_weight"] = layers_20_self_attn_o_proj_weight;
  void *layers_20_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_20_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_20_self_attn_q_norm_weight"] = layers_20_self_attn_q_norm_weight;
  void *layers_20_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_20_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_20_mlp_gate_up_proj_weight"] = layers_20_mlp_gate_up_proj_weight;
  void *layers_20_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_20_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_mlp_down_proj_weight);
  #endif
  all_tensors["layers_20_mlp_down_proj_weight"] = layers_20_mlp_down_proj_weight;
  void *layers_20_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_20_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_input_layernorm_weight);
  #endif
  all_tensors["layers_20_input_layernorm_weight"] = layers_20_input_layernorm_weight;
  void *layers_20_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_20_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_20_post_attention_layernorm_weight"] = layers_20_post_attention_layernorm_weight;
  void *layers_20_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_20_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_20_pre_feedforward_layernorm_weight"] = layers_20_pre_feedforward_layernorm_weight;
  void *layers_20_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_20_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_20_post_feedforward_layernorm_weight"] = layers_20_post_feedforward_layernorm_weight;
  void *layers_20_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_20_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_20_per_layer_input_gate_weight"] = layers_20_per_layer_input_gate_weight;
  void *layers_20_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_20_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_per_layer_projection_weight);
  #endif
  all_tensors["layers_20_per_layer_projection_weight"] = layers_20_per_layer_projection_weight;
  void *layers_20_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_20_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_20_post_per_layer_input_norm_weight"] = layers_20_post_per_layer_input_norm_weight;
  void *layers_21_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_21_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_21_self_attn_q_proj_weight"] = layers_21_self_attn_q_proj_weight;
  void *layers_21_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_21_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_21_self_attn_o_proj_weight"] = layers_21_self_attn_o_proj_weight;
  void *layers_21_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_21_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_21_self_attn_q_norm_weight"] = layers_21_self_attn_q_norm_weight;
  void *layers_21_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_21_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_21_mlp_gate_up_proj_weight"] = layers_21_mlp_gate_up_proj_weight;
  void *layers_21_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_21_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_mlp_down_proj_weight);
  #endif
  all_tensors["layers_21_mlp_down_proj_weight"] = layers_21_mlp_down_proj_weight;
  void *layers_21_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_21_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_input_layernorm_weight);
  #endif
  all_tensors["layers_21_input_layernorm_weight"] = layers_21_input_layernorm_weight;
  void *layers_21_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_21_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_21_post_attention_layernorm_weight"] = layers_21_post_attention_layernorm_weight;
  void *layers_21_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_21_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_21_pre_feedforward_layernorm_weight"] = layers_21_pre_feedforward_layernorm_weight;
  void *layers_21_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_21_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_21_post_feedforward_layernorm_weight"] = layers_21_post_feedforward_layernorm_weight;
  void *layers_21_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_21_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_21_per_layer_input_gate_weight"] = layers_21_per_layer_input_gate_weight;
  void *layers_21_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_21_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_per_layer_projection_weight);
  #endif
  all_tensors["layers_21_per_layer_projection_weight"] = layers_21_per_layer_projection_weight;
  void *layers_21_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_21_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_21_post_per_layer_input_norm_weight"] = layers_21_post_per_layer_input_norm_weight;
  void *layers_22_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_22_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_22_self_attn_q_proj_weight"] = layers_22_self_attn_q_proj_weight;
  void *layers_22_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_22_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_22_self_attn_o_proj_weight"] = layers_22_self_attn_o_proj_weight;
  void *layers_22_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_22_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_22_self_attn_q_norm_weight"] = layers_22_self_attn_q_norm_weight;
  void *layers_22_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_22_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_22_mlp_gate_up_proj_weight"] = layers_22_mlp_gate_up_proj_weight;
  void *layers_22_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_22_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_mlp_down_proj_weight);
  #endif
  all_tensors["layers_22_mlp_down_proj_weight"] = layers_22_mlp_down_proj_weight;
  void *layers_22_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_22_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_input_layernorm_weight);
  #endif
  all_tensors["layers_22_input_layernorm_weight"] = layers_22_input_layernorm_weight;
  void *layers_22_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_22_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_22_post_attention_layernorm_weight"] = layers_22_post_attention_layernorm_weight;
  void *layers_22_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_22_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_22_pre_feedforward_layernorm_weight"] = layers_22_pre_feedforward_layernorm_weight;
  void *layers_22_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_22_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_22_post_feedforward_layernorm_weight"] = layers_22_post_feedforward_layernorm_weight;
  void *layers_22_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_22_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_22_per_layer_input_gate_weight"] = layers_22_per_layer_input_gate_weight;
  void *layers_22_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_22_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_per_layer_projection_weight);
  #endif
  all_tensors["layers_22_per_layer_projection_weight"] = layers_22_per_layer_projection_weight;
  void *layers_22_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_22_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_22_post_per_layer_input_norm_weight"] = layers_22_post_per_layer_input_norm_weight;
  void *layers_23_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_23_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_23_self_attn_q_proj_weight"] = layers_23_self_attn_q_proj_weight;
  void *layers_23_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_23_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_23_self_attn_o_proj_weight"] = layers_23_self_attn_o_proj_weight;
  void *layers_23_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_23_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_23_self_attn_q_norm_weight"] = layers_23_self_attn_q_norm_weight;
  void *layers_23_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_23_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_23_mlp_gate_up_proj_weight"] = layers_23_mlp_gate_up_proj_weight;
  void *layers_23_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_23_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_mlp_down_proj_weight);
  #endif
  all_tensors["layers_23_mlp_down_proj_weight"] = layers_23_mlp_down_proj_weight;
  void *layers_23_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_23_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_input_layernorm_weight);
  #endif
  all_tensors["layers_23_input_layernorm_weight"] = layers_23_input_layernorm_weight;
  void *layers_23_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_23_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_23_post_attention_layernorm_weight"] = layers_23_post_attention_layernorm_weight;
  void *layers_23_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_23_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_23_pre_feedforward_layernorm_weight"] = layers_23_pre_feedforward_layernorm_weight;
  void *layers_23_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_23_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_23_post_feedforward_layernorm_weight"] = layers_23_post_feedforward_layernorm_weight;
  void *layers_23_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_23_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_23_per_layer_input_gate_weight"] = layers_23_per_layer_input_gate_weight;
  void *layers_23_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_23_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_per_layer_projection_weight);
  #endif
  all_tensors["layers_23_per_layer_projection_weight"] = layers_23_per_layer_projection_weight;
  void *layers_23_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_23_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_23_post_per_layer_input_norm_weight"] = layers_23_post_per_layer_input_norm_weight;
  void *layers_24_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_24_self_attn_q_proj_weight, 12582912));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_24_self_attn_q_proj_weight"] = layers_24_self_attn_q_proj_weight;
  void *layers_24_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_24_self_attn_o_proj_weight, 12582912));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_24_self_attn_o_proj_weight"] = layers_24_self_attn_o_proj_weight;
  void *layers_24_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_24_self_attn_q_norm_weight, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_24_self_attn_q_norm_weight"] = layers_24_self_attn_q_norm_weight;
  void *layers_24_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_24_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_24_mlp_gate_up_proj_weight"] = layers_24_mlp_gate_up_proj_weight;
  void *layers_24_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_24_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_mlp_down_proj_weight);
  #endif
  all_tensors["layers_24_mlp_down_proj_weight"] = layers_24_mlp_down_proj_weight;
  void *layers_24_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_24_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_input_layernorm_weight);
  #endif
  all_tensors["layers_24_input_layernorm_weight"] = layers_24_input_layernorm_weight;
  void *layers_24_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_24_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_24_post_attention_layernorm_weight"] = layers_24_post_attention_layernorm_weight;
  void *layers_24_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_24_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_24_pre_feedforward_layernorm_weight"] = layers_24_pre_feedforward_layernorm_weight;
  void *layers_24_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_24_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_24_post_feedforward_layernorm_weight"] = layers_24_post_feedforward_layernorm_weight;
  void *layers_24_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_24_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_24_per_layer_input_gate_weight"] = layers_24_per_layer_input_gate_weight;
  void *layers_24_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_24_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_per_layer_projection_weight);
  #endif
  all_tensors["layers_24_per_layer_projection_weight"] = layers_24_per_layer_projection_weight;
  void *layers_24_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_24_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_24_post_per_layer_input_norm_weight"] = layers_24_post_per_layer_input_norm_weight;
  void *layers_25_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_25_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_25_self_attn_q_proj_weight"] = layers_25_self_attn_q_proj_weight;
  void *layers_25_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_25_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_25_self_attn_o_proj_weight"] = layers_25_self_attn_o_proj_weight;
  void *layers_25_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_25_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_25_self_attn_q_norm_weight"] = layers_25_self_attn_q_norm_weight;
  void *layers_25_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_25_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_25_mlp_gate_up_proj_weight"] = layers_25_mlp_gate_up_proj_weight;
  void *layers_25_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_25_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_mlp_down_proj_weight);
  #endif
  all_tensors["layers_25_mlp_down_proj_weight"] = layers_25_mlp_down_proj_weight;
  void *layers_25_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_25_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_input_layernorm_weight);
  #endif
  all_tensors["layers_25_input_layernorm_weight"] = layers_25_input_layernorm_weight;
  void *layers_25_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_25_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_25_post_attention_layernorm_weight"] = layers_25_post_attention_layernorm_weight;
  void *layers_25_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_25_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_25_pre_feedforward_layernorm_weight"] = layers_25_pre_feedforward_layernorm_weight;
  void *layers_25_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_25_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_25_post_feedforward_layernorm_weight"] = layers_25_post_feedforward_layernorm_weight;
  void *layers_25_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_25_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_25_per_layer_input_gate_weight"] = layers_25_per_layer_input_gate_weight;
  void *layers_25_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_25_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_per_layer_projection_weight);
  #endif
  all_tensors["layers_25_per_layer_projection_weight"] = layers_25_per_layer_projection_weight;
  void *layers_25_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_25_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_25_post_per_layer_input_norm_weight"] = layers_25_post_per_layer_input_norm_weight;
  void *layers_26_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_26_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_26_self_attn_q_proj_weight"] = layers_26_self_attn_q_proj_weight;
  void *layers_26_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_26_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_26_self_attn_o_proj_weight"] = layers_26_self_attn_o_proj_weight;
  void *layers_26_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_26_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_26_self_attn_q_norm_weight"] = layers_26_self_attn_q_norm_weight;
  void *layers_26_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_26_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_26_mlp_gate_up_proj_weight"] = layers_26_mlp_gate_up_proj_weight;
  void *layers_26_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_26_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_mlp_down_proj_weight);
  #endif
  all_tensors["layers_26_mlp_down_proj_weight"] = layers_26_mlp_down_proj_weight;
  void *layers_26_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_26_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_input_layernorm_weight);
  #endif
  all_tensors["layers_26_input_layernorm_weight"] = layers_26_input_layernorm_weight;
  void *layers_26_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_26_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_26_post_attention_layernorm_weight"] = layers_26_post_attention_layernorm_weight;
  void *layers_26_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_26_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_26_pre_feedforward_layernorm_weight"] = layers_26_pre_feedforward_layernorm_weight;
  void *layers_26_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_26_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_26_post_feedforward_layernorm_weight"] = layers_26_post_feedforward_layernorm_weight;
  void *layers_26_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_26_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_26_per_layer_input_gate_weight"] = layers_26_per_layer_input_gate_weight;
  void *layers_26_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_26_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_per_layer_projection_weight);
  #endif
  all_tensors["layers_26_per_layer_projection_weight"] = layers_26_per_layer_projection_weight;
  void *layers_26_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_26_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_26_post_per_layer_input_norm_weight"] = layers_26_post_per_layer_input_norm_weight;
  void *layers_27_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_27_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_27_self_attn_q_proj_weight"] = layers_27_self_attn_q_proj_weight;
  void *layers_27_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_27_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_27_self_attn_o_proj_weight"] = layers_27_self_attn_o_proj_weight;
  void *layers_27_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_27_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_27_self_attn_q_norm_weight"] = layers_27_self_attn_q_norm_weight;
  void *layers_27_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_27_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_27_mlp_gate_up_proj_weight"] = layers_27_mlp_gate_up_proj_weight;
  void *layers_27_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_27_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_mlp_down_proj_weight);
  #endif
  all_tensors["layers_27_mlp_down_proj_weight"] = layers_27_mlp_down_proj_weight;
  void *layers_27_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_27_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_input_layernorm_weight);
  #endif
  all_tensors["layers_27_input_layernorm_weight"] = layers_27_input_layernorm_weight;
  void *layers_27_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_27_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_27_post_attention_layernorm_weight"] = layers_27_post_attention_layernorm_weight;
  void *layers_27_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_27_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_27_pre_feedforward_layernorm_weight"] = layers_27_pre_feedforward_layernorm_weight;
  void *layers_27_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_27_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_27_post_feedforward_layernorm_weight"] = layers_27_post_feedforward_layernorm_weight;
  void *layers_27_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_27_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_27_per_layer_input_gate_weight"] = layers_27_per_layer_input_gate_weight;
  void *layers_27_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_27_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_per_layer_projection_weight);
  #endif
  all_tensors["layers_27_per_layer_projection_weight"] = layers_27_per_layer_projection_weight;
  void *layers_27_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_27_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_27_post_per_layer_input_norm_weight"] = layers_27_post_per_layer_input_norm_weight;
  void *layers_28_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_28_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_28_self_attn_q_proj_weight"] = layers_28_self_attn_q_proj_weight;
  void *layers_28_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_28_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_28_self_attn_o_proj_weight"] = layers_28_self_attn_o_proj_weight;
  void *layers_28_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_28_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_28_self_attn_q_norm_weight"] = layers_28_self_attn_q_norm_weight;
  void *layers_28_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_28_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_28_mlp_gate_up_proj_weight"] = layers_28_mlp_gate_up_proj_weight;
  void *layers_28_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_28_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_mlp_down_proj_weight);
  #endif
  all_tensors["layers_28_mlp_down_proj_weight"] = layers_28_mlp_down_proj_weight;
  void *layers_28_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_28_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_input_layernorm_weight);
  #endif
  all_tensors["layers_28_input_layernorm_weight"] = layers_28_input_layernorm_weight;
  void *layers_28_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_28_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_28_post_attention_layernorm_weight"] = layers_28_post_attention_layernorm_weight;
  void *layers_28_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_28_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_28_pre_feedforward_layernorm_weight"] = layers_28_pre_feedforward_layernorm_weight;
  void *layers_28_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_28_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_28_post_feedforward_layernorm_weight"] = layers_28_post_feedforward_layernorm_weight;
  void *layers_28_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_28_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_28_per_layer_input_gate_weight"] = layers_28_per_layer_input_gate_weight;
  void *layers_28_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_28_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_per_layer_projection_weight);
  #endif
  all_tensors["layers_28_per_layer_projection_weight"] = layers_28_per_layer_projection_weight;
  void *layers_28_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_28_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_28_post_per_layer_input_norm_weight"] = layers_28_post_per_layer_input_norm_weight;
  void *layers_29_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_29_self_attn_q_proj_weight, 12582912));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_29_self_attn_q_proj_weight"] = layers_29_self_attn_q_proj_weight;
  void *layers_29_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_29_self_attn_o_proj_weight, 12582912));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_29_self_attn_o_proj_weight"] = layers_29_self_attn_o_proj_weight;
  void *layers_29_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_29_self_attn_q_norm_weight, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_29_self_attn_q_norm_weight"] = layers_29_self_attn_q_norm_weight;
  void *layers_29_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_29_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_29_mlp_gate_up_proj_weight"] = layers_29_mlp_gate_up_proj_weight;
  void *layers_29_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_29_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_mlp_down_proj_weight);
  #endif
  all_tensors["layers_29_mlp_down_proj_weight"] = layers_29_mlp_down_proj_weight;
  void *layers_29_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_29_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_input_layernorm_weight);
  #endif
  all_tensors["layers_29_input_layernorm_weight"] = layers_29_input_layernorm_weight;
  void *layers_29_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_29_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_29_post_attention_layernorm_weight"] = layers_29_post_attention_layernorm_weight;
  void *layers_29_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_29_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_29_pre_feedforward_layernorm_weight"] = layers_29_pre_feedforward_layernorm_weight;
  void *layers_29_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_29_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_29_post_feedforward_layernorm_weight"] = layers_29_post_feedforward_layernorm_weight;
  void *layers_29_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_29_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_29_per_layer_input_gate_weight"] = layers_29_per_layer_input_gate_weight;
  void *layers_29_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_29_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_per_layer_projection_weight);
  #endif
  all_tensors["layers_29_per_layer_projection_weight"] = layers_29_per_layer_projection_weight;
  void *layers_29_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_29_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_29_post_per_layer_input_norm_weight"] = layers_29_post_per_layer_input_norm_weight;
  void *layers_30_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_30_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_30_self_attn_q_proj_weight"] = layers_30_self_attn_q_proj_weight;
  void *layers_30_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_30_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_30_self_attn_o_proj_weight"] = layers_30_self_attn_o_proj_weight;
  void *layers_30_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_30_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_30_self_attn_q_norm_weight"] = layers_30_self_attn_q_norm_weight;
  void *layers_30_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_30_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_30_mlp_gate_up_proj_weight"] = layers_30_mlp_gate_up_proj_weight;
  void *layers_30_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_30_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_mlp_down_proj_weight);
  #endif
  all_tensors["layers_30_mlp_down_proj_weight"] = layers_30_mlp_down_proj_weight;
  void *layers_30_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_30_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_input_layernorm_weight);
  #endif
  all_tensors["layers_30_input_layernorm_weight"] = layers_30_input_layernorm_weight;
  void *layers_30_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_30_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_30_post_attention_layernorm_weight"] = layers_30_post_attention_layernorm_weight;
  void *layers_30_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_30_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_30_pre_feedforward_layernorm_weight"] = layers_30_pre_feedforward_layernorm_weight;
  void *layers_30_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_30_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_30_post_feedforward_layernorm_weight"] = layers_30_post_feedforward_layernorm_weight;
  void *layers_30_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_30_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_30_per_layer_input_gate_weight"] = layers_30_per_layer_input_gate_weight;
  void *layers_30_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_30_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_per_layer_projection_weight);
  #endif
  all_tensors["layers_30_per_layer_projection_weight"] = layers_30_per_layer_projection_weight;
  void *layers_30_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_30_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_30_post_per_layer_input_norm_weight"] = layers_30_post_per_layer_input_norm_weight;
  void *layers_31_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_31_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_31_self_attn_q_proj_weight"] = layers_31_self_attn_q_proj_weight;
  void *layers_31_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_31_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_31_self_attn_o_proj_weight"] = layers_31_self_attn_o_proj_weight;
  void *layers_31_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_31_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_31_self_attn_q_norm_weight"] = layers_31_self_attn_q_norm_weight;
  void *layers_31_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_31_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_31_mlp_gate_up_proj_weight"] = layers_31_mlp_gate_up_proj_weight;
  void *layers_31_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_31_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_mlp_down_proj_weight);
  #endif
  all_tensors["layers_31_mlp_down_proj_weight"] = layers_31_mlp_down_proj_weight;
  void *layers_31_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_31_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_input_layernorm_weight);
  #endif
  all_tensors["layers_31_input_layernorm_weight"] = layers_31_input_layernorm_weight;
  void *layers_31_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_31_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_31_post_attention_layernorm_weight"] = layers_31_post_attention_layernorm_weight;
  void *layers_31_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_31_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_31_pre_feedforward_layernorm_weight"] = layers_31_pre_feedforward_layernorm_weight;
  void *layers_31_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_31_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_31_post_feedforward_layernorm_weight"] = layers_31_post_feedforward_layernorm_weight;
  void *layers_31_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_31_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_31_per_layer_input_gate_weight"] = layers_31_per_layer_input_gate_weight;
  void *layers_31_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_31_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_per_layer_projection_weight);
  #endif
  all_tensors["layers_31_per_layer_projection_weight"] = layers_31_per_layer_projection_weight;
  void *layers_31_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_31_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_31_post_per_layer_input_norm_weight"] = layers_31_post_per_layer_input_norm_weight;
  void *layers_32_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_32_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_32_self_attn_q_proj_weight"] = layers_32_self_attn_q_proj_weight;
  void *layers_32_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_32_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_32_self_attn_o_proj_weight"] = layers_32_self_attn_o_proj_weight;
  void *layers_32_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_32_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_32_self_attn_q_norm_weight"] = layers_32_self_attn_q_norm_weight;
  void *layers_32_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_32_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_32_mlp_gate_up_proj_weight"] = layers_32_mlp_gate_up_proj_weight;
  void *layers_32_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_32_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_mlp_down_proj_weight);
  #endif
  all_tensors["layers_32_mlp_down_proj_weight"] = layers_32_mlp_down_proj_weight;
  void *layers_32_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_32_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_input_layernorm_weight);
  #endif
  all_tensors["layers_32_input_layernorm_weight"] = layers_32_input_layernorm_weight;
  void *layers_32_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_32_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_32_post_attention_layernorm_weight"] = layers_32_post_attention_layernorm_weight;
  void *layers_32_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_32_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_32_pre_feedforward_layernorm_weight"] = layers_32_pre_feedforward_layernorm_weight;
  void *layers_32_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_32_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_32_post_feedforward_layernorm_weight"] = layers_32_post_feedforward_layernorm_weight;
  void *layers_32_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_32_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_32_per_layer_input_gate_weight"] = layers_32_per_layer_input_gate_weight;
  void *layers_32_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_32_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_per_layer_projection_weight);
  #endif
  all_tensors["layers_32_per_layer_projection_weight"] = layers_32_per_layer_projection_weight;
  void *layers_32_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_32_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_32_post_per_layer_input_norm_weight"] = layers_32_post_per_layer_input_norm_weight;
  void *layers_33_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_33_self_attn_q_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_33_self_attn_q_proj_weight"] = layers_33_self_attn_q_proj_weight;
  void *layers_33_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_33_self_attn_o_proj_weight, 6291456));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_33_self_attn_o_proj_weight"] = layers_33_self_attn_o_proj_weight;
  void *layers_33_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_33_self_attn_q_norm_weight, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_33_self_attn_q_norm_weight"] = layers_33_self_attn_q_norm_weight;
  void *layers_33_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_33_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_33_mlp_gate_up_proj_weight"] = layers_33_mlp_gate_up_proj_weight;
  void *layers_33_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_33_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_mlp_down_proj_weight);
  #endif
  all_tensors["layers_33_mlp_down_proj_weight"] = layers_33_mlp_down_proj_weight;
  void *layers_33_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_33_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_input_layernorm_weight);
  #endif
  all_tensors["layers_33_input_layernorm_weight"] = layers_33_input_layernorm_weight;
  void *layers_33_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_33_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_33_post_attention_layernorm_weight"] = layers_33_post_attention_layernorm_weight;
  void *layers_33_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_33_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_33_pre_feedforward_layernorm_weight"] = layers_33_pre_feedforward_layernorm_weight;
  void *layers_33_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_33_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_33_post_feedforward_layernorm_weight"] = layers_33_post_feedforward_layernorm_weight;
  void *layers_33_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_33_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_33_per_layer_input_gate_weight"] = layers_33_per_layer_input_gate_weight;
  void *layers_33_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_33_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_per_layer_projection_weight);
  #endif
  all_tensors["layers_33_per_layer_projection_weight"] = layers_33_per_layer_projection_weight;
  void *layers_33_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_33_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_33_post_per_layer_input_norm_weight"] = layers_33_post_per_layer_input_norm_weight;
  void *layers_34_self_attn_q_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_34_self_attn_q_proj_weight, 12582912));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_self_attn_q_proj_weight);
  #endif
  all_tensors["layers_34_self_attn_q_proj_weight"] = layers_34_self_attn_q_proj_weight;
  void *layers_34_self_attn_o_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_34_self_attn_o_proj_weight, 12582912));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_self_attn_o_proj_weight);
  #endif
  all_tensors["layers_34_self_attn_o_proj_weight"] = layers_34_self_attn_o_proj_weight;
  void *layers_34_self_attn_q_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_34_self_attn_q_norm_weight, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_self_attn_q_norm_weight);
  #endif
  all_tensors["layers_34_self_attn_q_norm_weight"] = layers_34_self_attn_q_norm_weight;
  void *layers_34_mlp_gate_up_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_34_mlp_gate_up_proj_weight, 75497472));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_mlp_gate_up_proj_weight);
  #endif
  all_tensors["layers_34_mlp_gate_up_proj_weight"] = layers_34_mlp_gate_up_proj_weight;
  void *layers_34_mlp_down_proj_weight;
  CUDA_CHECK(cudaMalloc(&layers_34_mlp_down_proj_weight, 37748736));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_mlp_down_proj_weight);
  #endif
  all_tensors["layers_34_mlp_down_proj_weight"] = layers_34_mlp_down_proj_weight;
  void *layers_34_input_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_34_input_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_input_layernorm_weight);
  #endif
  all_tensors["layers_34_input_layernorm_weight"] = layers_34_input_layernorm_weight;
  void *layers_34_post_attention_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_34_post_attention_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_post_attention_layernorm_weight);
  #endif
  all_tensors["layers_34_post_attention_layernorm_weight"] = layers_34_post_attention_layernorm_weight;
  void *layers_34_pre_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_34_pre_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_pre_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_34_pre_feedforward_layernorm_weight"] = layers_34_pre_feedforward_layernorm_weight;
  void *layers_34_post_feedforward_layernorm_weight;
  CUDA_CHECK(cudaMalloc(&layers_34_post_feedforward_layernorm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_post_feedforward_layernorm_weight);
  #endif
  all_tensors["layers_34_post_feedforward_layernorm_weight"] = layers_34_post_feedforward_layernorm_weight;
  void *layers_34_per_layer_input_gate_weight;
  CUDA_CHECK(cudaMalloc(&layers_34_per_layer_input_gate_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_per_layer_input_gate_weight);
  #endif
  all_tensors["layers_34_per_layer_input_gate_weight"] = layers_34_per_layer_input_gate_weight;
  void *layers_34_per_layer_projection_weight;
  CUDA_CHECK(cudaMalloc(&layers_34_per_layer_projection_weight, 786432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_per_layer_projection_weight);
  #endif
  all_tensors["layers_34_per_layer_projection_weight"] = layers_34_per_layer_projection_weight;
  void *layers_34_post_per_layer_input_norm_weight;
  CUDA_CHECK(cudaMalloc(&layers_34_post_per_layer_input_norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_post_per_layer_input_norm_weight);
  #endif
  all_tensors["layers_34_post_per_layer_input_norm_weight"] = layers_34_post_per_layer_input_norm_weight;
  void *norm_weight;
  CUDA_CHECK(cudaMalloc(&norm_weight, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(norm_weight);
  #endif
  all_tensors["norm_weight"] = norm_weight;
  void *embed_scale_per_layer;
  CUDA_CHECK(cudaMalloc(&embed_scale_per_layer, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(embed_scale_per_layer);
  #endif
  all_tensors["embed_scale_per_layer"] = embed_scale_per_layer;
  void *per_layer_input_scale;
  CUDA_CHECK(cudaMalloc(&per_layer_input_scale, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(per_layer_input_scale);
  #endif
  all_tensors["per_layer_input_scale"] = per_layer_input_scale;
  void *per_layer_projection_scale;
  CUDA_CHECK(cudaMalloc(&per_layer_projection_scale, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(per_layer_projection_scale);
  #endif
  all_tensors["per_layer_projection_scale"] = per_layer_projection_scale;
  void *normalizer;
  CUDA_CHECK(cudaMalloc(&normalizer, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(normalizer);
  #endif
  all_tensors["normalizer"] = normalizer;
  void *layers_0_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_0_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_layer_scalar);
  #endif
  all_tensors["layers_0_layer_scalar"] = layers_0_layer_scalar;
  void *layers_0_self_attn_rotary_emb_cos_sin_cache;
  CUDA_CHECK(cudaMalloc(&layers_0_self_attn_rotary_emb_cos_sin_cache, 67108864));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_self_attn_rotary_emb_cos_sin_cache);
  #endif
  all_tensors["layers_0_self_attn_rotary_emb_cos_sin_cache"] = layers_0_self_attn_rotary_emb_cos_sin_cache;
  void *layers_1_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_1_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_layer_scalar);
  #endif
  all_tensors["layers_1_layer_scalar"] = layers_1_layer_scalar;
  void *layers_2_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_2_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_layer_scalar);
  #endif
  all_tensors["layers_2_layer_scalar"] = layers_2_layer_scalar;
  void *layers_3_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_3_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_layer_scalar);
  #endif
  all_tensors["layers_3_layer_scalar"] = layers_3_layer_scalar;
  void *layers_4_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_4_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_layer_scalar);
  #endif
  all_tensors["layers_4_layer_scalar"] = layers_4_layer_scalar;
  void *layers_4_self_attn_rotary_emb_cos_sin_cache;
  CUDA_CHECK(cudaMalloc(&layers_4_self_attn_rotary_emb_cos_sin_cache, 134217728));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_self_attn_rotary_emb_cos_sin_cache);
  #endif
  all_tensors["layers_4_self_attn_rotary_emb_cos_sin_cache"] = layers_4_self_attn_rotary_emb_cos_sin_cache;
  void *layers_5_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_5_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_layer_scalar);
  #endif
  all_tensors["layers_5_layer_scalar"] = layers_5_layer_scalar;
  void *layers_6_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_6_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_layer_scalar);
  #endif
  all_tensors["layers_6_layer_scalar"] = layers_6_layer_scalar;
  void *layers_7_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_7_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_layer_scalar);
  #endif
  all_tensors["layers_7_layer_scalar"] = layers_7_layer_scalar;
  void *layers_8_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_8_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_layer_scalar);
  #endif
  all_tensors["layers_8_layer_scalar"] = layers_8_layer_scalar;
  void *layers_9_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_9_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_layer_scalar);
  #endif
  all_tensors["layers_9_layer_scalar"] = layers_9_layer_scalar;
  void *layers_10_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_10_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_layer_scalar);
  #endif
  all_tensors["layers_10_layer_scalar"] = layers_10_layer_scalar;
  void *layers_11_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_11_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_layer_scalar);
  #endif
  all_tensors["layers_11_layer_scalar"] = layers_11_layer_scalar;
  void *layers_12_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_12_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_layer_scalar);
  #endif
  all_tensors["layers_12_layer_scalar"] = layers_12_layer_scalar;
  void *layers_13_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_13_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_layer_scalar);
  #endif
  all_tensors["layers_13_layer_scalar"] = layers_13_layer_scalar;
  void *layers_14_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_14_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_layer_scalar);
  #endif
  all_tensors["layers_14_layer_scalar"] = layers_14_layer_scalar;
  void *layers_15_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_15_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_layer_scalar);
  #endif
  all_tensors["layers_15_layer_scalar"] = layers_15_layer_scalar;
  void *layers_16_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_16_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_layer_scalar);
  #endif
  all_tensors["layers_16_layer_scalar"] = layers_16_layer_scalar;
  void *layers_17_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_17_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_layer_scalar);
  #endif
  all_tensors["layers_17_layer_scalar"] = layers_17_layer_scalar;
  void *layers_18_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_18_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_layer_scalar);
  #endif
  all_tensors["layers_18_layer_scalar"] = layers_18_layer_scalar;
  void *layers_19_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_19_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_layer_scalar);
  #endif
  all_tensors["layers_19_layer_scalar"] = layers_19_layer_scalar;
  void *layers_20_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_20_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_layer_scalar);
  #endif
  all_tensors["layers_20_layer_scalar"] = layers_20_layer_scalar;
  void *layers_21_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_21_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_layer_scalar);
  #endif
  all_tensors["layers_21_layer_scalar"] = layers_21_layer_scalar;
  void *layers_22_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_22_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_layer_scalar);
  #endif
  all_tensors["layers_22_layer_scalar"] = layers_22_layer_scalar;
  void *layers_23_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_23_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_layer_scalar);
  #endif
  all_tensors["layers_23_layer_scalar"] = layers_23_layer_scalar;
  void *layers_24_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_24_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_layer_scalar);
  #endif
  all_tensors["layers_24_layer_scalar"] = layers_24_layer_scalar;
  void *layers_25_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_25_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_layer_scalar);
  #endif
  all_tensors["layers_25_layer_scalar"] = layers_25_layer_scalar;
  void *layers_26_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_26_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_layer_scalar);
  #endif
  all_tensors["layers_26_layer_scalar"] = layers_26_layer_scalar;
  void *layers_27_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_27_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_layer_scalar);
  #endif
  all_tensors["layers_27_layer_scalar"] = layers_27_layer_scalar;
  void *layers_28_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_28_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_layer_scalar);
  #endif
  all_tensors["layers_28_layer_scalar"] = layers_28_layer_scalar;
  void *layers_29_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_29_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_layer_scalar);
  #endif
  all_tensors["layers_29_layer_scalar"] = layers_29_layer_scalar;
  void *layers_30_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_30_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_layer_scalar);
  #endif
  all_tensors["layers_30_layer_scalar"] = layers_30_layer_scalar;
  void *layers_31_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_31_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_layer_scalar);
  #endif
  all_tensors["layers_31_layer_scalar"] = layers_31_layer_scalar;
  void *layers_32_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_32_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_layer_scalar);
  #endif
  all_tensors["layers_32_layer_scalar"] = layers_32_layer_scalar;
  void *layers_33_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_33_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_layer_scalar);
  #endif
  all_tensors["layers_33_layer_scalar"] = layers_33_layer_scalar;
  void *layers_34_layer_scalar;
  CUDA_CHECK(cudaMalloc(&layers_34_layer_scalar, 2));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_layer_scalar);
  #endif
  all_tensors["layers_34_layer_scalar"] = layers_34_layer_scalar;
  void *cache_0_k;
  CUDA_CHECK(cudaMalloc(&cache_0_k, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_0_k);
  #endif
  all_tensors["cache_0_k"] = cache_0_k;
  void *cache_0_v;
  CUDA_CHECK(cudaMalloc(&cache_0_v, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_0_v);
  #endif
  all_tensors["cache_0_v"] = cache_0_v;
  void *cache_1_k;
  CUDA_CHECK(cudaMalloc(&cache_1_k, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_1_k);
  #endif
  all_tensors["cache_1_k"] = cache_1_k;
  void *cache_1_v;
  CUDA_CHECK(cudaMalloc(&cache_1_v, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_1_v);
  #endif
  all_tensors["cache_1_v"] = cache_1_v;
  void *cache_2_k;
  CUDA_CHECK(cudaMalloc(&cache_2_k, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_2_k);
  #endif
  all_tensors["cache_2_k"] = cache_2_k;
  void *cache_2_v;
  CUDA_CHECK(cudaMalloc(&cache_2_v, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_2_v);
  #endif
  all_tensors["cache_2_v"] = cache_2_v;
  void *cache_3_k;
  CUDA_CHECK(cudaMalloc(&cache_3_k, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_3_k);
  #endif
  all_tensors["cache_3_k"] = cache_3_k;
  void *cache_3_v;
  CUDA_CHECK(cudaMalloc(&cache_3_v, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_3_v);
  #endif
  all_tensors["cache_3_v"] = cache_3_v;
  void *cache_4_k;
  CUDA_CHECK(cudaMalloc(&cache_4_k, 33554432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_4_k);
  #endif
  all_tensors["cache_4_k"] = cache_4_k;
  void *cache_4_v;
  CUDA_CHECK(cudaMalloc(&cache_4_v, 33554432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_4_v);
  #endif
  all_tensors["cache_4_v"] = cache_4_v;
  void *cache_5_k;
  CUDA_CHECK(cudaMalloc(&cache_5_k, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_5_k);
  #endif
  all_tensors["cache_5_k"] = cache_5_k;
  void *cache_5_v;
  CUDA_CHECK(cudaMalloc(&cache_5_v, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_5_v);
  #endif
  all_tensors["cache_5_v"] = cache_5_v;
  void *cache_6_k;
  CUDA_CHECK(cudaMalloc(&cache_6_k, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_6_k);
  #endif
  all_tensors["cache_6_k"] = cache_6_k;
  void *cache_6_v;
  CUDA_CHECK(cudaMalloc(&cache_6_v, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_6_v);
  #endif
  all_tensors["cache_6_v"] = cache_6_v;
  void *cache_7_k;
  CUDA_CHECK(cudaMalloc(&cache_7_k, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_7_k);
  #endif
  all_tensors["cache_7_k"] = cache_7_k;
  void *cache_7_v;
  CUDA_CHECK(cudaMalloc(&cache_7_v, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_7_v);
  #endif
  all_tensors["cache_7_v"] = cache_7_v;
  void *cache_8_k;
  CUDA_CHECK(cudaMalloc(&cache_8_k, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_8_k);
  #endif
  all_tensors["cache_8_k"] = cache_8_k;
  void *cache_8_v;
  CUDA_CHECK(cudaMalloc(&cache_8_v, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_8_v);
  #endif
  all_tensors["cache_8_v"] = cache_8_v;
  void *cache_9_k;
  CUDA_CHECK(cudaMalloc(&cache_9_k, 33554432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_9_k);
  #endif
  all_tensors["cache_9_k"] = cache_9_k;
  void *cache_9_v;
  CUDA_CHECK(cudaMalloc(&cache_9_v, 33554432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_9_v);
  #endif
  all_tensors["cache_9_v"] = cache_9_v;
  void *cache_10_k;
  CUDA_CHECK(cudaMalloc(&cache_10_k, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_10_k);
  #endif
  all_tensors["cache_10_k"] = cache_10_k;
  void *cache_10_v;
  CUDA_CHECK(cudaMalloc(&cache_10_v, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_10_v);
  #endif
  all_tensors["cache_10_v"] = cache_10_v;
  void *cache_11_k;
  CUDA_CHECK(cudaMalloc(&cache_11_k, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_11_k);
  #endif
  all_tensors["cache_11_k"] = cache_11_k;
  void *cache_11_v;
  CUDA_CHECK(cudaMalloc(&cache_11_v, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_11_v);
  #endif
  all_tensors["cache_11_v"] = cache_11_v;
  void *cache_12_k;
  CUDA_CHECK(cudaMalloc(&cache_12_k, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_12_k);
  #endif
  all_tensors["cache_12_k"] = cache_12_k;
  void *cache_12_v;
  CUDA_CHECK(cudaMalloc(&cache_12_v, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_12_v);
  #endif
  all_tensors["cache_12_v"] = cache_12_v;
  void *cache_13_k;
  CUDA_CHECK(cudaMalloc(&cache_13_k, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_13_k);
  #endif
  all_tensors["cache_13_k"] = cache_13_k;
  void *cache_13_v;
  CUDA_CHECK(cudaMalloc(&cache_13_v, 16777216));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_13_v);
  #endif
  all_tensors["cache_13_v"] = cache_13_v;
  void *cache_14_k;
  CUDA_CHECK(cudaMalloc(&cache_14_k, 33554432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_14_k);
  #endif
  all_tensors["cache_14_k"] = cache_14_k;
  void *cache_14_v;
  CUDA_CHECK(cudaMalloc(&cache_14_v, 33554432));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(cache_14_v);
  #endif
  all_tensors["cache_14_v"] = cache_14_v;
  void *token;
  CUDA_CHECK(cudaMalloc(&token, 8));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(token);
  #endif
  all_tensors["token"] = token;
  void *position;
  CUDA_CHECK(cudaMalloc(&position, 8));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(position);
  #endif
  all_tensors["position"] = position;
  void *embedding;
  CUDA_CHECK(cudaMalloc(&embedding, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(embedding);
  #endif
  all_tensors["embedding"] = embedding;
  void *hidden;
  CUDA_CHECK(cudaMalloc(&hidden, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(hidden);
  #endif
  all_tensors["hidden"] = hidden;
  void *ple_embed;
  CUDA_CHECK(cudaMalloc(&ple_embed, 17920));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(ple_embed);
  #endif
  all_tensors["ple_embed"] = ple_embed;
  void *ple_scaled;
  CUDA_CHECK(cudaMalloc(&ple_scaled, 17920));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(ple_scaled);
  #endif
  all_tensors["ple_scaled"] = ple_scaled;
  void *ple_project;
  CUDA_CHECK(cudaMalloc(&ple_project, 17920));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(ple_project);
  #endif
  all_tensors["ple_project"] = ple_project;
  void *ple_project_scaled;
  CUDA_CHECK(cudaMalloc(&ple_project_scaled, 17920));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(ple_project_scaled);
  #endif
  all_tensors["ple_project_scaled"] = ple_project_scaled;
  void *ple_norm;
  CUDA_CHECK(cudaMalloc(&ple_norm, 17920));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(ple_norm);
  #endif
  all_tensors["ple_norm"] = ple_norm;
  void *ple_sum;
  CUDA_CHECK(cudaMalloc(&ple_sum, 17920));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(ple_sum);
  #endif
  all_tensors["ple_sum"] = ple_sum;
  void *ple;
  CUDA_CHECK(cudaMalloc(&ple, 17920));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(ple);
  #endif
  all_tensors["ple"] = ple;
  void *layers_0_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_0_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_input_norm);
  #endif
  all_tensors["layers_0_input_norm"] = layers_0_input_norm;
  void *layers_0_qkv;
  CUDA_CHECK(cudaMalloc(&layers_0_qkv, 5120));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_qkv);
  #endif
  all_tensors["layers_0_qkv"] = layers_0_qkv;
  void *layers_0_q;
  CUDA_CHECK(cudaMalloc(&layers_0_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_q);
  #endif
  all_tensors["layers_0_q"] = layers_0_q;
  void *layers_0_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_0_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_q_norm);
  #endif
  all_tensors["layers_0_q_norm"] = layers_0_q_norm;
  void *layers_0_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_0_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_q_rope);
  #endif
  all_tensors["layers_0_q_rope"] = layers_0_q_rope;
  void *layers_0_k;
  CUDA_CHECK(cudaMalloc(&layers_0_k, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_k);
  #endif
  all_tensors["layers_0_k"] = layers_0_k;
  void *layers_0_v;
  CUDA_CHECK(cudaMalloc(&layers_0_v, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_v);
  #endif
  all_tensors["layers_0_v"] = layers_0_v;
  void *layers_0_k_norm;
  CUDA_CHECK(cudaMalloc(&layers_0_k_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_k_norm);
  #endif
  all_tensors["layers_0_k_norm"] = layers_0_k_norm;
  void *layers_0_k_rope;
  CUDA_CHECK(cudaMalloc(&layers_0_k_rope, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_k_rope);
  #endif
  all_tensors["layers_0_k_rope"] = layers_0_k_rope;
  void *layers_0_v_norm;
  CUDA_CHECK(cudaMalloc(&layers_0_v_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_v_norm);
  #endif
  all_tensors["layers_0_v_norm"] = layers_0_v_norm;
  void *layers_0_attention;
  CUDA_CHECK(cudaMalloc(&layers_0_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_attention);
  #endif
  all_tensors["layers_0_attention"] = layers_0_attention;
  void *layers_0_o;
  CUDA_CHECK(cudaMalloc(&layers_0_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_o);
  #endif
  all_tensors["layers_0_o"] = layers_0_o;
  void *layers_0_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_0_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_post_attention);
  #endif
  all_tensors["layers_0_post_attention"] = layers_0_post_attention;
  void *layers_0_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_0_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_attn_residual);
  #endif
  all_tensors["layers_0_attn_residual"] = layers_0_attn_residual;
  void *layers_0_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_0_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_pre_ff);
  #endif
  all_tensors["layers_0_pre_ff"] = layers_0_pre_ff;
  void *layers_0_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_0_gate_up, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_gate_up);
  #endif
  all_tensors["layers_0_gate_up"] = layers_0_gate_up;
  void *layers_0_activation;
  CUDA_CHECK(cudaMalloc(&layers_0_activation, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_activation);
  #endif
  all_tensors["layers_0_activation"] = layers_0_activation;
  void *layers_0_down;
  CUDA_CHECK(cudaMalloc(&layers_0_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_down);
  #endif
  all_tensors["layers_0_down"] = layers_0_down;
  void *layers_0_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_0_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_post_ff);
  #endif
  all_tensors["layers_0_post_ff"] = layers_0_post_ff;
  void *layers_0_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_0_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_ff_residual);
  #endif
  all_tensors["layers_0_ff_residual"] = layers_0_ff_residual;
  void *layers_0_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_0_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_ple_gate);
  #endif
  all_tensors["layers_0_ple_gate"] = layers_0_ple_gate;
  void *layers_0_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_0_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_ple_gelu);
  #endif
  all_tensors["layers_0_ple_gelu"] = layers_0_ple_gelu;
  void *layers_0_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_0_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_ple_input);
  #endif
  all_tensors["layers_0_ple_input"] = layers_0_ple_input;
  void *layers_0_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_0_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_ple_gated);
  #endif
  all_tensors["layers_0_ple_gated"] = layers_0_ple_gated;
  void *layers_0_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_0_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_ple_project);
  #endif
  all_tensors["layers_0_ple_project"] = layers_0_ple_project;
  void *layers_0_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_0_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_ple_post);
  #endif
  all_tensors["layers_0_ple_post"] = layers_0_ple_post;
  void *layers_0_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_0_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_ple_residual);
  #endif
  all_tensors["layers_0_ple_residual"] = layers_0_ple_residual;
  void *layers_0_scaled;
  CUDA_CHECK(cudaMalloc(&layers_0_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_0_scaled);
  #endif
  all_tensors["layers_0_scaled"] = layers_0_scaled;
  void *layers_1_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_1_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_input_norm);
  #endif
  all_tensors["layers_1_input_norm"] = layers_1_input_norm;
  void *layers_1_qkv;
  CUDA_CHECK(cudaMalloc(&layers_1_qkv, 5120));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_qkv);
  #endif
  all_tensors["layers_1_qkv"] = layers_1_qkv;
  void *layers_1_q;
  CUDA_CHECK(cudaMalloc(&layers_1_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_q);
  #endif
  all_tensors["layers_1_q"] = layers_1_q;
  void *layers_1_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_1_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_q_norm);
  #endif
  all_tensors["layers_1_q_norm"] = layers_1_q_norm;
  void *layers_1_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_1_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_q_rope);
  #endif
  all_tensors["layers_1_q_rope"] = layers_1_q_rope;
  void *layers_1_k;
  CUDA_CHECK(cudaMalloc(&layers_1_k, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_k);
  #endif
  all_tensors["layers_1_k"] = layers_1_k;
  void *layers_1_v;
  CUDA_CHECK(cudaMalloc(&layers_1_v, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_v);
  #endif
  all_tensors["layers_1_v"] = layers_1_v;
  void *layers_1_k_norm;
  CUDA_CHECK(cudaMalloc(&layers_1_k_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_k_norm);
  #endif
  all_tensors["layers_1_k_norm"] = layers_1_k_norm;
  void *layers_1_k_rope;
  CUDA_CHECK(cudaMalloc(&layers_1_k_rope, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_k_rope);
  #endif
  all_tensors["layers_1_k_rope"] = layers_1_k_rope;
  void *layers_1_v_norm;
  CUDA_CHECK(cudaMalloc(&layers_1_v_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_v_norm);
  #endif
  all_tensors["layers_1_v_norm"] = layers_1_v_norm;
  void *layers_1_attention;
  CUDA_CHECK(cudaMalloc(&layers_1_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_attention);
  #endif
  all_tensors["layers_1_attention"] = layers_1_attention;
  void *layers_1_o;
  CUDA_CHECK(cudaMalloc(&layers_1_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_o);
  #endif
  all_tensors["layers_1_o"] = layers_1_o;
  void *layers_1_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_1_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_post_attention);
  #endif
  all_tensors["layers_1_post_attention"] = layers_1_post_attention;
  void *layers_1_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_1_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_attn_residual);
  #endif
  all_tensors["layers_1_attn_residual"] = layers_1_attn_residual;
  void *layers_1_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_1_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_pre_ff);
  #endif
  all_tensors["layers_1_pre_ff"] = layers_1_pre_ff;
  void *layers_1_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_1_gate_up, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_gate_up);
  #endif
  all_tensors["layers_1_gate_up"] = layers_1_gate_up;
  void *layers_1_activation;
  CUDA_CHECK(cudaMalloc(&layers_1_activation, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_activation);
  #endif
  all_tensors["layers_1_activation"] = layers_1_activation;
  void *layers_1_down;
  CUDA_CHECK(cudaMalloc(&layers_1_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_down);
  #endif
  all_tensors["layers_1_down"] = layers_1_down;
  void *layers_1_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_1_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_post_ff);
  #endif
  all_tensors["layers_1_post_ff"] = layers_1_post_ff;
  void *layers_1_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_1_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_ff_residual);
  #endif
  all_tensors["layers_1_ff_residual"] = layers_1_ff_residual;
  void *layers_1_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_1_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_ple_gate);
  #endif
  all_tensors["layers_1_ple_gate"] = layers_1_ple_gate;
  void *layers_1_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_1_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_ple_gelu);
  #endif
  all_tensors["layers_1_ple_gelu"] = layers_1_ple_gelu;
  void *layers_1_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_1_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_ple_input);
  #endif
  all_tensors["layers_1_ple_input"] = layers_1_ple_input;
  void *layers_1_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_1_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_ple_gated);
  #endif
  all_tensors["layers_1_ple_gated"] = layers_1_ple_gated;
  void *layers_1_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_1_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_ple_project);
  #endif
  all_tensors["layers_1_ple_project"] = layers_1_ple_project;
  void *layers_1_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_1_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_ple_post);
  #endif
  all_tensors["layers_1_ple_post"] = layers_1_ple_post;
  void *layers_1_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_1_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_ple_residual);
  #endif
  all_tensors["layers_1_ple_residual"] = layers_1_ple_residual;
  void *layers_1_scaled;
  CUDA_CHECK(cudaMalloc(&layers_1_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_1_scaled);
  #endif
  all_tensors["layers_1_scaled"] = layers_1_scaled;
  void *layers_2_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_2_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_input_norm);
  #endif
  all_tensors["layers_2_input_norm"] = layers_2_input_norm;
  void *layers_2_qkv;
  CUDA_CHECK(cudaMalloc(&layers_2_qkv, 5120));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_qkv);
  #endif
  all_tensors["layers_2_qkv"] = layers_2_qkv;
  void *layers_2_q;
  CUDA_CHECK(cudaMalloc(&layers_2_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_q);
  #endif
  all_tensors["layers_2_q"] = layers_2_q;
  void *layers_2_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_2_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_q_norm);
  #endif
  all_tensors["layers_2_q_norm"] = layers_2_q_norm;
  void *layers_2_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_2_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_q_rope);
  #endif
  all_tensors["layers_2_q_rope"] = layers_2_q_rope;
  void *layers_2_k;
  CUDA_CHECK(cudaMalloc(&layers_2_k, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_k);
  #endif
  all_tensors["layers_2_k"] = layers_2_k;
  void *layers_2_v;
  CUDA_CHECK(cudaMalloc(&layers_2_v, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_v);
  #endif
  all_tensors["layers_2_v"] = layers_2_v;
  void *layers_2_k_norm;
  CUDA_CHECK(cudaMalloc(&layers_2_k_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_k_norm);
  #endif
  all_tensors["layers_2_k_norm"] = layers_2_k_norm;
  void *layers_2_k_rope;
  CUDA_CHECK(cudaMalloc(&layers_2_k_rope, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_k_rope);
  #endif
  all_tensors["layers_2_k_rope"] = layers_2_k_rope;
  void *layers_2_v_norm;
  CUDA_CHECK(cudaMalloc(&layers_2_v_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_v_norm);
  #endif
  all_tensors["layers_2_v_norm"] = layers_2_v_norm;
  void *layers_2_attention;
  CUDA_CHECK(cudaMalloc(&layers_2_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_attention);
  #endif
  all_tensors["layers_2_attention"] = layers_2_attention;
  void *layers_2_o;
  CUDA_CHECK(cudaMalloc(&layers_2_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_o);
  #endif
  all_tensors["layers_2_o"] = layers_2_o;
  void *layers_2_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_2_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_post_attention);
  #endif
  all_tensors["layers_2_post_attention"] = layers_2_post_attention;
  void *layers_2_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_2_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_attn_residual);
  #endif
  all_tensors["layers_2_attn_residual"] = layers_2_attn_residual;
  void *layers_2_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_2_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_pre_ff);
  #endif
  all_tensors["layers_2_pre_ff"] = layers_2_pre_ff;
  void *layers_2_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_2_gate_up, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_gate_up);
  #endif
  all_tensors["layers_2_gate_up"] = layers_2_gate_up;
  void *layers_2_activation;
  CUDA_CHECK(cudaMalloc(&layers_2_activation, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_activation);
  #endif
  all_tensors["layers_2_activation"] = layers_2_activation;
  void *layers_2_down;
  CUDA_CHECK(cudaMalloc(&layers_2_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_down);
  #endif
  all_tensors["layers_2_down"] = layers_2_down;
  void *layers_2_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_2_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_post_ff);
  #endif
  all_tensors["layers_2_post_ff"] = layers_2_post_ff;
  void *layers_2_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_2_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_ff_residual);
  #endif
  all_tensors["layers_2_ff_residual"] = layers_2_ff_residual;
  void *layers_2_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_2_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_ple_gate);
  #endif
  all_tensors["layers_2_ple_gate"] = layers_2_ple_gate;
  void *layers_2_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_2_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_ple_gelu);
  #endif
  all_tensors["layers_2_ple_gelu"] = layers_2_ple_gelu;
  void *layers_2_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_2_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_ple_input);
  #endif
  all_tensors["layers_2_ple_input"] = layers_2_ple_input;
  void *layers_2_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_2_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_ple_gated);
  #endif
  all_tensors["layers_2_ple_gated"] = layers_2_ple_gated;
  void *layers_2_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_2_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_ple_project);
  #endif
  all_tensors["layers_2_ple_project"] = layers_2_ple_project;
  void *layers_2_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_2_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_ple_post);
  #endif
  all_tensors["layers_2_ple_post"] = layers_2_ple_post;
  void *layers_2_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_2_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_ple_residual);
  #endif
  all_tensors["layers_2_ple_residual"] = layers_2_ple_residual;
  void *layers_2_scaled;
  CUDA_CHECK(cudaMalloc(&layers_2_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_2_scaled);
  #endif
  all_tensors["layers_2_scaled"] = layers_2_scaled;
  void *layers_3_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_3_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_input_norm);
  #endif
  all_tensors["layers_3_input_norm"] = layers_3_input_norm;
  void *layers_3_qkv;
  CUDA_CHECK(cudaMalloc(&layers_3_qkv, 5120));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_qkv);
  #endif
  all_tensors["layers_3_qkv"] = layers_3_qkv;
  void *layers_3_q;
  CUDA_CHECK(cudaMalloc(&layers_3_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_q);
  #endif
  all_tensors["layers_3_q"] = layers_3_q;
  void *layers_3_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_3_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_q_norm);
  #endif
  all_tensors["layers_3_q_norm"] = layers_3_q_norm;
  void *layers_3_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_3_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_q_rope);
  #endif
  all_tensors["layers_3_q_rope"] = layers_3_q_rope;
  void *layers_3_k;
  CUDA_CHECK(cudaMalloc(&layers_3_k, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_k);
  #endif
  all_tensors["layers_3_k"] = layers_3_k;
  void *layers_3_v;
  CUDA_CHECK(cudaMalloc(&layers_3_v, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_v);
  #endif
  all_tensors["layers_3_v"] = layers_3_v;
  void *layers_3_k_norm;
  CUDA_CHECK(cudaMalloc(&layers_3_k_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_k_norm);
  #endif
  all_tensors["layers_3_k_norm"] = layers_3_k_norm;
  void *layers_3_k_rope;
  CUDA_CHECK(cudaMalloc(&layers_3_k_rope, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_k_rope);
  #endif
  all_tensors["layers_3_k_rope"] = layers_3_k_rope;
  void *layers_3_v_norm;
  CUDA_CHECK(cudaMalloc(&layers_3_v_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_v_norm);
  #endif
  all_tensors["layers_3_v_norm"] = layers_3_v_norm;
  void *layers_3_attention;
  CUDA_CHECK(cudaMalloc(&layers_3_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_attention);
  #endif
  all_tensors["layers_3_attention"] = layers_3_attention;
  void *layers_3_o;
  CUDA_CHECK(cudaMalloc(&layers_3_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_o);
  #endif
  all_tensors["layers_3_o"] = layers_3_o;
  void *layers_3_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_3_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_post_attention);
  #endif
  all_tensors["layers_3_post_attention"] = layers_3_post_attention;
  void *layers_3_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_3_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_attn_residual);
  #endif
  all_tensors["layers_3_attn_residual"] = layers_3_attn_residual;
  void *layers_3_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_3_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_pre_ff);
  #endif
  all_tensors["layers_3_pre_ff"] = layers_3_pre_ff;
  void *layers_3_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_3_gate_up, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_gate_up);
  #endif
  all_tensors["layers_3_gate_up"] = layers_3_gate_up;
  void *layers_3_activation;
  CUDA_CHECK(cudaMalloc(&layers_3_activation, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_activation);
  #endif
  all_tensors["layers_3_activation"] = layers_3_activation;
  void *layers_3_down;
  CUDA_CHECK(cudaMalloc(&layers_3_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_down);
  #endif
  all_tensors["layers_3_down"] = layers_3_down;
  void *layers_3_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_3_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_post_ff);
  #endif
  all_tensors["layers_3_post_ff"] = layers_3_post_ff;
  void *layers_3_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_3_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_ff_residual);
  #endif
  all_tensors["layers_3_ff_residual"] = layers_3_ff_residual;
  void *layers_3_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_3_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_ple_gate);
  #endif
  all_tensors["layers_3_ple_gate"] = layers_3_ple_gate;
  void *layers_3_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_3_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_ple_gelu);
  #endif
  all_tensors["layers_3_ple_gelu"] = layers_3_ple_gelu;
  void *layers_3_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_3_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_ple_input);
  #endif
  all_tensors["layers_3_ple_input"] = layers_3_ple_input;
  void *layers_3_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_3_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_ple_gated);
  #endif
  all_tensors["layers_3_ple_gated"] = layers_3_ple_gated;
  void *layers_3_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_3_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_ple_project);
  #endif
  all_tensors["layers_3_ple_project"] = layers_3_ple_project;
  void *layers_3_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_3_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_ple_post);
  #endif
  all_tensors["layers_3_ple_post"] = layers_3_ple_post;
  void *layers_3_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_3_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_ple_residual);
  #endif
  all_tensors["layers_3_ple_residual"] = layers_3_ple_residual;
  void *layers_3_scaled;
  CUDA_CHECK(cudaMalloc(&layers_3_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_3_scaled);
  #endif
  all_tensors["layers_3_scaled"] = layers_3_scaled;
  void *layers_4_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_4_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_input_norm);
  #endif
  all_tensors["layers_4_input_norm"] = layers_4_input_norm;
  void *layers_4_qkv;
  CUDA_CHECK(cudaMalloc(&layers_4_qkv, 10240));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_qkv);
  #endif
  all_tensors["layers_4_qkv"] = layers_4_qkv;
  void *layers_4_q;
  CUDA_CHECK(cudaMalloc(&layers_4_q, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_q);
  #endif
  all_tensors["layers_4_q"] = layers_4_q;
  void *layers_4_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_4_q_norm, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_q_norm);
  #endif
  all_tensors["layers_4_q_norm"] = layers_4_q_norm;
  void *layers_4_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_4_q_rope, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_q_rope);
  #endif
  all_tensors["layers_4_q_rope"] = layers_4_q_rope;
  void *layers_4_k;
  CUDA_CHECK(cudaMalloc(&layers_4_k, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_k);
  #endif
  all_tensors["layers_4_k"] = layers_4_k;
  void *layers_4_v;
  CUDA_CHECK(cudaMalloc(&layers_4_v, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_v);
  #endif
  all_tensors["layers_4_v"] = layers_4_v;
  void *layers_4_k_norm;
  CUDA_CHECK(cudaMalloc(&layers_4_k_norm, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_k_norm);
  #endif
  all_tensors["layers_4_k_norm"] = layers_4_k_norm;
  void *layers_4_k_rope;
  CUDA_CHECK(cudaMalloc(&layers_4_k_rope, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_k_rope);
  #endif
  all_tensors["layers_4_k_rope"] = layers_4_k_rope;
  void *layers_4_v_norm;
  CUDA_CHECK(cudaMalloc(&layers_4_v_norm, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_v_norm);
  #endif
  all_tensors["layers_4_v_norm"] = layers_4_v_norm;
  void *layers_4_attention;
  CUDA_CHECK(cudaMalloc(&layers_4_attention, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_attention);
  #endif
  all_tensors["layers_4_attention"] = layers_4_attention;
  void *layers_4_o;
  CUDA_CHECK(cudaMalloc(&layers_4_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_o);
  #endif
  all_tensors["layers_4_o"] = layers_4_o;
  void *layers_4_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_4_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_post_attention);
  #endif
  all_tensors["layers_4_post_attention"] = layers_4_post_attention;
  void *layers_4_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_4_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_attn_residual);
  #endif
  all_tensors["layers_4_attn_residual"] = layers_4_attn_residual;
  void *layers_4_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_4_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_pre_ff);
  #endif
  all_tensors["layers_4_pre_ff"] = layers_4_pre_ff;
  void *layers_4_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_4_gate_up, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_gate_up);
  #endif
  all_tensors["layers_4_gate_up"] = layers_4_gate_up;
  void *layers_4_activation;
  CUDA_CHECK(cudaMalloc(&layers_4_activation, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_activation);
  #endif
  all_tensors["layers_4_activation"] = layers_4_activation;
  void *layers_4_down;
  CUDA_CHECK(cudaMalloc(&layers_4_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_down);
  #endif
  all_tensors["layers_4_down"] = layers_4_down;
  void *layers_4_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_4_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_post_ff);
  #endif
  all_tensors["layers_4_post_ff"] = layers_4_post_ff;
  void *layers_4_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_4_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_ff_residual);
  #endif
  all_tensors["layers_4_ff_residual"] = layers_4_ff_residual;
  void *layers_4_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_4_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_ple_gate);
  #endif
  all_tensors["layers_4_ple_gate"] = layers_4_ple_gate;
  void *layers_4_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_4_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_ple_gelu);
  #endif
  all_tensors["layers_4_ple_gelu"] = layers_4_ple_gelu;
  void *layers_4_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_4_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_ple_input);
  #endif
  all_tensors["layers_4_ple_input"] = layers_4_ple_input;
  void *layers_4_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_4_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_ple_gated);
  #endif
  all_tensors["layers_4_ple_gated"] = layers_4_ple_gated;
  void *layers_4_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_4_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_ple_project);
  #endif
  all_tensors["layers_4_ple_project"] = layers_4_ple_project;
  void *layers_4_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_4_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_ple_post);
  #endif
  all_tensors["layers_4_ple_post"] = layers_4_ple_post;
  void *layers_4_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_4_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_ple_residual);
  #endif
  all_tensors["layers_4_ple_residual"] = layers_4_ple_residual;
  void *layers_4_scaled;
  CUDA_CHECK(cudaMalloc(&layers_4_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_4_scaled);
  #endif
  all_tensors["layers_4_scaled"] = layers_4_scaled;
  void *layers_5_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_5_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_input_norm);
  #endif
  all_tensors["layers_5_input_norm"] = layers_5_input_norm;
  void *layers_5_qkv;
  CUDA_CHECK(cudaMalloc(&layers_5_qkv, 5120));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_qkv);
  #endif
  all_tensors["layers_5_qkv"] = layers_5_qkv;
  void *layers_5_q;
  CUDA_CHECK(cudaMalloc(&layers_5_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_q);
  #endif
  all_tensors["layers_5_q"] = layers_5_q;
  void *layers_5_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_5_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_q_norm);
  #endif
  all_tensors["layers_5_q_norm"] = layers_5_q_norm;
  void *layers_5_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_5_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_q_rope);
  #endif
  all_tensors["layers_5_q_rope"] = layers_5_q_rope;
  void *layers_5_k;
  CUDA_CHECK(cudaMalloc(&layers_5_k, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_k);
  #endif
  all_tensors["layers_5_k"] = layers_5_k;
  void *layers_5_v;
  CUDA_CHECK(cudaMalloc(&layers_5_v, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_v);
  #endif
  all_tensors["layers_5_v"] = layers_5_v;
  void *layers_5_k_norm;
  CUDA_CHECK(cudaMalloc(&layers_5_k_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_k_norm);
  #endif
  all_tensors["layers_5_k_norm"] = layers_5_k_norm;
  void *layers_5_k_rope;
  CUDA_CHECK(cudaMalloc(&layers_5_k_rope, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_k_rope);
  #endif
  all_tensors["layers_5_k_rope"] = layers_5_k_rope;
  void *layers_5_v_norm;
  CUDA_CHECK(cudaMalloc(&layers_5_v_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_v_norm);
  #endif
  all_tensors["layers_5_v_norm"] = layers_5_v_norm;
  void *layers_5_attention;
  CUDA_CHECK(cudaMalloc(&layers_5_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_attention);
  #endif
  all_tensors["layers_5_attention"] = layers_5_attention;
  void *layers_5_o;
  CUDA_CHECK(cudaMalloc(&layers_5_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_o);
  #endif
  all_tensors["layers_5_o"] = layers_5_o;
  void *layers_5_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_5_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_post_attention);
  #endif
  all_tensors["layers_5_post_attention"] = layers_5_post_attention;
  void *layers_5_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_5_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_attn_residual);
  #endif
  all_tensors["layers_5_attn_residual"] = layers_5_attn_residual;
  void *layers_5_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_5_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_pre_ff);
  #endif
  all_tensors["layers_5_pre_ff"] = layers_5_pre_ff;
  void *layers_5_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_5_gate_up, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_gate_up);
  #endif
  all_tensors["layers_5_gate_up"] = layers_5_gate_up;
  void *layers_5_activation;
  CUDA_CHECK(cudaMalloc(&layers_5_activation, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_activation);
  #endif
  all_tensors["layers_5_activation"] = layers_5_activation;
  void *layers_5_down;
  CUDA_CHECK(cudaMalloc(&layers_5_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_down);
  #endif
  all_tensors["layers_5_down"] = layers_5_down;
  void *layers_5_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_5_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_post_ff);
  #endif
  all_tensors["layers_5_post_ff"] = layers_5_post_ff;
  void *layers_5_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_5_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_ff_residual);
  #endif
  all_tensors["layers_5_ff_residual"] = layers_5_ff_residual;
  void *layers_5_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_5_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_ple_gate);
  #endif
  all_tensors["layers_5_ple_gate"] = layers_5_ple_gate;
  void *layers_5_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_5_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_ple_gelu);
  #endif
  all_tensors["layers_5_ple_gelu"] = layers_5_ple_gelu;
  void *layers_5_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_5_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_ple_input);
  #endif
  all_tensors["layers_5_ple_input"] = layers_5_ple_input;
  void *layers_5_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_5_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_ple_gated);
  #endif
  all_tensors["layers_5_ple_gated"] = layers_5_ple_gated;
  void *layers_5_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_5_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_ple_project);
  #endif
  all_tensors["layers_5_ple_project"] = layers_5_ple_project;
  void *layers_5_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_5_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_ple_post);
  #endif
  all_tensors["layers_5_ple_post"] = layers_5_ple_post;
  void *layers_5_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_5_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_ple_residual);
  #endif
  all_tensors["layers_5_ple_residual"] = layers_5_ple_residual;
  void *layers_5_scaled;
  CUDA_CHECK(cudaMalloc(&layers_5_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_5_scaled);
  #endif
  all_tensors["layers_5_scaled"] = layers_5_scaled;
  void *layers_6_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_6_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_input_norm);
  #endif
  all_tensors["layers_6_input_norm"] = layers_6_input_norm;
  void *layers_6_qkv;
  CUDA_CHECK(cudaMalloc(&layers_6_qkv, 5120));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_qkv);
  #endif
  all_tensors["layers_6_qkv"] = layers_6_qkv;
  void *layers_6_q;
  CUDA_CHECK(cudaMalloc(&layers_6_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_q);
  #endif
  all_tensors["layers_6_q"] = layers_6_q;
  void *layers_6_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_6_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_q_norm);
  #endif
  all_tensors["layers_6_q_norm"] = layers_6_q_norm;
  void *layers_6_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_6_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_q_rope);
  #endif
  all_tensors["layers_6_q_rope"] = layers_6_q_rope;
  void *layers_6_k;
  CUDA_CHECK(cudaMalloc(&layers_6_k, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_k);
  #endif
  all_tensors["layers_6_k"] = layers_6_k;
  void *layers_6_v;
  CUDA_CHECK(cudaMalloc(&layers_6_v, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_v);
  #endif
  all_tensors["layers_6_v"] = layers_6_v;
  void *layers_6_k_norm;
  CUDA_CHECK(cudaMalloc(&layers_6_k_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_k_norm);
  #endif
  all_tensors["layers_6_k_norm"] = layers_6_k_norm;
  void *layers_6_k_rope;
  CUDA_CHECK(cudaMalloc(&layers_6_k_rope, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_k_rope);
  #endif
  all_tensors["layers_6_k_rope"] = layers_6_k_rope;
  void *layers_6_v_norm;
  CUDA_CHECK(cudaMalloc(&layers_6_v_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_v_norm);
  #endif
  all_tensors["layers_6_v_norm"] = layers_6_v_norm;
  void *layers_6_attention;
  CUDA_CHECK(cudaMalloc(&layers_6_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_attention);
  #endif
  all_tensors["layers_6_attention"] = layers_6_attention;
  void *layers_6_o;
  CUDA_CHECK(cudaMalloc(&layers_6_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_o);
  #endif
  all_tensors["layers_6_o"] = layers_6_o;
  void *layers_6_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_6_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_post_attention);
  #endif
  all_tensors["layers_6_post_attention"] = layers_6_post_attention;
  void *layers_6_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_6_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_attn_residual);
  #endif
  all_tensors["layers_6_attn_residual"] = layers_6_attn_residual;
  void *layers_6_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_6_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_pre_ff);
  #endif
  all_tensors["layers_6_pre_ff"] = layers_6_pre_ff;
  void *layers_6_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_6_gate_up, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_gate_up);
  #endif
  all_tensors["layers_6_gate_up"] = layers_6_gate_up;
  void *layers_6_activation;
  CUDA_CHECK(cudaMalloc(&layers_6_activation, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_activation);
  #endif
  all_tensors["layers_6_activation"] = layers_6_activation;
  void *layers_6_down;
  CUDA_CHECK(cudaMalloc(&layers_6_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_down);
  #endif
  all_tensors["layers_6_down"] = layers_6_down;
  void *layers_6_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_6_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_post_ff);
  #endif
  all_tensors["layers_6_post_ff"] = layers_6_post_ff;
  void *layers_6_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_6_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_ff_residual);
  #endif
  all_tensors["layers_6_ff_residual"] = layers_6_ff_residual;
  void *layers_6_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_6_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_ple_gate);
  #endif
  all_tensors["layers_6_ple_gate"] = layers_6_ple_gate;
  void *layers_6_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_6_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_ple_gelu);
  #endif
  all_tensors["layers_6_ple_gelu"] = layers_6_ple_gelu;
  void *layers_6_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_6_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_ple_input);
  #endif
  all_tensors["layers_6_ple_input"] = layers_6_ple_input;
  void *layers_6_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_6_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_ple_gated);
  #endif
  all_tensors["layers_6_ple_gated"] = layers_6_ple_gated;
  void *layers_6_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_6_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_ple_project);
  #endif
  all_tensors["layers_6_ple_project"] = layers_6_ple_project;
  void *layers_6_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_6_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_ple_post);
  #endif
  all_tensors["layers_6_ple_post"] = layers_6_ple_post;
  void *layers_6_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_6_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_ple_residual);
  #endif
  all_tensors["layers_6_ple_residual"] = layers_6_ple_residual;
  void *layers_6_scaled;
  CUDA_CHECK(cudaMalloc(&layers_6_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_6_scaled);
  #endif
  all_tensors["layers_6_scaled"] = layers_6_scaled;
  void *layers_7_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_7_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_input_norm);
  #endif
  all_tensors["layers_7_input_norm"] = layers_7_input_norm;
  void *layers_7_qkv;
  CUDA_CHECK(cudaMalloc(&layers_7_qkv, 5120));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_qkv);
  #endif
  all_tensors["layers_7_qkv"] = layers_7_qkv;
  void *layers_7_q;
  CUDA_CHECK(cudaMalloc(&layers_7_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_q);
  #endif
  all_tensors["layers_7_q"] = layers_7_q;
  void *layers_7_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_7_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_q_norm);
  #endif
  all_tensors["layers_7_q_norm"] = layers_7_q_norm;
  void *layers_7_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_7_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_q_rope);
  #endif
  all_tensors["layers_7_q_rope"] = layers_7_q_rope;
  void *layers_7_k;
  CUDA_CHECK(cudaMalloc(&layers_7_k, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_k);
  #endif
  all_tensors["layers_7_k"] = layers_7_k;
  void *layers_7_v;
  CUDA_CHECK(cudaMalloc(&layers_7_v, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_v);
  #endif
  all_tensors["layers_7_v"] = layers_7_v;
  void *layers_7_k_norm;
  CUDA_CHECK(cudaMalloc(&layers_7_k_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_k_norm);
  #endif
  all_tensors["layers_7_k_norm"] = layers_7_k_norm;
  void *layers_7_k_rope;
  CUDA_CHECK(cudaMalloc(&layers_7_k_rope, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_k_rope);
  #endif
  all_tensors["layers_7_k_rope"] = layers_7_k_rope;
  void *layers_7_v_norm;
  CUDA_CHECK(cudaMalloc(&layers_7_v_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_v_norm);
  #endif
  all_tensors["layers_7_v_norm"] = layers_7_v_norm;
  void *layers_7_attention;
  CUDA_CHECK(cudaMalloc(&layers_7_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_attention);
  #endif
  all_tensors["layers_7_attention"] = layers_7_attention;
  void *layers_7_o;
  CUDA_CHECK(cudaMalloc(&layers_7_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_o);
  #endif
  all_tensors["layers_7_o"] = layers_7_o;
  void *layers_7_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_7_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_post_attention);
  #endif
  all_tensors["layers_7_post_attention"] = layers_7_post_attention;
  void *layers_7_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_7_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_attn_residual);
  #endif
  all_tensors["layers_7_attn_residual"] = layers_7_attn_residual;
  void *layers_7_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_7_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_pre_ff);
  #endif
  all_tensors["layers_7_pre_ff"] = layers_7_pre_ff;
  void *layers_7_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_7_gate_up, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_gate_up);
  #endif
  all_tensors["layers_7_gate_up"] = layers_7_gate_up;
  void *layers_7_activation;
  CUDA_CHECK(cudaMalloc(&layers_7_activation, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_activation);
  #endif
  all_tensors["layers_7_activation"] = layers_7_activation;
  void *layers_7_down;
  CUDA_CHECK(cudaMalloc(&layers_7_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_down);
  #endif
  all_tensors["layers_7_down"] = layers_7_down;
  void *layers_7_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_7_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_post_ff);
  #endif
  all_tensors["layers_7_post_ff"] = layers_7_post_ff;
  void *layers_7_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_7_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_ff_residual);
  #endif
  all_tensors["layers_7_ff_residual"] = layers_7_ff_residual;
  void *layers_7_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_7_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_ple_gate);
  #endif
  all_tensors["layers_7_ple_gate"] = layers_7_ple_gate;
  void *layers_7_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_7_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_ple_gelu);
  #endif
  all_tensors["layers_7_ple_gelu"] = layers_7_ple_gelu;
  void *layers_7_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_7_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_ple_input);
  #endif
  all_tensors["layers_7_ple_input"] = layers_7_ple_input;
  void *layers_7_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_7_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_ple_gated);
  #endif
  all_tensors["layers_7_ple_gated"] = layers_7_ple_gated;
  void *layers_7_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_7_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_ple_project);
  #endif
  all_tensors["layers_7_ple_project"] = layers_7_ple_project;
  void *layers_7_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_7_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_ple_post);
  #endif
  all_tensors["layers_7_ple_post"] = layers_7_ple_post;
  void *layers_7_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_7_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_ple_residual);
  #endif
  all_tensors["layers_7_ple_residual"] = layers_7_ple_residual;
  void *layers_7_scaled;
  CUDA_CHECK(cudaMalloc(&layers_7_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_7_scaled);
  #endif
  all_tensors["layers_7_scaled"] = layers_7_scaled;
  void *layers_8_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_8_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_input_norm);
  #endif
  all_tensors["layers_8_input_norm"] = layers_8_input_norm;
  void *layers_8_qkv;
  CUDA_CHECK(cudaMalloc(&layers_8_qkv, 5120));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_qkv);
  #endif
  all_tensors["layers_8_qkv"] = layers_8_qkv;
  void *layers_8_q;
  CUDA_CHECK(cudaMalloc(&layers_8_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_q);
  #endif
  all_tensors["layers_8_q"] = layers_8_q;
  void *layers_8_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_8_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_q_norm);
  #endif
  all_tensors["layers_8_q_norm"] = layers_8_q_norm;
  void *layers_8_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_8_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_q_rope);
  #endif
  all_tensors["layers_8_q_rope"] = layers_8_q_rope;
  void *layers_8_k;
  CUDA_CHECK(cudaMalloc(&layers_8_k, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_k);
  #endif
  all_tensors["layers_8_k"] = layers_8_k;
  void *layers_8_v;
  CUDA_CHECK(cudaMalloc(&layers_8_v, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_v);
  #endif
  all_tensors["layers_8_v"] = layers_8_v;
  void *layers_8_k_norm;
  CUDA_CHECK(cudaMalloc(&layers_8_k_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_k_norm);
  #endif
  all_tensors["layers_8_k_norm"] = layers_8_k_norm;
  void *layers_8_k_rope;
  CUDA_CHECK(cudaMalloc(&layers_8_k_rope, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_k_rope);
  #endif
  all_tensors["layers_8_k_rope"] = layers_8_k_rope;
  void *layers_8_v_norm;
  CUDA_CHECK(cudaMalloc(&layers_8_v_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_v_norm);
  #endif
  all_tensors["layers_8_v_norm"] = layers_8_v_norm;
  void *layers_8_attention;
  CUDA_CHECK(cudaMalloc(&layers_8_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_attention);
  #endif
  all_tensors["layers_8_attention"] = layers_8_attention;
  void *layers_8_o;
  CUDA_CHECK(cudaMalloc(&layers_8_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_o);
  #endif
  all_tensors["layers_8_o"] = layers_8_o;
  void *layers_8_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_8_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_post_attention);
  #endif
  all_tensors["layers_8_post_attention"] = layers_8_post_attention;
  void *layers_8_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_8_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_attn_residual);
  #endif
  all_tensors["layers_8_attn_residual"] = layers_8_attn_residual;
  void *layers_8_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_8_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_pre_ff);
  #endif
  all_tensors["layers_8_pre_ff"] = layers_8_pre_ff;
  void *layers_8_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_8_gate_up, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_gate_up);
  #endif
  all_tensors["layers_8_gate_up"] = layers_8_gate_up;
  void *layers_8_activation;
  CUDA_CHECK(cudaMalloc(&layers_8_activation, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_activation);
  #endif
  all_tensors["layers_8_activation"] = layers_8_activation;
  void *layers_8_down;
  CUDA_CHECK(cudaMalloc(&layers_8_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_down);
  #endif
  all_tensors["layers_8_down"] = layers_8_down;
  void *layers_8_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_8_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_post_ff);
  #endif
  all_tensors["layers_8_post_ff"] = layers_8_post_ff;
  void *layers_8_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_8_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_ff_residual);
  #endif
  all_tensors["layers_8_ff_residual"] = layers_8_ff_residual;
  void *layers_8_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_8_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_ple_gate);
  #endif
  all_tensors["layers_8_ple_gate"] = layers_8_ple_gate;
  void *layers_8_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_8_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_ple_gelu);
  #endif
  all_tensors["layers_8_ple_gelu"] = layers_8_ple_gelu;
  void *layers_8_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_8_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_ple_input);
  #endif
  all_tensors["layers_8_ple_input"] = layers_8_ple_input;
  void *layers_8_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_8_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_ple_gated);
  #endif
  all_tensors["layers_8_ple_gated"] = layers_8_ple_gated;
  void *layers_8_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_8_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_ple_project);
  #endif
  all_tensors["layers_8_ple_project"] = layers_8_ple_project;
  void *layers_8_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_8_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_ple_post);
  #endif
  all_tensors["layers_8_ple_post"] = layers_8_ple_post;
  void *layers_8_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_8_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_ple_residual);
  #endif
  all_tensors["layers_8_ple_residual"] = layers_8_ple_residual;
  void *layers_8_scaled;
  CUDA_CHECK(cudaMalloc(&layers_8_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_8_scaled);
  #endif
  all_tensors["layers_8_scaled"] = layers_8_scaled;
  void *layers_9_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_9_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_input_norm);
  #endif
  all_tensors["layers_9_input_norm"] = layers_9_input_norm;
  void *layers_9_qkv;
  CUDA_CHECK(cudaMalloc(&layers_9_qkv, 10240));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_qkv);
  #endif
  all_tensors["layers_9_qkv"] = layers_9_qkv;
  void *layers_9_q;
  CUDA_CHECK(cudaMalloc(&layers_9_q, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_q);
  #endif
  all_tensors["layers_9_q"] = layers_9_q;
  void *layers_9_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_9_q_norm, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_q_norm);
  #endif
  all_tensors["layers_9_q_norm"] = layers_9_q_norm;
  void *layers_9_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_9_q_rope, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_q_rope);
  #endif
  all_tensors["layers_9_q_rope"] = layers_9_q_rope;
  void *layers_9_k;
  CUDA_CHECK(cudaMalloc(&layers_9_k, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_k);
  #endif
  all_tensors["layers_9_k"] = layers_9_k;
  void *layers_9_v;
  CUDA_CHECK(cudaMalloc(&layers_9_v, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_v);
  #endif
  all_tensors["layers_9_v"] = layers_9_v;
  void *layers_9_k_norm;
  CUDA_CHECK(cudaMalloc(&layers_9_k_norm, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_k_norm);
  #endif
  all_tensors["layers_9_k_norm"] = layers_9_k_norm;
  void *layers_9_k_rope;
  CUDA_CHECK(cudaMalloc(&layers_9_k_rope, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_k_rope);
  #endif
  all_tensors["layers_9_k_rope"] = layers_9_k_rope;
  void *layers_9_v_norm;
  CUDA_CHECK(cudaMalloc(&layers_9_v_norm, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_v_norm);
  #endif
  all_tensors["layers_9_v_norm"] = layers_9_v_norm;
  void *layers_9_attention;
  CUDA_CHECK(cudaMalloc(&layers_9_attention, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_attention);
  #endif
  all_tensors["layers_9_attention"] = layers_9_attention;
  void *layers_9_o;
  CUDA_CHECK(cudaMalloc(&layers_9_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_o);
  #endif
  all_tensors["layers_9_o"] = layers_9_o;
  void *layers_9_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_9_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_post_attention);
  #endif
  all_tensors["layers_9_post_attention"] = layers_9_post_attention;
  void *layers_9_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_9_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_attn_residual);
  #endif
  all_tensors["layers_9_attn_residual"] = layers_9_attn_residual;
  void *layers_9_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_9_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_pre_ff);
  #endif
  all_tensors["layers_9_pre_ff"] = layers_9_pre_ff;
  void *layers_9_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_9_gate_up, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_gate_up);
  #endif
  all_tensors["layers_9_gate_up"] = layers_9_gate_up;
  void *layers_9_activation;
  CUDA_CHECK(cudaMalloc(&layers_9_activation, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_activation);
  #endif
  all_tensors["layers_9_activation"] = layers_9_activation;
  void *layers_9_down;
  CUDA_CHECK(cudaMalloc(&layers_9_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_down);
  #endif
  all_tensors["layers_9_down"] = layers_9_down;
  void *layers_9_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_9_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_post_ff);
  #endif
  all_tensors["layers_9_post_ff"] = layers_9_post_ff;
  void *layers_9_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_9_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_ff_residual);
  #endif
  all_tensors["layers_9_ff_residual"] = layers_9_ff_residual;
  void *layers_9_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_9_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_ple_gate);
  #endif
  all_tensors["layers_9_ple_gate"] = layers_9_ple_gate;
  void *layers_9_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_9_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_ple_gelu);
  #endif
  all_tensors["layers_9_ple_gelu"] = layers_9_ple_gelu;
  void *layers_9_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_9_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_ple_input);
  #endif
  all_tensors["layers_9_ple_input"] = layers_9_ple_input;
  void *layers_9_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_9_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_ple_gated);
  #endif
  all_tensors["layers_9_ple_gated"] = layers_9_ple_gated;
  void *layers_9_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_9_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_ple_project);
  #endif
  all_tensors["layers_9_ple_project"] = layers_9_ple_project;
  void *layers_9_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_9_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_ple_post);
  #endif
  all_tensors["layers_9_ple_post"] = layers_9_ple_post;
  void *layers_9_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_9_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_ple_residual);
  #endif
  all_tensors["layers_9_ple_residual"] = layers_9_ple_residual;
  void *layers_9_scaled;
  CUDA_CHECK(cudaMalloc(&layers_9_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_9_scaled);
  #endif
  all_tensors["layers_9_scaled"] = layers_9_scaled;
  void *layers_10_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_10_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_input_norm);
  #endif
  all_tensors["layers_10_input_norm"] = layers_10_input_norm;
  void *layers_10_qkv;
  CUDA_CHECK(cudaMalloc(&layers_10_qkv, 5120));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_qkv);
  #endif
  all_tensors["layers_10_qkv"] = layers_10_qkv;
  void *layers_10_q;
  CUDA_CHECK(cudaMalloc(&layers_10_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_q);
  #endif
  all_tensors["layers_10_q"] = layers_10_q;
  void *layers_10_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_10_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_q_norm);
  #endif
  all_tensors["layers_10_q_norm"] = layers_10_q_norm;
  void *layers_10_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_10_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_q_rope);
  #endif
  all_tensors["layers_10_q_rope"] = layers_10_q_rope;
  void *layers_10_k;
  CUDA_CHECK(cudaMalloc(&layers_10_k, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_k);
  #endif
  all_tensors["layers_10_k"] = layers_10_k;
  void *layers_10_v;
  CUDA_CHECK(cudaMalloc(&layers_10_v, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_v);
  #endif
  all_tensors["layers_10_v"] = layers_10_v;
  void *layers_10_k_norm;
  CUDA_CHECK(cudaMalloc(&layers_10_k_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_k_norm);
  #endif
  all_tensors["layers_10_k_norm"] = layers_10_k_norm;
  void *layers_10_k_rope;
  CUDA_CHECK(cudaMalloc(&layers_10_k_rope, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_k_rope);
  #endif
  all_tensors["layers_10_k_rope"] = layers_10_k_rope;
  void *layers_10_v_norm;
  CUDA_CHECK(cudaMalloc(&layers_10_v_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_v_norm);
  #endif
  all_tensors["layers_10_v_norm"] = layers_10_v_norm;
  void *layers_10_attention;
  CUDA_CHECK(cudaMalloc(&layers_10_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_attention);
  #endif
  all_tensors["layers_10_attention"] = layers_10_attention;
  void *layers_10_o;
  CUDA_CHECK(cudaMalloc(&layers_10_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_o);
  #endif
  all_tensors["layers_10_o"] = layers_10_o;
  void *layers_10_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_10_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_post_attention);
  #endif
  all_tensors["layers_10_post_attention"] = layers_10_post_attention;
  void *layers_10_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_10_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_attn_residual);
  #endif
  all_tensors["layers_10_attn_residual"] = layers_10_attn_residual;
  void *layers_10_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_10_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_pre_ff);
  #endif
  all_tensors["layers_10_pre_ff"] = layers_10_pre_ff;
  void *layers_10_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_10_gate_up, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_gate_up);
  #endif
  all_tensors["layers_10_gate_up"] = layers_10_gate_up;
  void *layers_10_activation;
  CUDA_CHECK(cudaMalloc(&layers_10_activation, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_activation);
  #endif
  all_tensors["layers_10_activation"] = layers_10_activation;
  void *layers_10_down;
  CUDA_CHECK(cudaMalloc(&layers_10_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_down);
  #endif
  all_tensors["layers_10_down"] = layers_10_down;
  void *layers_10_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_10_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_post_ff);
  #endif
  all_tensors["layers_10_post_ff"] = layers_10_post_ff;
  void *layers_10_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_10_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_ff_residual);
  #endif
  all_tensors["layers_10_ff_residual"] = layers_10_ff_residual;
  void *layers_10_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_10_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_ple_gate);
  #endif
  all_tensors["layers_10_ple_gate"] = layers_10_ple_gate;
  void *layers_10_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_10_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_ple_gelu);
  #endif
  all_tensors["layers_10_ple_gelu"] = layers_10_ple_gelu;
  void *layers_10_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_10_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_ple_input);
  #endif
  all_tensors["layers_10_ple_input"] = layers_10_ple_input;
  void *layers_10_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_10_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_ple_gated);
  #endif
  all_tensors["layers_10_ple_gated"] = layers_10_ple_gated;
  void *layers_10_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_10_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_ple_project);
  #endif
  all_tensors["layers_10_ple_project"] = layers_10_ple_project;
  void *layers_10_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_10_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_ple_post);
  #endif
  all_tensors["layers_10_ple_post"] = layers_10_ple_post;
  void *layers_10_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_10_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_ple_residual);
  #endif
  all_tensors["layers_10_ple_residual"] = layers_10_ple_residual;
  void *layers_10_scaled;
  CUDA_CHECK(cudaMalloc(&layers_10_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_10_scaled);
  #endif
  all_tensors["layers_10_scaled"] = layers_10_scaled;
  void *layers_11_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_11_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_input_norm);
  #endif
  all_tensors["layers_11_input_norm"] = layers_11_input_norm;
  void *layers_11_qkv;
  CUDA_CHECK(cudaMalloc(&layers_11_qkv, 5120));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_qkv);
  #endif
  all_tensors["layers_11_qkv"] = layers_11_qkv;
  void *layers_11_q;
  CUDA_CHECK(cudaMalloc(&layers_11_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_q);
  #endif
  all_tensors["layers_11_q"] = layers_11_q;
  void *layers_11_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_11_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_q_norm);
  #endif
  all_tensors["layers_11_q_norm"] = layers_11_q_norm;
  void *layers_11_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_11_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_q_rope);
  #endif
  all_tensors["layers_11_q_rope"] = layers_11_q_rope;
  void *layers_11_k;
  CUDA_CHECK(cudaMalloc(&layers_11_k, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_k);
  #endif
  all_tensors["layers_11_k"] = layers_11_k;
  void *layers_11_v;
  CUDA_CHECK(cudaMalloc(&layers_11_v, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_v);
  #endif
  all_tensors["layers_11_v"] = layers_11_v;
  void *layers_11_k_norm;
  CUDA_CHECK(cudaMalloc(&layers_11_k_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_k_norm);
  #endif
  all_tensors["layers_11_k_norm"] = layers_11_k_norm;
  void *layers_11_k_rope;
  CUDA_CHECK(cudaMalloc(&layers_11_k_rope, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_k_rope);
  #endif
  all_tensors["layers_11_k_rope"] = layers_11_k_rope;
  void *layers_11_v_norm;
  CUDA_CHECK(cudaMalloc(&layers_11_v_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_v_norm);
  #endif
  all_tensors["layers_11_v_norm"] = layers_11_v_norm;
  void *layers_11_attention;
  CUDA_CHECK(cudaMalloc(&layers_11_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_attention);
  #endif
  all_tensors["layers_11_attention"] = layers_11_attention;
  void *layers_11_o;
  CUDA_CHECK(cudaMalloc(&layers_11_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_o);
  #endif
  all_tensors["layers_11_o"] = layers_11_o;
  void *layers_11_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_11_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_post_attention);
  #endif
  all_tensors["layers_11_post_attention"] = layers_11_post_attention;
  void *layers_11_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_11_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_attn_residual);
  #endif
  all_tensors["layers_11_attn_residual"] = layers_11_attn_residual;
  void *layers_11_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_11_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_pre_ff);
  #endif
  all_tensors["layers_11_pre_ff"] = layers_11_pre_ff;
  void *layers_11_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_11_gate_up, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_gate_up);
  #endif
  all_tensors["layers_11_gate_up"] = layers_11_gate_up;
  void *layers_11_activation;
  CUDA_CHECK(cudaMalloc(&layers_11_activation, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_activation);
  #endif
  all_tensors["layers_11_activation"] = layers_11_activation;
  void *layers_11_down;
  CUDA_CHECK(cudaMalloc(&layers_11_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_down);
  #endif
  all_tensors["layers_11_down"] = layers_11_down;
  void *layers_11_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_11_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_post_ff);
  #endif
  all_tensors["layers_11_post_ff"] = layers_11_post_ff;
  void *layers_11_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_11_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_ff_residual);
  #endif
  all_tensors["layers_11_ff_residual"] = layers_11_ff_residual;
  void *layers_11_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_11_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_ple_gate);
  #endif
  all_tensors["layers_11_ple_gate"] = layers_11_ple_gate;
  void *layers_11_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_11_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_ple_gelu);
  #endif
  all_tensors["layers_11_ple_gelu"] = layers_11_ple_gelu;
  void *layers_11_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_11_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_ple_input);
  #endif
  all_tensors["layers_11_ple_input"] = layers_11_ple_input;
  void *layers_11_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_11_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_ple_gated);
  #endif
  all_tensors["layers_11_ple_gated"] = layers_11_ple_gated;
  void *layers_11_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_11_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_ple_project);
  #endif
  all_tensors["layers_11_ple_project"] = layers_11_ple_project;
  void *layers_11_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_11_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_ple_post);
  #endif
  all_tensors["layers_11_ple_post"] = layers_11_ple_post;
  void *layers_11_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_11_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_ple_residual);
  #endif
  all_tensors["layers_11_ple_residual"] = layers_11_ple_residual;
  void *layers_11_scaled;
  CUDA_CHECK(cudaMalloc(&layers_11_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_11_scaled);
  #endif
  all_tensors["layers_11_scaled"] = layers_11_scaled;
  void *layers_12_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_12_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_input_norm);
  #endif
  all_tensors["layers_12_input_norm"] = layers_12_input_norm;
  void *layers_12_qkv;
  CUDA_CHECK(cudaMalloc(&layers_12_qkv, 5120));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_qkv);
  #endif
  all_tensors["layers_12_qkv"] = layers_12_qkv;
  void *layers_12_q;
  CUDA_CHECK(cudaMalloc(&layers_12_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_q);
  #endif
  all_tensors["layers_12_q"] = layers_12_q;
  void *layers_12_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_12_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_q_norm);
  #endif
  all_tensors["layers_12_q_norm"] = layers_12_q_norm;
  void *layers_12_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_12_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_q_rope);
  #endif
  all_tensors["layers_12_q_rope"] = layers_12_q_rope;
  void *layers_12_k;
  CUDA_CHECK(cudaMalloc(&layers_12_k, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_k);
  #endif
  all_tensors["layers_12_k"] = layers_12_k;
  void *layers_12_v;
  CUDA_CHECK(cudaMalloc(&layers_12_v, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_v);
  #endif
  all_tensors["layers_12_v"] = layers_12_v;
  void *layers_12_k_norm;
  CUDA_CHECK(cudaMalloc(&layers_12_k_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_k_norm);
  #endif
  all_tensors["layers_12_k_norm"] = layers_12_k_norm;
  void *layers_12_k_rope;
  CUDA_CHECK(cudaMalloc(&layers_12_k_rope, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_k_rope);
  #endif
  all_tensors["layers_12_k_rope"] = layers_12_k_rope;
  void *layers_12_v_norm;
  CUDA_CHECK(cudaMalloc(&layers_12_v_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_v_norm);
  #endif
  all_tensors["layers_12_v_norm"] = layers_12_v_norm;
  void *layers_12_attention;
  CUDA_CHECK(cudaMalloc(&layers_12_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_attention);
  #endif
  all_tensors["layers_12_attention"] = layers_12_attention;
  void *layers_12_o;
  CUDA_CHECK(cudaMalloc(&layers_12_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_o);
  #endif
  all_tensors["layers_12_o"] = layers_12_o;
  void *layers_12_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_12_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_post_attention);
  #endif
  all_tensors["layers_12_post_attention"] = layers_12_post_attention;
  void *layers_12_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_12_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_attn_residual);
  #endif
  all_tensors["layers_12_attn_residual"] = layers_12_attn_residual;
  void *layers_12_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_12_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_pre_ff);
  #endif
  all_tensors["layers_12_pre_ff"] = layers_12_pre_ff;
  void *layers_12_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_12_gate_up, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_gate_up);
  #endif
  all_tensors["layers_12_gate_up"] = layers_12_gate_up;
  void *layers_12_activation;
  CUDA_CHECK(cudaMalloc(&layers_12_activation, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_activation);
  #endif
  all_tensors["layers_12_activation"] = layers_12_activation;
  void *layers_12_down;
  CUDA_CHECK(cudaMalloc(&layers_12_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_down);
  #endif
  all_tensors["layers_12_down"] = layers_12_down;
  void *layers_12_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_12_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_post_ff);
  #endif
  all_tensors["layers_12_post_ff"] = layers_12_post_ff;
  void *layers_12_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_12_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_ff_residual);
  #endif
  all_tensors["layers_12_ff_residual"] = layers_12_ff_residual;
  void *layers_12_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_12_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_ple_gate);
  #endif
  all_tensors["layers_12_ple_gate"] = layers_12_ple_gate;
  void *layers_12_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_12_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_ple_gelu);
  #endif
  all_tensors["layers_12_ple_gelu"] = layers_12_ple_gelu;
  void *layers_12_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_12_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_ple_input);
  #endif
  all_tensors["layers_12_ple_input"] = layers_12_ple_input;
  void *layers_12_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_12_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_ple_gated);
  #endif
  all_tensors["layers_12_ple_gated"] = layers_12_ple_gated;
  void *layers_12_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_12_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_ple_project);
  #endif
  all_tensors["layers_12_ple_project"] = layers_12_ple_project;
  void *layers_12_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_12_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_ple_post);
  #endif
  all_tensors["layers_12_ple_post"] = layers_12_ple_post;
  void *layers_12_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_12_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_ple_residual);
  #endif
  all_tensors["layers_12_ple_residual"] = layers_12_ple_residual;
  void *layers_12_scaled;
  CUDA_CHECK(cudaMalloc(&layers_12_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_12_scaled);
  #endif
  all_tensors["layers_12_scaled"] = layers_12_scaled;
  void *layers_13_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_13_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_input_norm);
  #endif
  all_tensors["layers_13_input_norm"] = layers_13_input_norm;
  void *layers_13_qkv;
  CUDA_CHECK(cudaMalloc(&layers_13_qkv, 5120));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_qkv);
  #endif
  all_tensors["layers_13_qkv"] = layers_13_qkv;
  void *layers_13_q;
  CUDA_CHECK(cudaMalloc(&layers_13_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_q);
  #endif
  all_tensors["layers_13_q"] = layers_13_q;
  void *layers_13_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_13_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_q_norm);
  #endif
  all_tensors["layers_13_q_norm"] = layers_13_q_norm;
  void *layers_13_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_13_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_q_rope);
  #endif
  all_tensors["layers_13_q_rope"] = layers_13_q_rope;
  void *layers_13_k;
  CUDA_CHECK(cudaMalloc(&layers_13_k, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_k);
  #endif
  all_tensors["layers_13_k"] = layers_13_k;
  void *layers_13_v;
  CUDA_CHECK(cudaMalloc(&layers_13_v, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_v);
  #endif
  all_tensors["layers_13_v"] = layers_13_v;
  void *layers_13_k_norm;
  CUDA_CHECK(cudaMalloc(&layers_13_k_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_k_norm);
  #endif
  all_tensors["layers_13_k_norm"] = layers_13_k_norm;
  void *layers_13_k_rope;
  CUDA_CHECK(cudaMalloc(&layers_13_k_rope, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_k_rope);
  #endif
  all_tensors["layers_13_k_rope"] = layers_13_k_rope;
  void *layers_13_v_norm;
  CUDA_CHECK(cudaMalloc(&layers_13_v_norm, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_v_norm);
  #endif
  all_tensors["layers_13_v_norm"] = layers_13_v_norm;
  void *layers_13_attention;
  CUDA_CHECK(cudaMalloc(&layers_13_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_attention);
  #endif
  all_tensors["layers_13_attention"] = layers_13_attention;
  void *layers_13_o;
  CUDA_CHECK(cudaMalloc(&layers_13_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_o);
  #endif
  all_tensors["layers_13_o"] = layers_13_o;
  void *layers_13_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_13_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_post_attention);
  #endif
  all_tensors["layers_13_post_attention"] = layers_13_post_attention;
  void *layers_13_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_13_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_attn_residual);
  #endif
  all_tensors["layers_13_attn_residual"] = layers_13_attn_residual;
  void *layers_13_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_13_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_pre_ff);
  #endif
  all_tensors["layers_13_pre_ff"] = layers_13_pre_ff;
  void *layers_13_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_13_gate_up, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_gate_up);
  #endif
  all_tensors["layers_13_gate_up"] = layers_13_gate_up;
  void *layers_13_activation;
  CUDA_CHECK(cudaMalloc(&layers_13_activation, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_activation);
  #endif
  all_tensors["layers_13_activation"] = layers_13_activation;
  void *layers_13_down;
  CUDA_CHECK(cudaMalloc(&layers_13_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_down);
  #endif
  all_tensors["layers_13_down"] = layers_13_down;
  void *layers_13_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_13_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_post_ff);
  #endif
  all_tensors["layers_13_post_ff"] = layers_13_post_ff;
  void *layers_13_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_13_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_ff_residual);
  #endif
  all_tensors["layers_13_ff_residual"] = layers_13_ff_residual;
  void *layers_13_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_13_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_ple_gate);
  #endif
  all_tensors["layers_13_ple_gate"] = layers_13_ple_gate;
  void *layers_13_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_13_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_ple_gelu);
  #endif
  all_tensors["layers_13_ple_gelu"] = layers_13_ple_gelu;
  void *layers_13_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_13_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_ple_input);
  #endif
  all_tensors["layers_13_ple_input"] = layers_13_ple_input;
  void *layers_13_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_13_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_ple_gated);
  #endif
  all_tensors["layers_13_ple_gated"] = layers_13_ple_gated;
  void *layers_13_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_13_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_ple_project);
  #endif
  all_tensors["layers_13_ple_project"] = layers_13_ple_project;
  void *layers_13_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_13_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_ple_post);
  #endif
  all_tensors["layers_13_ple_post"] = layers_13_ple_post;
  void *layers_13_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_13_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_ple_residual);
  #endif
  all_tensors["layers_13_ple_residual"] = layers_13_ple_residual;
  void *layers_13_scaled;
  CUDA_CHECK(cudaMalloc(&layers_13_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_13_scaled);
  #endif
  all_tensors["layers_13_scaled"] = layers_13_scaled;
  void *layers_14_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_14_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_input_norm);
  #endif
  all_tensors["layers_14_input_norm"] = layers_14_input_norm;
  void *layers_14_qkv;
  CUDA_CHECK(cudaMalloc(&layers_14_qkv, 10240));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_qkv);
  #endif
  all_tensors["layers_14_qkv"] = layers_14_qkv;
  void *layers_14_q;
  CUDA_CHECK(cudaMalloc(&layers_14_q, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_q);
  #endif
  all_tensors["layers_14_q"] = layers_14_q;
  void *layers_14_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_14_q_norm, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_q_norm);
  #endif
  all_tensors["layers_14_q_norm"] = layers_14_q_norm;
  void *layers_14_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_14_q_rope, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_q_rope);
  #endif
  all_tensors["layers_14_q_rope"] = layers_14_q_rope;
  void *layers_14_k;
  CUDA_CHECK(cudaMalloc(&layers_14_k, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_k);
  #endif
  all_tensors["layers_14_k"] = layers_14_k;
  void *layers_14_v;
  CUDA_CHECK(cudaMalloc(&layers_14_v, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_v);
  #endif
  all_tensors["layers_14_v"] = layers_14_v;
  void *layers_14_k_norm;
  CUDA_CHECK(cudaMalloc(&layers_14_k_norm, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_k_norm);
  #endif
  all_tensors["layers_14_k_norm"] = layers_14_k_norm;
  void *layers_14_k_rope;
  CUDA_CHECK(cudaMalloc(&layers_14_k_rope, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_k_rope);
  #endif
  all_tensors["layers_14_k_rope"] = layers_14_k_rope;
  void *layers_14_v_norm;
  CUDA_CHECK(cudaMalloc(&layers_14_v_norm, 1024));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_v_norm);
  #endif
  all_tensors["layers_14_v_norm"] = layers_14_v_norm;
  void *layers_14_attention;
  CUDA_CHECK(cudaMalloc(&layers_14_attention, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_attention);
  #endif
  all_tensors["layers_14_attention"] = layers_14_attention;
  void *layers_14_o;
  CUDA_CHECK(cudaMalloc(&layers_14_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_o);
  #endif
  all_tensors["layers_14_o"] = layers_14_o;
  void *layers_14_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_14_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_post_attention);
  #endif
  all_tensors["layers_14_post_attention"] = layers_14_post_attention;
  void *layers_14_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_14_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_attn_residual);
  #endif
  all_tensors["layers_14_attn_residual"] = layers_14_attn_residual;
  void *layers_14_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_14_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_pre_ff);
  #endif
  all_tensors["layers_14_pre_ff"] = layers_14_pre_ff;
  void *layers_14_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_14_gate_up, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_gate_up);
  #endif
  all_tensors["layers_14_gate_up"] = layers_14_gate_up;
  void *layers_14_activation;
  CUDA_CHECK(cudaMalloc(&layers_14_activation, 12288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_activation);
  #endif
  all_tensors["layers_14_activation"] = layers_14_activation;
  void *layers_14_down;
  CUDA_CHECK(cudaMalloc(&layers_14_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_down);
  #endif
  all_tensors["layers_14_down"] = layers_14_down;
  void *layers_14_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_14_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_post_ff);
  #endif
  all_tensors["layers_14_post_ff"] = layers_14_post_ff;
  void *layers_14_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_14_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_ff_residual);
  #endif
  all_tensors["layers_14_ff_residual"] = layers_14_ff_residual;
  void *layers_14_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_14_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_ple_gate);
  #endif
  all_tensors["layers_14_ple_gate"] = layers_14_ple_gate;
  void *layers_14_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_14_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_ple_gelu);
  #endif
  all_tensors["layers_14_ple_gelu"] = layers_14_ple_gelu;
  void *layers_14_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_14_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_ple_input);
  #endif
  all_tensors["layers_14_ple_input"] = layers_14_ple_input;
  void *layers_14_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_14_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_ple_gated);
  #endif
  all_tensors["layers_14_ple_gated"] = layers_14_ple_gated;
  void *layers_14_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_14_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_ple_project);
  #endif
  all_tensors["layers_14_ple_project"] = layers_14_ple_project;
  void *layers_14_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_14_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_ple_post);
  #endif
  all_tensors["layers_14_ple_post"] = layers_14_ple_post;
  void *layers_14_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_14_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_ple_residual);
  #endif
  all_tensors["layers_14_ple_residual"] = layers_14_ple_residual;
  void *layers_14_scaled;
  CUDA_CHECK(cudaMalloc(&layers_14_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_14_scaled);
  #endif
  all_tensors["layers_14_scaled"] = layers_14_scaled;
  void *layers_15_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_15_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_input_norm);
  #endif
  all_tensors["layers_15_input_norm"] = layers_15_input_norm;
  void *layers_15_qkv;
  CUDA_CHECK(cudaMalloc(&layers_15_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_qkv);
  #endif
  all_tensors["layers_15_qkv"] = layers_15_qkv;
  void *layers_15_q;
  CUDA_CHECK(cudaMalloc(&layers_15_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_q);
  #endif
  all_tensors["layers_15_q"] = layers_15_q;
  void *layers_15_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_15_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_q_norm);
  #endif
  all_tensors["layers_15_q_norm"] = layers_15_q_norm;
  void *layers_15_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_15_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_q_rope);
  #endif
  all_tensors["layers_15_q_rope"] = layers_15_q_rope;
  void *layers_15_attention;
  CUDA_CHECK(cudaMalloc(&layers_15_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_attention);
  #endif
  all_tensors["layers_15_attention"] = layers_15_attention;
  void *layers_15_o;
  CUDA_CHECK(cudaMalloc(&layers_15_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_o);
  #endif
  all_tensors["layers_15_o"] = layers_15_o;
  void *layers_15_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_15_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_post_attention);
  #endif
  all_tensors["layers_15_post_attention"] = layers_15_post_attention;
  void *layers_15_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_15_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_attn_residual);
  #endif
  all_tensors["layers_15_attn_residual"] = layers_15_attn_residual;
  void *layers_15_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_15_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_pre_ff);
  #endif
  all_tensors["layers_15_pre_ff"] = layers_15_pre_ff;
  void *layers_15_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_15_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_gate_up);
  #endif
  all_tensors["layers_15_gate_up"] = layers_15_gate_up;
  void *layers_15_activation;
  CUDA_CHECK(cudaMalloc(&layers_15_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_activation);
  #endif
  all_tensors["layers_15_activation"] = layers_15_activation;
  void *layers_15_down;
  CUDA_CHECK(cudaMalloc(&layers_15_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_down);
  #endif
  all_tensors["layers_15_down"] = layers_15_down;
  void *layers_15_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_15_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_post_ff);
  #endif
  all_tensors["layers_15_post_ff"] = layers_15_post_ff;
  void *layers_15_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_15_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_ff_residual);
  #endif
  all_tensors["layers_15_ff_residual"] = layers_15_ff_residual;
  void *layers_15_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_15_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_ple_gate);
  #endif
  all_tensors["layers_15_ple_gate"] = layers_15_ple_gate;
  void *layers_15_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_15_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_ple_gelu);
  #endif
  all_tensors["layers_15_ple_gelu"] = layers_15_ple_gelu;
  void *layers_15_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_15_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_ple_input);
  #endif
  all_tensors["layers_15_ple_input"] = layers_15_ple_input;
  void *layers_15_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_15_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_ple_gated);
  #endif
  all_tensors["layers_15_ple_gated"] = layers_15_ple_gated;
  void *layers_15_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_15_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_ple_project);
  #endif
  all_tensors["layers_15_ple_project"] = layers_15_ple_project;
  void *layers_15_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_15_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_ple_post);
  #endif
  all_tensors["layers_15_ple_post"] = layers_15_ple_post;
  void *layers_15_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_15_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_ple_residual);
  #endif
  all_tensors["layers_15_ple_residual"] = layers_15_ple_residual;
  void *layers_15_scaled;
  CUDA_CHECK(cudaMalloc(&layers_15_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_15_scaled);
  #endif
  all_tensors["layers_15_scaled"] = layers_15_scaled;
  void *layers_16_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_16_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_input_norm);
  #endif
  all_tensors["layers_16_input_norm"] = layers_16_input_norm;
  void *layers_16_qkv;
  CUDA_CHECK(cudaMalloc(&layers_16_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_qkv);
  #endif
  all_tensors["layers_16_qkv"] = layers_16_qkv;
  void *layers_16_q;
  CUDA_CHECK(cudaMalloc(&layers_16_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_q);
  #endif
  all_tensors["layers_16_q"] = layers_16_q;
  void *layers_16_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_16_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_q_norm);
  #endif
  all_tensors["layers_16_q_norm"] = layers_16_q_norm;
  void *layers_16_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_16_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_q_rope);
  #endif
  all_tensors["layers_16_q_rope"] = layers_16_q_rope;
  void *layers_16_attention;
  CUDA_CHECK(cudaMalloc(&layers_16_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_attention);
  #endif
  all_tensors["layers_16_attention"] = layers_16_attention;
  void *layers_16_o;
  CUDA_CHECK(cudaMalloc(&layers_16_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_o);
  #endif
  all_tensors["layers_16_o"] = layers_16_o;
  void *layers_16_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_16_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_post_attention);
  #endif
  all_tensors["layers_16_post_attention"] = layers_16_post_attention;
  void *layers_16_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_16_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_attn_residual);
  #endif
  all_tensors["layers_16_attn_residual"] = layers_16_attn_residual;
  void *layers_16_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_16_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_pre_ff);
  #endif
  all_tensors["layers_16_pre_ff"] = layers_16_pre_ff;
  void *layers_16_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_16_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_gate_up);
  #endif
  all_tensors["layers_16_gate_up"] = layers_16_gate_up;
  void *layers_16_activation;
  CUDA_CHECK(cudaMalloc(&layers_16_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_activation);
  #endif
  all_tensors["layers_16_activation"] = layers_16_activation;
  void *layers_16_down;
  CUDA_CHECK(cudaMalloc(&layers_16_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_down);
  #endif
  all_tensors["layers_16_down"] = layers_16_down;
  void *layers_16_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_16_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_post_ff);
  #endif
  all_tensors["layers_16_post_ff"] = layers_16_post_ff;
  void *layers_16_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_16_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_ff_residual);
  #endif
  all_tensors["layers_16_ff_residual"] = layers_16_ff_residual;
  void *layers_16_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_16_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_ple_gate);
  #endif
  all_tensors["layers_16_ple_gate"] = layers_16_ple_gate;
  void *layers_16_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_16_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_ple_gelu);
  #endif
  all_tensors["layers_16_ple_gelu"] = layers_16_ple_gelu;
  void *layers_16_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_16_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_ple_input);
  #endif
  all_tensors["layers_16_ple_input"] = layers_16_ple_input;
  void *layers_16_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_16_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_ple_gated);
  #endif
  all_tensors["layers_16_ple_gated"] = layers_16_ple_gated;
  void *layers_16_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_16_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_ple_project);
  #endif
  all_tensors["layers_16_ple_project"] = layers_16_ple_project;
  void *layers_16_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_16_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_ple_post);
  #endif
  all_tensors["layers_16_ple_post"] = layers_16_ple_post;
  void *layers_16_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_16_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_ple_residual);
  #endif
  all_tensors["layers_16_ple_residual"] = layers_16_ple_residual;
  void *layers_16_scaled;
  CUDA_CHECK(cudaMalloc(&layers_16_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_16_scaled);
  #endif
  all_tensors["layers_16_scaled"] = layers_16_scaled;
  void *layers_17_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_17_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_input_norm);
  #endif
  all_tensors["layers_17_input_norm"] = layers_17_input_norm;
  void *layers_17_qkv;
  CUDA_CHECK(cudaMalloc(&layers_17_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_qkv);
  #endif
  all_tensors["layers_17_qkv"] = layers_17_qkv;
  void *layers_17_q;
  CUDA_CHECK(cudaMalloc(&layers_17_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_q);
  #endif
  all_tensors["layers_17_q"] = layers_17_q;
  void *layers_17_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_17_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_q_norm);
  #endif
  all_tensors["layers_17_q_norm"] = layers_17_q_norm;
  void *layers_17_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_17_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_q_rope);
  #endif
  all_tensors["layers_17_q_rope"] = layers_17_q_rope;
  void *layers_17_attention;
  CUDA_CHECK(cudaMalloc(&layers_17_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_attention);
  #endif
  all_tensors["layers_17_attention"] = layers_17_attention;
  void *layers_17_o;
  CUDA_CHECK(cudaMalloc(&layers_17_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_o);
  #endif
  all_tensors["layers_17_o"] = layers_17_o;
  void *layers_17_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_17_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_post_attention);
  #endif
  all_tensors["layers_17_post_attention"] = layers_17_post_attention;
  void *layers_17_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_17_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_attn_residual);
  #endif
  all_tensors["layers_17_attn_residual"] = layers_17_attn_residual;
  void *layers_17_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_17_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_pre_ff);
  #endif
  all_tensors["layers_17_pre_ff"] = layers_17_pre_ff;
  void *layers_17_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_17_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_gate_up);
  #endif
  all_tensors["layers_17_gate_up"] = layers_17_gate_up;
  void *layers_17_activation;
  CUDA_CHECK(cudaMalloc(&layers_17_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_activation);
  #endif
  all_tensors["layers_17_activation"] = layers_17_activation;
  void *layers_17_down;
  CUDA_CHECK(cudaMalloc(&layers_17_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_down);
  #endif
  all_tensors["layers_17_down"] = layers_17_down;
  void *layers_17_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_17_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_post_ff);
  #endif
  all_tensors["layers_17_post_ff"] = layers_17_post_ff;
  void *layers_17_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_17_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_ff_residual);
  #endif
  all_tensors["layers_17_ff_residual"] = layers_17_ff_residual;
  void *layers_17_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_17_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_ple_gate);
  #endif
  all_tensors["layers_17_ple_gate"] = layers_17_ple_gate;
  void *layers_17_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_17_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_ple_gelu);
  #endif
  all_tensors["layers_17_ple_gelu"] = layers_17_ple_gelu;
  void *layers_17_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_17_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_ple_input);
  #endif
  all_tensors["layers_17_ple_input"] = layers_17_ple_input;
  void *layers_17_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_17_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_ple_gated);
  #endif
  all_tensors["layers_17_ple_gated"] = layers_17_ple_gated;
  void *layers_17_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_17_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_ple_project);
  #endif
  all_tensors["layers_17_ple_project"] = layers_17_ple_project;
  void *layers_17_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_17_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_ple_post);
  #endif
  all_tensors["layers_17_ple_post"] = layers_17_ple_post;
  void *layers_17_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_17_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_ple_residual);
  #endif
  all_tensors["layers_17_ple_residual"] = layers_17_ple_residual;
  void *layers_17_scaled;
  CUDA_CHECK(cudaMalloc(&layers_17_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_17_scaled);
  #endif
  all_tensors["layers_17_scaled"] = layers_17_scaled;
  void *layers_18_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_18_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_input_norm);
  #endif
  all_tensors["layers_18_input_norm"] = layers_18_input_norm;
  void *layers_18_qkv;
  CUDA_CHECK(cudaMalloc(&layers_18_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_qkv);
  #endif
  all_tensors["layers_18_qkv"] = layers_18_qkv;
  void *layers_18_q;
  CUDA_CHECK(cudaMalloc(&layers_18_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_q);
  #endif
  all_tensors["layers_18_q"] = layers_18_q;
  void *layers_18_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_18_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_q_norm);
  #endif
  all_tensors["layers_18_q_norm"] = layers_18_q_norm;
  void *layers_18_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_18_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_q_rope);
  #endif
  all_tensors["layers_18_q_rope"] = layers_18_q_rope;
  void *layers_18_attention;
  CUDA_CHECK(cudaMalloc(&layers_18_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_attention);
  #endif
  all_tensors["layers_18_attention"] = layers_18_attention;
  void *layers_18_o;
  CUDA_CHECK(cudaMalloc(&layers_18_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_o);
  #endif
  all_tensors["layers_18_o"] = layers_18_o;
  void *layers_18_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_18_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_post_attention);
  #endif
  all_tensors["layers_18_post_attention"] = layers_18_post_attention;
  void *layers_18_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_18_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_attn_residual);
  #endif
  all_tensors["layers_18_attn_residual"] = layers_18_attn_residual;
  void *layers_18_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_18_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_pre_ff);
  #endif
  all_tensors["layers_18_pre_ff"] = layers_18_pre_ff;
  void *layers_18_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_18_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_gate_up);
  #endif
  all_tensors["layers_18_gate_up"] = layers_18_gate_up;
  void *layers_18_activation;
  CUDA_CHECK(cudaMalloc(&layers_18_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_activation);
  #endif
  all_tensors["layers_18_activation"] = layers_18_activation;
  void *layers_18_down;
  CUDA_CHECK(cudaMalloc(&layers_18_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_down);
  #endif
  all_tensors["layers_18_down"] = layers_18_down;
  void *layers_18_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_18_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_post_ff);
  #endif
  all_tensors["layers_18_post_ff"] = layers_18_post_ff;
  void *layers_18_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_18_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_ff_residual);
  #endif
  all_tensors["layers_18_ff_residual"] = layers_18_ff_residual;
  void *layers_18_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_18_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_ple_gate);
  #endif
  all_tensors["layers_18_ple_gate"] = layers_18_ple_gate;
  void *layers_18_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_18_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_ple_gelu);
  #endif
  all_tensors["layers_18_ple_gelu"] = layers_18_ple_gelu;
  void *layers_18_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_18_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_ple_input);
  #endif
  all_tensors["layers_18_ple_input"] = layers_18_ple_input;
  void *layers_18_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_18_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_ple_gated);
  #endif
  all_tensors["layers_18_ple_gated"] = layers_18_ple_gated;
  void *layers_18_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_18_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_ple_project);
  #endif
  all_tensors["layers_18_ple_project"] = layers_18_ple_project;
  void *layers_18_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_18_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_ple_post);
  #endif
  all_tensors["layers_18_ple_post"] = layers_18_ple_post;
  void *layers_18_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_18_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_ple_residual);
  #endif
  all_tensors["layers_18_ple_residual"] = layers_18_ple_residual;
  void *layers_18_scaled;
  CUDA_CHECK(cudaMalloc(&layers_18_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_18_scaled);
  #endif
  all_tensors["layers_18_scaled"] = layers_18_scaled;
  void *layers_19_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_19_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_input_norm);
  #endif
  all_tensors["layers_19_input_norm"] = layers_19_input_norm;
  void *layers_19_qkv;
  CUDA_CHECK(cudaMalloc(&layers_19_qkv, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_qkv);
  #endif
  all_tensors["layers_19_qkv"] = layers_19_qkv;
  void *layers_19_q;
  CUDA_CHECK(cudaMalloc(&layers_19_q, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_q);
  #endif
  all_tensors["layers_19_q"] = layers_19_q;
  void *layers_19_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_19_q_norm, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_q_norm);
  #endif
  all_tensors["layers_19_q_norm"] = layers_19_q_norm;
  void *layers_19_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_19_q_rope, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_q_rope);
  #endif
  all_tensors["layers_19_q_rope"] = layers_19_q_rope;
  void *layers_19_attention;
  CUDA_CHECK(cudaMalloc(&layers_19_attention, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_attention);
  #endif
  all_tensors["layers_19_attention"] = layers_19_attention;
  void *layers_19_o;
  CUDA_CHECK(cudaMalloc(&layers_19_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_o);
  #endif
  all_tensors["layers_19_o"] = layers_19_o;
  void *layers_19_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_19_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_post_attention);
  #endif
  all_tensors["layers_19_post_attention"] = layers_19_post_attention;
  void *layers_19_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_19_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_attn_residual);
  #endif
  all_tensors["layers_19_attn_residual"] = layers_19_attn_residual;
  void *layers_19_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_19_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_pre_ff);
  #endif
  all_tensors["layers_19_pre_ff"] = layers_19_pre_ff;
  void *layers_19_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_19_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_gate_up);
  #endif
  all_tensors["layers_19_gate_up"] = layers_19_gate_up;
  void *layers_19_activation;
  CUDA_CHECK(cudaMalloc(&layers_19_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_activation);
  #endif
  all_tensors["layers_19_activation"] = layers_19_activation;
  void *layers_19_down;
  CUDA_CHECK(cudaMalloc(&layers_19_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_down);
  #endif
  all_tensors["layers_19_down"] = layers_19_down;
  void *layers_19_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_19_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_post_ff);
  #endif
  all_tensors["layers_19_post_ff"] = layers_19_post_ff;
  void *layers_19_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_19_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_ff_residual);
  #endif
  all_tensors["layers_19_ff_residual"] = layers_19_ff_residual;
  void *layers_19_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_19_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_ple_gate);
  #endif
  all_tensors["layers_19_ple_gate"] = layers_19_ple_gate;
  void *layers_19_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_19_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_ple_gelu);
  #endif
  all_tensors["layers_19_ple_gelu"] = layers_19_ple_gelu;
  void *layers_19_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_19_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_ple_input);
  #endif
  all_tensors["layers_19_ple_input"] = layers_19_ple_input;
  void *layers_19_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_19_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_ple_gated);
  #endif
  all_tensors["layers_19_ple_gated"] = layers_19_ple_gated;
  void *layers_19_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_19_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_ple_project);
  #endif
  all_tensors["layers_19_ple_project"] = layers_19_ple_project;
  void *layers_19_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_19_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_ple_post);
  #endif
  all_tensors["layers_19_ple_post"] = layers_19_ple_post;
  void *layers_19_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_19_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_ple_residual);
  #endif
  all_tensors["layers_19_ple_residual"] = layers_19_ple_residual;
  void *layers_19_scaled;
  CUDA_CHECK(cudaMalloc(&layers_19_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_19_scaled);
  #endif
  all_tensors["layers_19_scaled"] = layers_19_scaled;
  void *layers_20_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_20_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_input_norm);
  #endif
  all_tensors["layers_20_input_norm"] = layers_20_input_norm;
  void *layers_20_qkv;
  CUDA_CHECK(cudaMalloc(&layers_20_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_qkv);
  #endif
  all_tensors["layers_20_qkv"] = layers_20_qkv;
  void *layers_20_q;
  CUDA_CHECK(cudaMalloc(&layers_20_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_q);
  #endif
  all_tensors["layers_20_q"] = layers_20_q;
  void *layers_20_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_20_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_q_norm);
  #endif
  all_tensors["layers_20_q_norm"] = layers_20_q_norm;
  void *layers_20_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_20_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_q_rope);
  #endif
  all_tensors["layers_20_q_rope"] = layers_20_q_rope;
  void *layers_20_attention;
  CUDA_CHECK(cudaMalloc(&layers_20_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_attention);
  #endif
  all_tensors["layers_20_attention"] = layers_20_attention;
  void *layers_20_o;
  CUDA_CHECK(cudaMalloc(&layers_20_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_o);
  #endif
  all_tensors["layers_20_o"] = layers_20_o;
  void *layers_20_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_20_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_post_attention);
  #endif
  all_tensors["layers_20_post_attention"] = layers_20_post_attention;
  void *layers_20_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_20_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_attn_residual);
  #endif
  all_tensors["layers_20_attn_residual"] = layers_20_attn_residual;
  void *layers_20_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_20_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_pre_ff);
  #endif
  all_tensors["layers_20_pre_ff"] = layers_20_pre_ff;
  void *layers_20_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_20_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_gate_up);
  #endif
  all_tensors["layers_20_gate_up"] = layers_20_gate_up;
  void *layers_20_activation;
  CUDA_CHECK(cudaMalloc(&layers_20_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_activation);
  #endif
  all_tensors["layers_20_activation"] = layers_20_activation;
  void *layers_20_down;
  CUDA_CHECK(cudaMalloc(&layers_20_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_down);
  #endif
  all_tensors["layers_20_down"] = layers_20_down;
  void *layers_20_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_20_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_post_ff);
  #endif
  all_tensors["layers_20_post_ff"] = layers_20_post_ff;
  void *layers_20_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_20_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_ff_residual);
  #endif
  all_tensors["layers_20_ff_residual"] = layers_20_ff_residual;
  void *layers_20_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_20_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_ple_gate);
  #endif
  all_tensors["layers_20_ple_gate"] = layers_20_ple_gate;
  void *layers_20_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_20_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_ple_gelu);
  #endif
  all_tensors["layers_20_ple_gelu"] = layers_20_ple_gelu;
  void *layers_20_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_20_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_ple_input);
  #endif
  all_tensors["layers_20_ple_input"] = layers_20_ple_input;
  void *layers_20_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_20_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_ple_gated);
  #endif
  all_tensors["layers_20_ple_gated"] = layers_20_ple_gated;
  void *layers_20_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_20_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_ple_project);
  #endif
  all_tensors["layers_20_ple_project"] = layers_20_ple_project;
  void *layers_20_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_20_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_ple_post);
  #endif
  all_tensors["layers_20_ple_post"] = layers_20_ple_post;
  void *layers_20_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_20_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_ple_residual);
  #endif
  all_tensors["layers_20_ple_residual"] = layers_20_ple_residual;
  void *layers_20_scaled;
  CUDA_CHECK(cudaMalloc(&layers_20_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_20_scaled);
  #endif
  all_tensors["layers_20_scaled"] = layers_20_scaled;
  void *layers_21_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_21_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_input_norm);
  #endif
  all_tensors["layers_21_input_norm"] = layers_21_input_norm;
  void *layers_21_qkv;
  CUDA_CHECK(cudaMalloc(&layers_21_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_qkv);
  #endif
  all_tensors["layers_21_qkv"] = layers_21_qkv;
  void *layers_21_q;
  CUDA_CHECK(cudaMalloc(&layers_21_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_q);
  #endif
  all_tensors["layers_21_q"] = layers_21_q;
  void *layers_21_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_21_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_q_norm);
  #endif
  all_tensors["layers_21_q_norm"] = layers_21_q_norm;
  void *layers_21_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_21_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_q_rope);
  #endif
  all_tensors["layers_21_q_rope"] = layers_21_q_rope;
  void *layers_21_attention;
  CUDA_CHECK(cudaMalloc(&layers_21_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_attention);
  #endif
  all_tensors["layers_21_attention"] = layers_21_attention;
  void *layers_21_o;
  CUDA_CHECK(cudaMalloc(&layers_21_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_o);
  #endif
  all_tensors["layers_21_o"] = layers_21_o;
  void *layers_21_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_21_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_post_attention);
  #endif
  all_tensors["layers_21_post_attention"] = layers_21_post_attention;
  void *layers_21_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_21_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_attn_residual);
  #endif
  all_tensors["layers_21_attn_residual"] = layers_21_attn_residual;
  void *layers_21_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_21_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_pre_ff);
  #endif
  all_tensors["layers_21_pre_ff"] = layers_21_pre_ff;
  void *layers_21_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_21_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_gate_up);
  #endif
  all_tensors["layers_21_gate_up"] = layers_21_gate_up;
  void *layers_21_activation;
  CUDA_CHECK(cudaMalloc(&layers_21_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_activation);
  #endif
  all_tensors["layers_21_activation"] = layers_21_activation;
  void *layers_21_down;
  CUDA_CHECK(cudaMalloc(&layers_21_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_down);
  #endif
  all_tensors["layers_21_down"] = layers_21_down;
  void *layers_21_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_21_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_post_ff);
  #endif
  all_tensors["layers_21_post_ff"] = layers_21_post_ff;
  void *layers_21_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_21_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_ff_residual);
  #endif
  all_tensors["layers_21_ff_residual"] = layers_21_ff_residual;
  void *layers_21_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_21_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_ple_gate);
  #endif
  all_tensors["layers_21_ple_gate"] = layers_21_ple_gate;
  void *layers_21_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_21_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_ple_gelu);
  #endif
  all_tensors["layers_21_ple_gelu"] = layers_21_ple_gelu;
  void *layers_21_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_21_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_ple_input);
  #endif
  all_tensors["layers_21_ple_input"] = layers_21_ple_input;
  void *layers_21_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_21_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_ple_gated);
  #endif
  all_tensors["layers_21_ple_gated"] = layers_21_ple_gated;
  void *layers_21_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_21_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_ple_project);
  #endif
  all_tensors["layers_21_ple_project"] = layers_21_ple_project;
  void *layers_21_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_21_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_ple_post);
  #endif
  all_tensors["layers_21_ple_post"] = layers_21_ple_post;
  void *layers_21_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_21_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_ple_residual);
  #endif
  all_tensors["layers_21_ple_residual"] = layers_21_ple_residual;
  void *layers_21_scaled;
  CUDA_CHECK(cudaMalloc(&layers_21_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_21_scaled);
  #endif
  all_tensors["layers_21_scaled"] = layers_21_scaled;
  void *layers_22_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_22_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_input_norm);
  #endif
  all_tensors["layers_22_input_norm"] = layers_22_input_norm;
  void *layers_22_qkv;
  CUDA_CHECK(cudaMalloc(&layers_22_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_qkv);
  #endif
  all_tensors["layers_22_qkv"] = layers_22_qkv;
  void *layers_22_q;
  CUDA_CHECK(cudaMalloc(&layers_22_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_q);
  #endif
  all_tensors["layers_22_q"] = layers_22_q;
  void *layers_22_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_22_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_q_norm);
  #endif
  all_tensors["layers_22_q_norm"] = layers_22_q_norm;
  void *layers_22_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_22_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_q_rope);
  #endif
  all_tensors["layers_22_q_rope"] = layers_22_q_rope;
  void *layers_22_attention;
  CUDA_CHECK(cudaMalloc(&layers_22_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_attention);
  #endif
  all_tensors["layers_22_attention"] = layers_22_attention;
  void *layers_22_o;
  CUDA_CHECK(cudaMalloc(&layers_22_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_o);
  #endif
  all_tensors["layers_22_o"] = layers_22_o;
  void *layers_22_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_22_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_post_attention);
  #endif
  all_tensors["layers_22_post_attention"] = layers_22_post_attention;
  void *layers_22_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_22_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_attn_residual);
  #endif
  all_tensors["layers_22_attn_residual"] = layers_22_attn_residual;
  void *layers_22_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_22_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_pre_ff);
  #endif
  all_tensors["layers_22_pre_ff"] = layers_22_pre_ff;
  void *layers_22_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_22_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_gate_up);
  #endif
  all_tensors["layers_22_gate_up"] = layers_22_gate_up;
  void *layers_22_activation;
  CUDA_CHECK(cudaMalloc(&layers_22_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_activation);
  #endif
  all_tensors["layers_22_activation"] = layers_22_activation;
  void *layers_22_down;
  CUDA_CHECK(cudaMalloc(&layers_22_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_down);
  #endif
  all_tensors["layers_22_down"] = layers_22_down;
  void *layers_22_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_22_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_post_ff);
  #endif
  all_tensors["layers_22_post_ff"] = layers_22_post_ff;
  void *layers_22_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_22_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_ff_residual);
  #endif
  all_tensors["layers_22_ff_residual"] = layers_22_ff_residual;
  void *layers_22_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_22_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_ple_gate);
  #endif
  all_tensors["layers_22_ple_gate"] = layers_22_ple_gate;
  void *layers_22_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_22_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_ple_gelu);
  #endif
  all_tensors["layers_22_ple_gelu"] = layers_22_ple_gelu;
  void *layers_22_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_22_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_ple_input);
  #endif
  all_tensors["layers_22_ple_input"] = layers_22_ple_input;
  void *layers_22_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_22_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_ple_gated);
  #endif
  all_tensors["layers_22_ple_gated"] = layers_22_ple_gated;
  void *layers_22_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_22_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_ple_project);
  #endif
  all_tensors["layers_22_ple_project"] = layers_22_ple_project;
  void *layers_22_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_22_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_ple_post);
  #endif
  all_tensors["layers_22_ple_post"] = layers_22_ple_post;
  void *layers_22_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_22_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_ple_residual);
  #endif
  all_tensors["layers_22_ple_residual"] = layers_22_ple_residual;
  void *layers_22_scaled;
  CUDA_CHECK(cudaMalloc(&layers_22_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_22_scaled);
  #endif
  all_tensors["layers_22_scaled"] = layers_22_scaled;
  void *layers_23_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_23_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_input_norm);
  #endif
  all_tensors["layers_23_input_norm"] = layers_23_input_norm;
  void *layers_23_qkv;
  CUDA_CHECK(cudaMalloc(&layers_23_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_qkv);
  #endif
  all_tensors["layers_23_qkv"] = layers_23_qkv;
  void *layers_23_q;
  CUDA_CHECK(cudaMalloc(&layers_23_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_q);
  #endif
  all_tensors["layers_23_q"] = layers_23_q;
  void *layers_23_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_23_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_q_norm);
  #endif
  all_tensors["layers_23_q_norm"] = layers_23_q_norm;
  void *layers_23_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_23_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_q_rope);
  #endif
  all_tensors["layers_23_q_rope"] = layers_23_q_rope;
  void *layers_23_attention;
  CUDA_CHECK(cudaMalloc(&layers_23_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_attention);
  #endif
  all_tensors["layers_23_attention"] = layers_23_attention;
  void *layers_23_o;
  CUDA_CHECK(cudaMalloc(&layers_23_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_o);
  #endif
  all_tensors["layers_23_o"] = layers_23_o;
  void *layers_23_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_23_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_post_attention);
  #endif
  all_tensors["layers_23_post_attention"] = layers_23_post_attention;
  void *layers_23_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_23_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_attn_residual);
  #endif
  all_tensors["layers_23_attn_residual"] = layers_23_attn_residual;
  void *layers_23_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_23_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_pre_ff);
  #endif
  all_tensors["layers_23_pre_ff"] = layers_23_pre_ff;
  void *layers_23_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_23_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_gate_up);
  #endif
  all_tensors["layers_23_gate_up"] = layers_23_gate_up;
  void *layers_23_activation;
  CUDA_CHECK(cudaMalloc(&layers_23_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_activation);
  #endif
  all_tensors["layers_23_activation"] = layers_23_activation;
  void *layers_23_down;
  CUDA_CHECK(cudaMalloc(&layers_23_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_down);
  #endif
  all_tensors["layers_23_down"] = layers_23_down;
  void *layers_23_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_23_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_post_ff);
  #endif
  all_tensors["layers_23_post_ff"] = layers_23_post_ff;
  void *layers_23_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_23_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_ff_residual);
  #endif
  all_tensors["layers_23_ff_residual"] = layers_23_ff_residual;
  void *layers_23_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_23_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_ple_gate);
  #endif
  all_tensors["layers_23_ple_gate"] = layers_23_ple_gate;
  void *layers_23_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_23_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_ple_gelu);
  #endif
  all_tensors["layers_23_ple_gelu"] = layers_23_ple_gelu;
  void *layers_23_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_23_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_ple_input);
  #endif
  all_tensors["layers_23_ple_input"] = layers_23_ple_input;
  void *layers_23_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_23_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_ple_gated);
  #endif
  all_tensors["layers_23_ple_gated"] = layers_23_ple_gated;
  void *layers_23_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_23_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_ple_project);
  #endif
  all_tensors["layers_23_ple_project"] = layers_23_ple_project;
  void *layers_23_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_23_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_ple_post);
  #endif
  all_tensors["layers_23_ple_post"] = layers_23_ple_post;
  void *layers_23_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_23_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_ple_residual);
  #endif
  all_tensors["layers_23_ple_residual"] = layers_23_ple_residual;
  void *layers_23_scaled;
  CUDA_CHECK(cudaMalloc(&layers_23_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_23_scaled);
  #endif
  all_tensors["layers_23_scaled"] = layers_23_scaled;
  void *layers_24_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_24_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_input_norm);
  #endif
  all_tensors["layers_24_input_norm"] = layers_24_input_norm;
  void *layers_24_qkv;
  CUDA_CHECK(cudaMalloc(&layers_24_qkv, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_qkv);
  #endif
  all_tensors["layers_24_qkv"] = layers_24_qkv;
  void *layers_24_q;
  CUDA_CHECK(cudaMalloc(&layers_24_q, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_q);
  #endif
  all_tensors["layers_24_q"] = layers_24_q;
  void *layers_24_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_24_q_norm, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_q_norm);
  #endif
  all_tensors["layers_24_q_norm"] = layers_24_q_norm;
  void *layers_24_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_24_q_rope, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_q_rope);
  #endif
  all_tensors["layers_24_q_rope"] = layers_24_q_rope;
  void *layers_24_attention;
  CUDA_CHECK(cudaMalloc(&layers_24_attention, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_attention);
  #endif
  all_tensors["layers_24_attention"] = layers_24_attention;
  void *layers_24_o;
  CUDA_CHECK(cudaMalloc(&layers_24_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_o);
  #endif
  all_tensors["layers_24_o"] = layers_24_o;
  void *layers_24_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_24_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_post_attention);
  #endif
  all_tensors["layers_24_post_attention"] = layers_24_post_attention;
  void *layers_24_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_24_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_attn_residual);
  #endif
  all_tensors["layers_24_attn_residual"] = layers_24_attn_residual;
  void *layers_24_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_24_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_pre_ff);
  #endif
  all_tensors["layers_24_pre_ff"] = layers_24_pre_ff;
  void *layers_24_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_24_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_gate_up);
  #endif
  all_tensors["layers_24_gate_up"] = layers_24_gate_up;
  void *layers_24_activation;
  CUDA_CHECK(cudaMalloc(&layers_24_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_activation);
  #endif
  all_tensors["layers_24_activation"] = layers_24_activation;
  void *layers_24_down;
  CUDA_CHECK(cudaMalloc(&layers_24_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_down);
  #endif
  all_tensors["layers_24_down"] = layers_24_down;
  void *layers_24_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_24_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_post_ff);
  #endif
  all_tensors["layers_24_post_ff"] = layers_24_post_ff;
  void *layers_24_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_24_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_ff_residual);
  #endif
  all_tensors["layers_24_ff_residual"] = layers_24_ff_residual;
  void *layers_24_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_24_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_ple_gate);
  #endif
  all_tensors["layers_24_ple_gate"] = layers_24_ple_gate;
  void *layers_24_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_24_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_ple_gelu);
  #endif
  all_tensors["layers_24_ple_gelu"] = layers_24_ple_gelu;
  void *layers_24_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_24_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_ple_input);
  #endif
  all_tensors["layers_24_ple_input"] = layers_24_ple_input;
  void *layers_24_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_24_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_ple_gated);
  #endif
  all_tensors["layers_24_ple_gated"] = layers_24_ple_gated;
  void *layers_24_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_24_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_ple_project);
  #endif
  all_tensors["layers_24_ple_project"] = layers_24_ple_project;
  void *layers_24_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_24_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_ple_post);
  #endif
  all_tensors["layers_24_ple_post"] = layers_24_ple_post;
  void *layers_24_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_24_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_ple_residual);
  #endif
  all_tensors["layers_24_ple_residual"] = layers_24_ple_residual;
  void *layers_24_scaled;
  CUDA_CHECK(cudaMalloc(&layers_24_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_24_scaled);
  #endif
  all_tensors["layers_24_scaled"] = layers_24_scaled;
  void *layers_25_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_25_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_input_norm);
  #endif
  all_tensors["layers_25_input_norm"] = layers_25_input_norm;
  void *layers_25_qkv;
  CUDA_CHECK(cudaMalloc(&layers_25_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_qkv);
  #endif
  all_tensors["layers_25_qkv"] = layers_25_qkv;
  void *layers_25_q;
  CUDA_CHECK(cudaMalloc(&layers_25_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_q);
  #endif
  all_tensors["layers_25_q"] = layers_25_q;
  void *layers_25_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_25_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_q_norm);
  #endif
  all_tensors["layers_25_q_norm"] = layers_25_q_norm;
  void *layers_25_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_25_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_q_rope);
  #endif
  all_tensors["layers_25_q_rope"] = layers_25_q_rope;
  void *layers_25_attention;
  CUDA_CHECK(cudaMalloc(&layers_25_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_attention);
  #endif
  all_tensors["layers_25_attention"] = layers_25_attention;
  void *layers_25_o;
  CUDA_CHECK(cudaMalloc(&layers_25_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_o);
  #endif
  all_tensors["layers_25_o"] = layers_25_o;
  void *layers_25_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_25_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_post_attention);
  #endif
  all_tensors["layers_25_post_attention"] = layers_25_post_attention;
  void *layers_25_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_25_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_attn_residual);
  #endif
  all_tensors["layers_25_attn_residual"] = layers_25_attn_residual;
  void *layers_25_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_25_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_pre_ff);
  #endif
  all_tensors["layers_25_pre_ff"] = layers_25_pre_ff;
  void *layers_25_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_25_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_gate_up);
  #endif
  all_tensors["layers_25_gate_up"] = layers_25_gate_up;
  void *layers_25_activation;
  CUDA_CHECK(cudaMalloc(&layers_25_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_activation);
  #endif
  all_tensors["layers_25_activation"] = layers_25_activation;
  void *layers_25_down;
  CUDA_CHECK(cudaMalloc(&layers_25_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_down);
  #endif
  all_tensors["layers_25_down"] = layers_25_down;
  void *layers_25_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_25_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_post_ff);
  #endif
  all_tensors["layers_25_post_ff"] = layers_25_post_ff;
  void *layers_25_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_25_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_ff_residual);
  #endif
  all_tensors["layers_25_ff_residual"] = layers_25_ff_residual;
  void *layers_25_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_25_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_ple_gate);
  #endif
  all_tensors["layers_25_ple_gate"] = layers_25_ple_gate;
  void *layers_25_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_25_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_ple_gelu);
  #endif
  all_tensors["layers_25_ple_gelu"] = layers_25_ple_gelu;
  void *layers_25_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_25_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_ple_input);
  #endif
  all_tensors["layers_25_ple_input"] = layers_25_ple_input;
  void *layers_25_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_25_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_ple_gated);
  #endif
  all_tensors["layers_25_ple_gated"] = layers_25_ple_gated;
  void *layers_25_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_25_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_ple_project);
  #endif
  all_tensors["layers_25_ple_project"] = layers_25_ple_project;
  void *layers_25_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_25_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_ple_post);
  #endif
  all_tensors["layers_25_ple_post"] = layers_25_ple_post;
  void *layers_25_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_25_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_ple_residual);
  #endif
  all_tensors["layers_25_ple_residual"] = layers_25_ple_residual;
  void *layers_25_scaled;
  CUDA_CHECK(cudaMalloc(&layers_25_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_25_scaled);
  #endif
  all_tensors["layers_25_scaled"] = layers_25_scaled;
  void *layers_26_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_26_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_input_norm);
  #endif
  all_tensors["layers_26_input_norm"] = layers_26_input_norm;
  void *layers_26_qkv;
  CUDA_CHECK(cudaMalloc(&layers_26_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_qkv);
  #endif
  all_tensors["layers_26_qkv"] = layers_26_qkv;
  void *layers_26_q;
  CUDA_CHECK(cudaMalloc(&layers_26_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_q);
  #endif
  all_tensors["layers_26_q"] = layers_26_q;
  void *layers_26_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_26_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_q_norm);
  #endif
  all_tensors["layers_26_q_norm"] = layers_26_q_norm;
  void *layers_26_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_26_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_q_rope);
  #endif
  all_tensors["layers_26_q_rope"] = layers_26_q_rope;
  void *layers_26_attention;
  CUDA_CHECK(cudaMalloc(&layers_26_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_attention);
  #endif
  all_tensors["layers_26_attention"] = layers_26_attention;
  void *layers_26_o;
  CUDA_CHECK(cudaMalloc(&layers_26_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_o);
  #endif
  all_tensors["layers_26_o"] = layers_26_o;
  void *layers_26_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_26_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_post_attention);
  #endif
  all_tensors["layers_26_post_attention"] = layers_26_post_attention;
  void *layers_26_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_26_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_attn_residual);
  #endif
  all_tensors["layers_26_attn_residual"] = layers_26_attn_residual;
  void *layers_26_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_26_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_pre_ff);
  #endif
  all_tensors["layers_26_pre_ff"] = layers_26_pre_ff;
  void *layers_26_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_26_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_gate_up);
  #endif
  all_tensors["layers_26_gate_up"] = layers_26_gate_up;
  void *layers_26_activation;
  CUDA_CHECK(cudaMalloc(&layers_26_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_activation);
  #endif
  all_tensors["layers_26_activation"] = layers_26_activation;
  void *layers_26_down;
  CUDA_CHECK(cudaMalloc(&layers_26_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_down);
  #endif
  all_tensors["layers_26_down"] = layers_26_down;
  void *layers_26_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_26_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_post_ff);
  #endif
  all_tensors["layers_26_post_ff"] = layers_26_post_ff;
  void *layers_26_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_26_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_ff_residual);
  #endif
  all_tensors["layers_26_ff_residual"] = layers_26_ff_residual;
  void *layers_26_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_26_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_ple_gate);
  #endif
  all_tensors["layers_26_ple_gate"] = layers_26_ple_gate;
  void *layers_26_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_26_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_ple_gelu);
  #endif
  all_tensors["layers_26_ple_gelu"] = layers_26_ple_gelu;
  void *layers_26_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_26_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_ple_input);
  #endif
  all_tensors["layers_26_ple_input"] = layers_26_ple_input;
  void *layers_26_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_26_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_ple_gated);
  #endif
  all_tensors["layers_26_ple_gated"] = layers_26_ple_gated;
  void *layers_26_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_26_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_ple_project);
  #endif
  all_tensors["layers_26_ple_project"] = layers_26_ple_project;
  void *layers_26_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_26_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_ple_post);
  #endif
  all_tensors["layers_26_ple_post"] = layers_26_ple_post;
  void *layers_26_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_26_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_ple_residual);
  #endif
  all_tensors["layers_26_ple_residual"] = layers_26_ple_residual;
  void *layers_26_scaled;
  CUDA_CHECK(cudaMalloc(&layers_26_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_26_scaled);
  #endif
  all_tensors["layers_26_scaled"] = layers_26_scaled;
  void *layers_27_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_27_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_input_norm);
  #endif
  all_tensors["layers_27_input_norm"] = layers_27_input_norm;
  void *layers_27_qkv;
  CUDA_CHECK(cudaMalloc(&layers_27_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_qkv);
  #endif
  all_tensors["layers_27_qkv"] = layers_27_qkv;
  void *layers_27_q;
  CUDA_CHECK(cudaMalloc(&layers_27_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_q);
  #endif
  all_tensors["layers_27_q"] = layers_27_q;
  void *layers_27_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_27_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_q_norm);
  #endif
  all_tensors["layers_27_q_norm"] = layers_27_q_norm;
  void *layers_27_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_27_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_q_rope);
  #endif
  all_tensors["layers_27_q_rope"] = layers_27_q_rope;
  void *layers_27_attention;
  CUDA_CHECK(cudaMalloc(&layers_27_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_attention);
  #endif
  all_tensors["layers_27_attention"] = layers_27_attention;
  void *layers_27_o;
  CUDA_CHECK(cudaMalloc(&layers_27_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_o);
  #endif
  all_tensors["layers_27_o"] = layers_27_o;
  void *layers_27_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_27_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_post_attention);
  #endif
  all_tensors["layers_27_post_attention"] = layers_27_post_attention;
  void *layers_27_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_27_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_attn_residual);
  #endif
  all_tensors["layers_27_attn_residual"] = layers_27_attn_residual;
  void *layers_27_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_27_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_pre_ff);
  #endif
  all_tensors["layers_27_pre_ff"] = layers_27_pre_ff;
  void *layers_27_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_27_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_gate_up);
  #endif
  all_tensors["layers_27_gate_up"] = layers_27_gate_up;
  void *layers_27_activation;
  CUDA_CHECK(cudaMalloc(&layers_27_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_activation);
  #endif
  all_tensors["layers_27_activation"] = layers_27_activation;
  void *layers_27_down;
  CUDA_CHECK(cudaMalloc(&layers_27_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_down);
  #endif
  all_tensors["layers_27_down"] = layers_27_down;
  void *layers_27_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_27_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_post_ff);
  #endif
  all_tensors["layers_27_post_ff"] = layers_27_post_ff;
  void *layers_27_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_27_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_ff_residual);
  #endif
  all_tensors["layers_27_ff_residual"] = layers_27_ff_residual;
  void *layers_27_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_27_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_ple_gate);
  #endif
  all_tensors["layers_27_ple_gate"] = layers_27_ple_gate;
  void *layers_27_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_27_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_ple_gelu);
  #endif
  all_tensors["layers_27_ple_gelu"] = layers_27_ple_gelu;
  void *layers_27_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_27_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_ple_input);
  #endif
  all_tensors["layers_27_ple_input"] = layers_27_ple_input;
  void *layers_27_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_27_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_ple_gated);
  #endif
  all_tensors["layers_27_ple_gated"] = layers_27_ple_gated;
  void *layers_27_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_27_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_ple_project);
  #endif
  all_tensors["layers_27_ple_project"] = layers_27_ple_project;
  void *layers_27_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_27_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_ple_post);
  #endif
  all_tensors["layers_27_ple_post"] = layers_27_ple_post;
  void *layers_27_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_27_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_ple_residual);
  #endif
  all_tensors["layers_27_ple_residual"] = layers_27_ple_residual;
  void *layers_27_scaled;
  CUDA_CHECK(cudaMalloc(&layers_27_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_27_scaled);
  #endif
  all_tensors["layers_27_scaled"] = layers_27_scaled;
  void *layers_28_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_28_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_input_norm);
  #endif
  all_tensors["layers_28_input_norm"] = layers_28_input_norm;
  void *layers_28_qkv;
  CUDA_CHECK(cudaMalloc(&layers_28_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_qkv);
  #endif
  all_tensors["layers_28_qkv"] = layers_28_qkv;
  void *layers_28_q;
  CUDA_CHECK(cudaMalloc(&layers_28_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_q);
  #endif
  all_tensors["layers_28_q"] = layers_28_q;
  void *layers_28_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_28_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_q_norm);
  #endif
  all_tensors["layers_28_q_norm"] = layers_28_q_norm;
  void *layers_28_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_28_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_q_rope);
  #endif
  all_tensors["layers_28_q_rope"] = layers_28_q_rope;
  void *layers_28_attention;
  CUDA_CHECK(cudaMalloc(&layers_28_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_attention);
  #endif
  all_tensors["layers_28_attention"] = layers_28_attention;
  void *layers_28_o;
  CUDA_CHECK(cudaMalloc(&layers_28_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_o);
  #endif
  all_tensors["layers_28_o"] = layers_28_o;
  void *layers_28_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_28_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_post_attention);
  #endif
  all_tensors["layers_28_post_attention"] = layers_28_post_attention;
  void *layers_28_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_28_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_attn_residual);
  #endif
  all_tensors["layers_28_attn_residual"] = layers_28_attn_residual;
  void *layers_28_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_28_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_pre_ff);
  #endif
  all_tensors["layers_28_pre_ff"] = layers_28_pre_ff;
  void *layers_28_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_28_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_gate_up);
  #endif
  all_tensors["layers_28_gate_up"] = layers_28_gate_up;
  void *layers_28_activation;
  CUDA_CHECK(cudaMalloc(&layers_28_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_activation);
  #endif
  all_tensors["layers_28_activation"] = layers_28_activation;
  void *layers_28_down;
  CUDA_CHECK(cudaMalloc(&layers_28_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_down);
  #endif
  all_tensors["layers_28_down"] = layers_28_down;
  void *layers_28_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_28_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_post_ff);
  #endif
  all_tensors["layers_28_post_ff"] = layers_28_post_ff;
  void *layers_28_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_28_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_ff_residual);
  #endif
  all_tensors["layers_28_ff_residual"] = layers_28_ff_residual;
  void *layers_28_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_28_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_ple_gate);
  #endif
  all_tensors["layers_28_ple_gate"] = layers_28_ple_gate;
  void *layers_28_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_28_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_ple_gelu);
  #endif
  all_tensors["layers_28_ple_gelu"] = layers_28_ple_gelu;
  void *layers_28_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_28_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_ple_input);
  #endif
  all_tensors["layers_28_ple_input"] = layers_28_ple_input;
  void *layers_28_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_28_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_ple_gated);
  #endif
  all_tensors["layers_28_ple_gated"] = layers_28_ple_gated;
  void *layers_28_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_28_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_ple_project);
  #endif
  all_tensors["layers_28_ple_project"] = layers_28_ple_project;
  void *layers_28_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_28_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_ple_post);
  #endif
  all_tensors["layers_28_ple_post"] = layers_28_ple_post;
  void *layers_28_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_28_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_ple_residual);
  #endif
  all_tensors["layers_28_ple_residual"] = layers_28_ple_residual;
  void *layers_28_scaled;
  CUDA_CHECK(cudaMalloc(&layers_28_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_28_scaled);
  #endif
  all_tensors["layers_28_scaled"] = layers_28_scaled;
  void *layers_29_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_29_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_input_norm);
  #endif
  all_tensors["layers_29_input_norm"] = layers_29_input_norm;
  void *layers_29_qkv;
  CUDA_CHECK(cudaMalloc(&layers_29_qkv, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_qkv);
  #endif
  all_tensors["layers_29_qkv"] = layers_29_qkv;
  void *layers_29_q;
  CUDA_CHECK(cudaMalloc(&layers_29_q, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_q);
  #endif
  all_tensors["layers_29_q"] = layers_29_q;
  void *layers_29_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_29_q_norm, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_q_norm);
  #endif
  all_tensors["layers_29_q_norm"] = layers_29_q_norm;
  void *layers_29_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_29_q_rope, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_q_rope);
  #endif
  all_tensors["layers_29_q_rope"] = layers_29_q_rope;
  void *layers_29_attention;
  CUDA_CHECK(cudaMalloc(&layers_29_attention, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_attention);
  #endif
  all_tensors["layers_29_attention"] = layers_29_attention;
  void *layers_29_o;
  CUDA_CHECK(cudaMalloc(&layers_29_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_o);
  #endif
  all_tensors["layers_29_o"] = layers_29_o;
  void *layers_29_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_29_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_post_attention);
  #endif
  all_tensors["layers_29_post_attention"] = layers_29_post_attention;
  void *layers_29_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_29_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_attn_residual);
  #endif
  all_tensors["layers_29_attn_residual"] = layers_29_attn_residual;
  void *layers_29_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_29_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_pre_ff);
  #endif
  all_tensors["layers_29_pre_ff"] = layers_29_pre_ff;
  void *layers_29_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_29_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_gate_up);
  #endif
  all_tensors["layers_29_gate_up"] = layers_29_gate_up;
  void *layers_29_activation;
  CUDA_CHECK(cudaMalloc(&layers_29_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_activation);
  #endif
  all_tensors["layers_29_activation"] = layers_29_activation;
  void *layers_29_down;
  CUDA_CHECK(cudaMalloc(&layers_29_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_down);
  #endif
  all_tensors["layers_29_down"] = layers_29_down;
  void *layers_29_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_29_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_post_ff);
  #endif
  all_tensors["layers_29_post_ff"] = layers_29_post_ff;
  void *layers_29_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_29_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_ff_residual);
  #endif
  all_tensors["layers_29_ff_residual"] = layers_29_ff_residual;
  void *layers_29_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_29_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_ple_gate);
  #endif
  all_tensors["layers_29_ple_gate"] = layers_29_ple_gate;
  void *layers_29_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_29_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_ple_gelu);
  #endif
  all_tensors["layers_29_ple_gelu"] = layers_29_ple_gelu;
  void *layers_29_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_29_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_ple_input);
  #endif
  all_tensors["layers_29_ple_input"] = layers_29_ple_input;
  void *layers_29_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_29_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_ple_gated);
  #endif
  all_tensors["layers_29_ple_gated"] = layers_29_ple_gated;
  void *layers_29_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_29_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_ple_project);
  #endif
  all_tensors["layers_29_ple_project"] = layers_29_ple_project;
  void *layers_29_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_29_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_ple_post);
  #endif
  all_tensors["layers_29_ple_post"] = layers_29_ple_post;
  void *layers_29_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_29_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_ple_residual);
  #endif
  all_tensors["layers_29_ple_residual"] = layers_29_ple_residual;
  void *layers_29_scaled;
  CUDA_CHECK(cudaMalloc(&layers_29_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_29_scaled);
  #endif
  all_tensors["layers_29_scaled"] = layers_29_scaled;
  void *layers_30_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_30_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_input_norm);
  #endif
  all_tensors["layers_30_input_norm"] = layers_30_input_norm;
  void *layers_30_qkv;
  CUDA_CHECK(cudaMalloc(&layers_30_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_qkv);
  #endif
  all_tensors["layers_30_qkv"] = layers_30_qkv;
  void *layers_30_q;
  CUDA_CHECK(cudaMalloc(&layers_30_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_q);
  #endif
  all_tensors["layers_30_q"] = layers_30_q;
  void *layers_30_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_30_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_q_norm);
  #endif
  all_tensors["layers_30_q_norm"] = layers_30_q_norm;
  void *layers_30_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_30_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_q_rope);
  #endif
  all_tensors["layers_30_q_rope"] = layers_30_q_rope;
  void *layers_30_attention;
  CUDA_CHECK(cudaMalloc(&layers_30_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_attention);
  #endif
  all_tensors["layers_30_attention"] = layers_30_attention;
  void *layers_30_o;
  CUDA_CHECK(cudaMalloc(&layers_30_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_o);
  #endif
  all_tensors["layers_30_o"] = layers_30_o;
  void *layers_30_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_30_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_post_attention);
  #endif
  all_tensors["layers_30_post_attention"] = layers_30_post_attention;
  void *layers_30_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_30_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_attn_residual);
  #endif
  all_tensors["layers_30_attn_residual"] = layers_30_attn_residual;
  void *layers_30_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_30_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_pre_ff);
  #endif
  all_tensors["layers_30_pre_ff"] = layers_30_pre_ff;
  void *layers_30_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_30_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_gate_up);
  #endif
  all_tensors["layers_30_gate_up"] = layers_30_gate_up;
  void *layers_30_activation;
  CUDA_CHECK(cudaMalloc(&layers_30_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_activation);
  #endif
  all_tensors["layers_30_activation"] = layers_30_activation;
  void *layers_30_down;
  CUDA_CHECK(cudaMalloc(&layers_30_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_down);
  #endif
  all_tensors["layers_30_down"] = layers_30_down;
  void *layers_30_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_30_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_post_ff);
  #endif
  all_tensors["layers_30_post_ff"] = layers_30_post_ff;
  void *layers_30_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_30_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_ff_residual);
  #endif
  all_tensors["layers_30_ff_residual"] = layers_30_ff_residual;
  void *layers_30_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_30_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_ple_gate);
  #endif
  all_tensors["layers_30_ple_gate"] = layers_30_ple_gate;
  void *layers_30_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_30_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_ple_gelu);
  #endif
  all_tensors["layers_30_ple_gelu"] = layers_30_ple_gelu;
  void *layers_30_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_30_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_ple_input);
  #endif
  all_tensors["layers_30_ple_input"] = layers_30_ple_input;
  void *layers_30_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_30_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_ple_gated);
  #endif
  all_tensors["layers_30_ple_gated"] = layers_30_ple_gated;
  void *layers_30_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_30_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_ple_project);
  #endif
  all_tensors["layers_30_ple_project"] = layers_30_ple_project;
  void *layers_30_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_30_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_ple_post);
  #endif
  all_tensors["layers_30_ple_post"] = layers_30_ple_post;
  void *layers_30_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_30_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_ple_residual);
  #endif
  all_tensors["layers_30_ple_residual"] = layers_30_ple_residual;
  void *layers_30_scaled;
  CUDA_CHECK(cudaMalloc(&layers_30_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_30_scaled);
  #endif
  all_tensors["layers_30_scaled"] = layers_30_scaled;
  void *layers_31_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_31_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_input_norm);
  #endif
  all_tensors["layers_31_input_norm"] = layers_31_input_norm;
  void *layers_31_qkv;
  CUDA_CHECK(cudaMalloc(&layers_31_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_qkv);
  #endif
  all_tensors["layers_31_qkv"] = layers_31_qkv;
  void *layers_31_q;
  CUDA_CHECK(cudaMalloc(&layers_31_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_q);
  #endif
  all_tensors["layers_31_q"] = layers_31_q;
  void *layers_31_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_31_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_q_norm);
  #endif
  all_tensors["layers_31_q_norm"] = layers_31_q_norm;
  void *layers_31_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_31_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_q_rope);
  #endif
  all_tensors["layers_31_q_rope"] = layers_31_q_rope;
  void *layers_31_attention;
  CUDA_CHECK(cudaMalloc(&layers_31_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_attention);
  #endif
  all_tensors["layers_31_attention"] = layers_31_attention;
  void *layers_31_o;
  CUDA_CHECK(cudaMalloc(&layers_31_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_o);
  #endif
  all_tensors["layers_31_o"] = layers_31_o;
  void *layers_31_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_31_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_post_attention);
  #endif
  all_tensors["layers_31_post_attention"] = layers_31_post_attention;
  void *layers_31_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_31_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_attn_residual);
  #endif
  all_tensors["layers_31_attn_residual"] = layers_31_attn_residual;
  void *layers_31_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_31_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_pre_ff);
  #endif
  all_tensors["layers_31_pre_ff"] = layers_31_pre_ff;
  void *layers_31_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_31_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_gate_up);
  #endif
  all_tensors["layers_31_gate_up"] = layers_31_gate_up;
  void *layers_31_activation;
  CUDA_CHECK(cudaMalloc(&layers_31_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_activation);
  #endif
  all_tensors["layers_31_activation"] = layers_31_activation;
  void *layers_31_down;
  CUDA_CHECK(cudaMalloc(&layers_31_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_down);
  #endif
  all_tensors["layers_31_down"] = layers_31_down;
  void *layers_31_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_31_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_post_ff);
  #endif
  all_tensors["layers_31_post_ff"] = layers_31_post_ff;
  void *layers_31_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_31_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_ff_residual);
  #endif
  all_tensors["layers_31_ff_residual"] = layers_31_ff_residual;
  void *layers_31_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_31_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_ple_gate);
  #endif
  all_tensors["layers_31_ple_gate"] = layers_31_ple_gate;
  void *layers_31_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_31_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_ple_gelu);
  #endif
  all_tensors["layers_31_ple_gelu"] = layers_31_ple_gelu;
  void *layers_31_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_31_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_ple_input);
  #endif
  all_tensors["layers_31_ple_input"] = layers_31_ple_input;
  void *layers_31_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_31_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_ple_gated);
  #endif
  all_tensors["layers_31_ple_gated"] = layers_31_ple_gated;
  void *layers_31_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_31_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_ple_project);
  #endif
  all_tensors["layers_31_ple_project"] = layers_31_ple_project;
  void *layers_31_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_31_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_ple_post);
  #endif
  all_tensors["layers_31_ple_post"] = layers_31_ple_post;
  void *layers_31_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_31_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_ple_residual);
  #endif
  all_tensors["layers_31_ple_residual"] = layers_31_ple_residual;
  void *layers_31_scaled;
  CUDA_CHECK(cudaMalloc(&layers_31_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_31_scaled);
  #endif
  all_tensors["layers_31_scaled"] = layers_31_scaled;
  void *layers_32_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_32_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_input_norm);
  #endif
  all_tensors["layers_32_input_norm"] = layers_32_input_norm;
  void *layers_32_qkv;
  CUDA_CHECK(cudaMalloc(&layers_32_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_qkv);
  #endif
  all_tensors["layers_32_qkv"] = layers_32_qkv;
  void *layers_32_q;
  CUDA_CHECK(cudaMalloc(&layers_32_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_q);
  #endif
  all_tensors["layers_32_q"] = layers_32_q;
  void *layers_32_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_32_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_q_norm);
  #endif
  all_tensors["layers_32_q_norm"] = layers_32_q_norm;
  void *layers_32_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_32_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_q_rope);
  #endif
  all_tensors["layers_32_q_rope"] = layers_32_q_rope;
  void *layers_32_attention;
  CUDA_CHECK(cudaMalloc(&layers_32_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_attention);
  #endif
  all_tensors["layers_32_attention"] = layers_32_attention;
  void *layers_32_o;
  CUDA_CHECK(cudaMalloc(&layers_32_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_o);
  #endif
  all_tensors["layers_32_o"] = layers_32_o;
  void *layers_32_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_32_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_post_attention);
  #endif
  all_tensors["layers_32_post_attention"] = layers_32_post_attention;
  void *layers_32_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_32_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_attn_residual);
  #endif
  all_tensors["layers_32_attn_residual"] = layers_32_attn_residual;
  void *layers_32_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_32_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_pre_ff);
  #endif
  all_tensors["layers_32_pre_ff"] = layers_32_pre_ff;
  void *layers_32_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_32_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_gate_up);
  #endif
  all_tensors["layers_32_gate_up"] = layers_32_gate_up;
  void *layers_32_activation;
  CUDA_CHECK(cudaMalloc(&layers_32_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_activation);
  #endif
  all_tensors["layers_32_activation"] = layers_32_activation;
  void *layers_32_down;
  CUDA_CHECK(cudaMalloc(&layers_32_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_down);
  #endif
  all_tensors["layers_32_down"] = layers_32_down;
  void *layers_32_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_32_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_post_ff);
  #endif
  all_tensors["layers_32_post_ff"] = layers_32_post_ff;
  void *layers_32_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_32_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_ff_residual);
  #endif
  all_tensors["layers_32_ff_residual"] = layers_32_ff_residual;
  void *layers_32_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_32_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_ple_gate);
  #endif
  all_tensors["layers_32_ple_gate"] = layers_32_ple_gate;
  void *layers_32_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_32_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_ple_gelu);
  #endif
  all_tensors["layers_32_ple_gelu"] = layers_32_ple_gelu;
  void *layers_32_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_32_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_ple_input);
  #endif
  all_tensors["layers_32_ple_input"] = layers_32_ple_input;
  void *layers_32_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_32_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_ple_gated);
  #endif
  all_tensors["layers_32_ple_gated"] = layers_32_ple_gated;
  void *layers_32_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_32_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_ple_project);
  #endif
  all_tensors["layers_32_ple_project"] = layers_32_ple_project;
  void *layers_32_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_32_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_ple_post);
  #endif
  all_tensors["layers_32_ple_post"] = layers_32_ple_post;
  void *layers_32_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_32_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_ple_residual);
  #endif
  all_tensors["layers_32_ple_residual"] = layers_32_ple_residual;
  void *layers_32_scaled;
  CUDA_CHECK(cudaMalloc(&layers_32_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_32_scaled);
  #endif
  all_tensors["layers_32_scaled"] = layers_32_scaled;
  void *layers_33_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_33_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_input_norm);
  #endif
  all_tensors["layers_33_input_norm"] = layers_33_input_norm;
  void *layers_33_qkv;
  CUDA_CHECK(cudaMalloc(&layers_33_qkv, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_qkv);
  #endif
  all_tensors["layers_33_qkv"] = layers_33_qkv;
  void *layers_33_q;
  CUDA_CHECK(cudaMalloc(&layers_33_q, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_q);
  #endif
  all_tensors["layers_33_q"] = layers_33_q;
  void *layers_33_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_33_q_norm, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_q_norm);
  #endif
  all_tensors["layers_33_q_norm"] = layers_33_q_norm;
  void *layers_33_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_33_q_rope, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_q_rope);
  #endif
  all_tensors["layers_33_q_rope"] = layers_33_q_rope;
  void *layers_33_attention;
  CUDA_CHECK(cudaMalloc(&layers_33_attention, 4096));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_attention);
  #endif
  all_tensors["layers_33_attention"] = layers_33_attention;
  void *layers_33_o;
  CUDA_CHECK(cudaMalloc(&layers_33_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_o);
  #endif
  all_tensors["layers_33_o"] = layers_33_o;
  void *layers_33_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_33_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_post_attention);
  #endif
  all_tensors["layers_33_post_attention"] = layers_33_post_attention;
  void *layers_33_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_33_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_attn_residual);
  #endif
  all_tensors["layers_33_attn_residual"] = layers_33_attn_residual;
  void *layers_33_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_33_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_pre_ff);
  #endif
  all_tensors["layers_33_pre_ff"] = layers_33_pre_ff;
  void *layers_33_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_33_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_gate_up);
  #endif
  all_tensors["layers_33_gate_up"] = layers_33_gate_up;
  void *layers_33_activation;
  CUDA_CHECK(cudaMalloc(&layers_33_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_activation);
  #endif
  all_tensors["layers_33_activation"] = layers_33_activation;
  void *layers_33_down;
  CUDA_CHECK(cudaMalloc(&layers_33_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_down);
  #endif
  all_tensors["layers_33_down"] = layers_33_down;
  void *layers_33_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_33_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_post_ff);
  #endif
  all_tensors["layers_33_post_ff"] = layers_33_post_ff;
  void *layers_33_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_33_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_ff_residual);
  #endif
  all_tensors["layers_33_ff_residual"] = layers_33_ff_residual;
  void *layers_33_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_33_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_ple_gate);
  #endif
  all_tensors["layers_33_ple_gate"] = layers_33_ple_gate;
  void *layers_33_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_33_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_ple_gelu);
  #endif
  all_tensors["layers_33_ple_gelu"] = layers_33_ple_gelu;
  void *layers_33_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_33_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_ple_input);
  #endif
  all_tensors["layers_33_ple_input"] = layers_33_ple_input;
  void *layers_33_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_33_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_ple_gated);
  #endif
  all_tensors["layers_33_ple_gated"] = layers_33_ple_gated;
  void *layers_33_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_33_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_ple_project);
  #endif
  all_tensors["layers_33_ple_project"] = layers_33_ple_project;
  void *layers_33_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_33_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_ple_post);
  #endif
  all_tensors["layers_33_ple_post"] = layers_33_ple_post;
  void *layers_33_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_33_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_ple_residual);
  #endif
  all_tensors["layers_33_ple_residual"] = layers_33_ple_residual;
  void *layers_33_scaled;
  CUDA_CHECK(cudaMalloc(&layers_33_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_33_scaled);
  #endif
  all_tensors["layers_33_scaled"] = layers_33_scaled;
  void *layers_34_input_norm;
  CUDA_CHECK(cudaMalloc(&layers_34_input_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_input_norm);
  #endif
  all_tensors["layers_34_input_norm"] = layers_34_input_norm;
  void *layers_34_qkv;
  CUDA_CHECK(cudaMalloc(&layers_34_qkv, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_qkv);
  #endif
  all_tensors["layers_34_qkv"] = layers_34_qkv;
  void *layers_34_q;
  CUDA_CHECK(cudaMalloc(&layers_34_q, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_q);
  #endif
  all_tensors["layers_34_q"] = layers_34_q;
  void *layers_34_q_norm;
  CUDA_CHECK(cudaMalloc(&layers_34_q_norm, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_q_norm);
  #endif
  all_tensors["layers_34_q_norm"] = layers_34_q_norm;
  void *layers_34_q_rope;
  CUDA_CHECK(cudaMalloc(&layers_34_q_rope, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_q_rope);
  #endif
  all_tensors["layers_34_q_rope"] = layers_34_q_rope;
  void *layers_34_attention;
  CUDA_CHECK(cudaMalloc(&layers_34_attention, 8192));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_attention);
  #endif
  all_tensors["layers_34_attention"] = layers_34_attention;
  void *layers_34_o;
  CUDA_CHECK(cudaMalloc(&layers_34_o, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_o);
  #endif
  all_tensors["layers_34_o"] = layers_34_o;
  void *layers_34_post_attention;
  CUDA_CHECK(cudaMalloc(&layers_34_post_attention, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_post_attention);
  #endif
  all_tensors["layers_34_post_attention"] = layers_34_post_attention;
  void *layers_34_attn_residual;
  CUDA_CHECK(cudaMalloc(&layers_34_attn_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_attn_residual);
  #endif
  all_tensors["layers_34_attn_residual"] = layers_34_attn_residual;
  void *layers_34_pre_ff;
  CUDA_CHECK(cudaMalloc(&layers_34_pre_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_pre_ff);
  #endif
  all_tensors["layers_34_pre_ff"] = layers_34_pre_ff;
  void *layers_34_gate_up;
  CUDA_CHECK(cudaMalloc(&layers_34_gate_up, 49152));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_gate_up);
  #endif
  all_tensors["layers_34_gate_up"] = layers_34_gate_up;
  void *layers_34_activation;
  CUDA_CHECK(cudaMalloc(&layers_34_activation, 24576));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_activation);
  #endif
  all_tensors["layers_34_activation"] = layers_34_activation;
  void *layers_34_down;
  CUDA_CHECK(cudaMalloc(&layers_34_down, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_down);
  #endif
  all_tensors["layers_34_down"] = layers_34_down;
  void *layers_34_post_ff;
  CUDA_CHECK(cudaMalloc(&layers_34_post_ff, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_post_ff);
  #endif
  all_tensors["layers_34_post_ff"] = layers_34_post_ff;
  void *layers_34_ff_residual;
  CUDA_CHECK(cudaMalloc(&layers_34_ff_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_ff_residual);
  #endif
  all_tensors["layers_34_ff_residual"] = layers_34_ff_residual;
  void *layers_34_ple_gate;
  CUDA_CHECK(cudaMalloc(&layers_34_ple_gate, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_ple_gate);
  #endif
  all_tensors["layers_34_ple_gate"] = layers_34_ple_gate;
  void *layers_34_ple_gelu;
  CUDA_CHECK(cudaMalloc(&layers_34_ple_gelu, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_ple_gelu);
  #endif
  all_tensors["layers_34_ple_gelu"] = layers_34_ple_gelu;
  void *layers_34_ple_input;
  CUDA_CHECK(cudaMalloc(&layers_34_ple_input, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_ple_input);
  #endif
  all_tensors["layers_34_ple_input"] = layers_34_ple_input;
  void *layers_34_ple_gated;
  CUDA_CHECK(cudaMalloc(&layers_34_ple_gated, 512));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_ple_gated);
  #endif
  all_tensors["layers_34_ple_gated"] = layers_34_ple_gated;
  void *layers_34_ple_project;
  CUDA_CHECK(cudaMalloc(&layers_34_ple_project, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_ple_project);
  #endif
  all_tensors["layers_34_ple_project"] = layers_34_ple_project;
  void *layers_34_ple_post;
  CUDA_CHECK(cudaMalloc(&layers_34_ple_post, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_ple_post);
  #endif
  all_tensors["layers_34_ple_post"] = layers_34_ple_post;
  void *layers_34_ple_residual;
  CUDA_CHECK(cudaMalloc(&layers_34_ple_residual, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_ple_residual);
  #endif
  all_tensors["layers_34_ple_residual"] = layers_34_ple_residual;
  void *layers_34_scaled;
  CUDA_CHECK(cudaMalloc(&layers_34_scaled, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(layers_34_scaled);
  #endif
  all_tensors["layers_34_scaled"] = layers_34_scaled;
  void *final_norm;
  CUDA_CHECK(cudaMalloc(&final_norm, 3072));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(final_norm);
  #endif
  all_tensors["final_norm"] = final_norm;
  void *logits;
  CUDA_CHECK(cudaMalloc(&logits, 524288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(logits);
  #endif
  all_tensors["logits"] = logits;
  void *logits_div;
  CUDA_CHECK(cudaMalloc(&logits_div, 524288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(logits_div);
  #endif
  all_tensors["logits_div"] = logits_div;
  void *logits_tanh;
  CUDA_CHECK(cudaMalloc(&logits_tanh, 524288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(logits_tanh);
  #endif
  all_tensors["logits_tanh"] = logits_tanh;
  void *logits_softcap;
  CUDA_CHECK(cudaMalloc(&logits_softcap, 524288));
  #ifdef MODE_ONEPASS
  generated_owned_cuda_allocations.push_back(logits_softcap);
  #endif
  all_tensors["logits_softcap"] = logits_softcap;
  all_tensors["nullptr"] = nullptr;
  construct_task_graph(num_gpus, my_gpu_id, all_tasks, all_events, first_tasks, all_tensors);
  cudaDeviceSynchronize();
}

__device__ __forceinline__
void _execute_task(TaskDesc const* task_desc,
                   RuntimeConfig const &runtime_config) {
  if (task_desc->task_type == TASK_LINEAR && task_desc->variant_id == 0) {
      kernel::linear_kernel<bfloat16, 1, 64, 1536, 8960>(
      task_desc->input_ptrs[0],
      task_desc->input_ptrs[1],
      nullptr,
      task_desc->output_ptrs[0],
      runtime_config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS],
      false/*residual*/);

  }
  else if (task_desc->task_type == TASK_LINEAR && task_desc->variant_id == 1) {
      kernel::linear_kernel<bfloat16, 1, 64, 1536, 2560>(
      task_desc->input_ptrs[0],
      task_desc->input_ptrs[1],
      nullptr,
      task_desc->output_ptrs[0],
      runtime_config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS],
      false/*residual*/);

  }
  else if (task_desc->task_type == TASK_LINEAR && task_desc->variant_id == 2) {
      kernel::linear_kernel<bfloat16, 1, 64, 2048, 1536>(
      task_desc->input_ptrs[0],
      task_desc->input_ptrs[1],
      nullptr,
      task_desc->output_ptrs[0],
      runtime_config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS],
      false/*residual*/);

  }
  else if (task_desc->task_type == TASK_LINEAR && task_desc->variant_id == 3) {
      kernel::linear_kernel<bfloat16, 1, 64, 1536, 12288>(
      task_desc->input_ptrs[0],
      task_desc->input_ptrs[1],
      nullptr,
      task_desc->output_ptrs[0],
      runtime_config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS],
      false/*residual*/);

  }
  else if (task_desc->task_type == TASK_LINEAR && task_desc->variant_id == 4) {
      kernel::linear_kernel<bfloat16, 1, 64, 6144, 1536>(
      task_desc->input_ptrs[0],
      task_desc->input_ptrs[1],
      nullptr,
      task_desc->output_ptrs[0],
      runtime_config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS],
      false/*residual*/);

  }
  else if (task_desc->task_type == TASK_LINEAR && task_desc->variant_id == 5) {
      kernel::linear_kernel<bfloat16, 1, 64, 1536, 256>(
      task_desc->input_ptrs[0],
      task_desc->input_ptrs[1],
      nullptr,
      task_desc->output_ptrs[0],
      runtime_config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS],
      false/*residual*/);

  }
  else if (task_desc->task_type == TASK_LINEAR && task_desc->variant_id == 6) {
      kernel::linear_kernel<bfloat16, 1, 64, 256, 1536>(
      task_desc->input_ptrs[0],
      task_desc->input_ptrs[1],
      nullptr,
      task_desc->output_ptrs[0],
      runtime_config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS],
      false/*residual*/);

  }
  else if (task_desc->task_type == TASK_LINEAR && task_desc->variant_id == 7) {
      kernel::linear_kernel<bfloat16, 1, 64, 1536, 5120>(
      task_desc->input_ptrs[0],
      task_desc->input_ptrs[1],
      nullptr,
      task_desc->output_ptrs[0],
      runtime_config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS],
      false/*residual*/);

  }
  else if (task_desc->task_type == TASK_LINEAR && task_desc->variant_id == 8) {
      kernel::linear_kernel<bfloat16, 1, 64, 4096, 1536>(
      task_desc->input_ptrs[0],
      task_desc->input_ptrs[1],
      nullptr,
      task_desc->output_ptrs[0],
      runtime_config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS],
      false/*residual*/);

  }
  else if (task_desc->task_type == TASK_LINEAR && task_desc->variant_id == 9) {
      kernel::linear_kernel<bfloat16, 1, 64, 1536, 2048>(
      task_desc->input_ptrs[0],
      task_desc->input_ptrs[1],
      nullptr,
      task_desc->output_ptrs[0],
      runtime_config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS],
      false/*residual*/);

  }
  else if (task_desc->task_type == TASK_LINEAR && task_desc->variant_id == 10) {
      kernel::linear_kernel<bfloat16, 1, 64, 1536, 24576>(
      task_desc->input_ptrs[0],
      task_desc->input_ptrs[1],
      nullptr,
      task_desc->output_ptrs[0],
      runtime_config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS],
      false/*residual*/);

  }
  else if (task_desc->task_type == TASK_LINEAR && task_desc->variant_id == 11) {
      kernel::linear_kernel<bfloat16, 1, 64, 12288, 1536>(
      task_desc->input_ptrs[0],
      task_desc->input_ptrs[1],
      nullptr,
      task_desc->output_ptrs[0],
      runtime_config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS],
      false/*residual*/);

  }
  else if (task_desc->task_type == TASK_LINEAR && task_desc->variant_id == 12) {
      kernel::linear_kernel<bfloat16, 1, 64, 1536, 4096>(
      task_desc->input_ptrs[0],
      task_desc->input_ptrs[1],
      nullptr,
      task_desc->output_ptrs[0],
      runtime_config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS],
      false/*residual*/);

  }
  else if (task_desc->task_type == TASK_LINEAR && task_desc->variant_id == 13) {
      kernel::linear_kernel<bfloat16, 1, 64, 1536, 262144>(
      task_desc->input_ptrs[0],
      task_desc->input_ptrs[1],
      nullptr,
      task_desc->output_ptrs[0],
      runtime_config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS],
      false/*residual*/);

  }
  else if (task_desc->task_type == TASK_GEMMA4_RMSNORM && task_desc->variant_id == 0) {
      kernel::gemma4_rmsnorm_task_impl<bfloat16, 256, true>(
   task_desc->input_ptrs[0],
   task_desc->input_ptrs[1],
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_RMSNORM && task_desc->variant_id == 1) {
      kernel::gemma4_rmsnorm_task_impl<bfloat16, 1536, true>(
   task_desc->input_ptrs[0],
   task_desc->input_ptrs[1],
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_RMSNORM && task_desc->variant_id == 2) {
      kernel::gemma4_rmsnorm_task_impl<bfloat16, 256, false>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_RMSNORM && task_desc->variant_id == 3) {
      kernel::gemma4_rmsnorm_task_impl<bfloat16, 512, true>(
   task_desc->input_ptrs[0],
   task_desc->input_ptrs[1],
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_RMSNORM && task_desc->variant_id == 4) {
      kernel::gemma4_rmsnorm_task_impl<bfloat16, 512, false>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ROPE && task_desc->variant_id == 0) {
      kernel::gemma4_rope_task_impl<bfloat16, 8, 256>(
   task_desc->input_ptrs[0], task_desc->input_ptrs[1],
   task_desc->input_ptrs[2], task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ROPE && task_desc->variant_id == 1) {
      kernel::gemma4_rope_task_impl<bfloat16, 1, 256>(
   task_desc->input_ptrs[0], task_desc->input_ptrs[1],
   task_desc->input_ptrs[2], task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ROPE && task_desc->variant_id == 2) {
      kernel::gemma4_rope_task_impl<bfloat16, 8, 512>(
   task_desc->input_ptrs[0], task_desc->input_ptrs[1],
   task_desc->input_ptrs[2], task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ROPE && task_desc->variant_id == 3) {
      kernel::gemma4_rope_task_impl<bfloat16, 1, 512>(
   task_desc->input_ptrs[0], task_desc->input_ptrs[1],
   task_desc->input_ptrs[2], task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ATTENTION && task_desc->variant_id == 0) {
    gemma4_mpk::decode_attention<256,512>(
 task_desc->input_ptrs[0],task_desc->input_ptrs[1],task_desc->input_ptrs[2],
 static_cast<int64_t const*>(task_desc->input_ptrs[3]),task_desc->output_ptrs[0],0);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ATTENTION && task_desc->variant_id == 1) {
    gemma4_mpk::decode_attention<512,0>(
 task_desc->input_ptrs[0],task_desc->input_ptrs[1],task_desc->input_ptrs[2],
 static_cast<int64_t const*>(task_desc->input_ptrs[3]),task_desc->output_ptrs[0],0);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 0) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 7, 1536, -262144>(
   task_desc->input_ptrs[0],
   task_desc->input_ptrs[1],
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 1) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 9, 1536, 0>(
   task_desc->input_ptrs[0],
   task_desc->input_ptrs[1],
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 2) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 7, 8960, 262144>(
   task_desc->input_ptrs[0],
   task_desc->input_ptrs[1],
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 3) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 9, 8960, 0>(
   task_desc->input_ptrs[0],
   task_desc->input_ptrs[1],
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 4) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 0, 8960, 0>(
   task_desc->input_ptrs[0],
   task_desc->input_ptrs[1],
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 5) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 2048, 0>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 6) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 2048>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 7) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 2304>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 8) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 0, 1536, 0>(
   task_desc->input_ptrs[0],
   task_desc->input_ptrs[1],
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 9) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 10, 6144, 0>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 10) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 5, 256, 0>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 11) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 0>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 12) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 1, 256, 0>(
   task_desc->input_ptrs[0],
   task_desc->input_ptrs[1],
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 13) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 256>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 14) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 512>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 15) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 768>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 16) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 4096, 0>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 17) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 512, 4096>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 18) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 512, 4608>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 19) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 1024>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 20) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 1280>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 21) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 1536>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 22) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 1792>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 23) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 2560>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 24) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 2816>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 25) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 3072>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 26) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 3328>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 27) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 3584>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 28) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 10, 12288, 0>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 29) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 3840>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 30) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 4096>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 31) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 4352>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 32) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 4608>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 33) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 4864>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 34) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 5120>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 35) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 5376>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 36) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 5632>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 37) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 5888>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 38) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 6144>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 39) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 6400>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 40) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 6656>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 41) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 6912>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 42) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 7168>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 43) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 7424>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 44) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 7680>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 45) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 7936>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 46) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 8192>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 47) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 8448>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 48) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 8, 256, 8704>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 49) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 2, 262144, 0>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 50) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 3, 262144, 0>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == 51) {
      kernel::gemma4_elementwise_task_impl<bfloat16, 4, 262144, 0>(
   task_desc->input_ptrs[0],
   nullptr,
   task_desc->output_ptrs[0]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_KV_OWNER && task_desc->variant_id == 0) {
    gemma4_mpk::owner_store<256>(
 task_desc->input_ptrs[0],task_desc->input_ptrs[1],
 static_cast<int64_t const*>(task_desc->input_ptrs[2]),task_desc->output_ptrs[0],task_desc->output_ptrs[1]);

  }
  else if (task_desc->task_type == TASK_GEMMA4_KV_OWNER && task_desc->variant_id == 1) {
    gemma4_mpk::owner_store<512>(
 task_desc->input_ptrs[0],task_desc->input_ptrs[1],
 static_cast<int64_t const*>(task_desc->input_ptrs[2]),task_desc->output_ptrs[0],task_desc->output_ptrs[1]);

  }
}
