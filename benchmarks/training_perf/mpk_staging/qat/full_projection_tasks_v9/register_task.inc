int TaskRegister::register_gemma31b_native_ordered_fp32_task(
    threadblock::Graph const& graph,std::vector<int> const& params) {
  auto require=[](bool ok){if(!ok)throw std::runtime_error("Native QAT ordered FP32 fragment ABI");};
  require(params.size()==3);
  int const tile_n=params[0],slices=params[1];
  require((tile_n==64 || tile_n==128) && slices>=1 && slices<=512 && params[2]==8);
  require(graph.grid_dim.x==1 && graph.grid_dim.y==1 && graph.grid_dim.z==1
      && graph.block_dim.x==128 && graph.block_dim.y==1 && graph.block_dim.z==1 && graph.forloop_range==1 && graph.operators.size()==2);
  std::vector<tb::TBInputOp*> inputs;
  for(auto const& op:graph.operators) {
    require(op->op_type==type::TB_INPUT_OP);auto* input=static_cast<tb::TBInputOp*>(op);
    require(input->output_tensors.size()==1);inputs.push_back(input);
  }
  for(int i=0;i<2;++i) {
    auto const& d=inputs[i]->dtensor;auto const& local=inputs[i]->output_tensors[0];
    require(d.num_dims==2 && d.dim[0]==(i==0?slices:1) && d.dim[1]==16*tile_n
        && d.stride[0]==16*tile_n && d.stride[1]==1 && d.data_type==type::DT_FLOAT32);
    require(inputs[i]->input_map.x==-1 && inputs[i]->input_map.y==-1 && inputs[i]->input_map.z==-1 && inputs[i]->forloop_dim==-1);
    require(local.num_dims==2 && local.dim[0]==d.dim[0] && local.dim[1]==d.dim[1]);
    require(d.view_offset%16==0);gemma4_span(d);
  }
  gemma4_disjoint(inputs[0]->dtensor,inputs[1]->dtensor);
  mirage::transpiler::CodeKeeper code;
  code.e("gemma31b_native_reduce_v9::ordered_fp32_fragments<"+std::to_string(tile_n)+","+std::to_string(slices)+">(");
  code.e("static_cast<float const*>(task_desc->input_ptrs[0]),static_cast<float*>(task_desc->output_ptrs[0]));");
  return register_task_variant(TASK_GEMMA31B_NATIVE_ORDERED_FP32,code.to_string());
}
