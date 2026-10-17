// Insert inside mirage::runtime namespace in src/kernel/task_register.cc.
// Host graph validation plus generated callback body for the real task ABI.
int TaskRegister::register_gemma4_attention_task(threadblock::Graph const &bgraph,
                                               std::vector<int> const &params) {
  if (!(params.size() == 2)) throw std::runtime_error("Gemma4 attention ABI rejected");
  int const d=params[0], window=params[1];
  if (!((d==256 && window==512) || (d==512 && window==0))) throw std::runtime_error("Gemma4 attention ABI rejected");
  if (!(bgraph.grid_dim.x==8 && bgraph.grid_dim.y==1 && bgraph.grid_dim.z==1)) throw std::runtime_error("Gemma4 attention ABI rejected");
  if (!(bgraph.block_dim.x==128 && bgraph.block_dim.y==1 && bgraph.block_dim.z==1)) throw std::runtime_error("Gemma4 attention ABI rejected");
  if (!(bgraph.operators.size()==5)) throw std::runtime_error("Gemma4 attention ABI rejected"); // Q, K, V, int64 position, output
  std::vector<tb::TBInputOp*> ops;
  for (auto const& op:bgraph.operators) {
    if (!(op->op_type==mirage::type::TB_INPUT_OP)) throw std::runtime_error("Gemma4 attention ABI rejected");
    ops.push_back(static_cast<tb::TBInputOp*>(op));
  }
  for (int i: {0,1,2,4}) if (!(ops[i]->dtensor.data_type==type::DT_BFLOAT16)) throw std::runtime_error("Gemma4 attention ABI rejected");
  if (!(ops[3]->dtensor.data_type==type::DT_INT64)) throw std::runtime_error("Gemma4 attention ABI rejected");
  if (!(ops[0]->dtensor.num_dims==2 && ops[0]->dtensor.dim[0]==8 && ops[0]->dtensor.dim[1]==d)) throw std::runtime_error("Gemma4 attention ABI rejected");
  if (!(ops[4]->dtensor.num_dims==2 && ops[4]->dtensor.dim[0]==8 && ops[4]->dtensor.dim[1]==d)) throw std::runtime_error("Gemma4 attention ABI rejected");
  // Each CTA receives exactly one disjoint Q/output head slice.
  if (!(ops[0]->output_tensors[0].dim[0]==1 && ops[0]->output_tensors[0].dim[1]==d)) throw std::runtime_error("Gemma4 attention ABI rejected");
  if (!(ops[4]->output_tensors[0].dim[0]==1 && ops[4]->output_tensors[0].dim[1]==d)) throw std::runtime_error("Gemma4 attention ABI rejected");
  for (int i:{1,2}) {
    if (!(ops[i]->dtensor.num_dims==2 && ops[i]->dtensor.dim[0]==32768 && ops[i]->dtensor.dim[1]==d)) throw std::runtime_error("Gemma4 attention ABI rejected");
    if (!(ops[i]->output_tensors[0].dim[0]==32768)) throw std::runtime_error("Gemma4 attention ABI rejected");
    if (!(ops[i]->dtensor.stride[0]==d && ops[i]->dtensor.stride[1]==1)) throw std::runtime_error("Gemma4 attention ABI rejected");
    if (!(ops[i]->input_map.x==-1 && ops[i]->input_map.y==-1 && ops[i]->input_map.z==-1)) throw std::runtime_error("Gemma4 attention ABI rejected");
  }
  for (int i:{0,4}) {
    if (!(ops[i]->dtensor.stride[0]==d && ops[i]->dtensor.stride[1]==1)) throw std::runtime_error("Gemma4 attention ABI rejected");
    if (!(ops[i]->input_map.x==0 && ops[i]->input_map.y==-1 && ops[i]->input_map.z==-1)) throw std::runtime_error("Gemma4 attention ABI rejected");
  }
  if (!(ops[3]->input_map.x==-1 && ops[3]->input_map.y==-1 && ops[3]->input_map.z==-1)) throw std::runtime_error("Gemma4 attention ABI rejected");
  if (!(ops[3]->dtensor.num_dims==1 && ops[3]->dtensor.dim[0]==1)) throw std::runtime_error("Gemma4 attention ABI rejected");
  mirage::transpiler::CodeKeeper code;
  code.e("gemma4_mpk::decode_attention<$,$>(",d,window);
  code.e(" task_desc->input_ptrs[0],task_desc->input_ptrs[1],task_desc->input_ptrs[2],");
  code.e(" static_cast<int64_t const*>(task_desc->input_ptrs[3]),task_desc->output_ptrs[0],0);");
  return register_task_variant(TASK_GEMMA4_ATTENTION,code.to_string());
}
