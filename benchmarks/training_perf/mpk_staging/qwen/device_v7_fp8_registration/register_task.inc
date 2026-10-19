// Raw-byte views preserve original E4M3 bits; original scales remain FP32.
int TaskRegister::register_qwen_original_fp8_n64_task(
    threadblock::Graph const &bgraph, std::vector<int> const &params) {
  if (params.size()!=3 || params[0]!=5 || params[1]!=64
      || (params[2]!=128 && params[2]!=17408) || bgraph.operators.size()!=5
      || bgraph.block_dim.x!=128 || bgraph.block_dim.y!=1 || bgraph.block_dim.z!=1
      || bgraph.grid_dim.x!=1 || bgraph.grid_dim.y!=1 || bgraph.grid_dim.z!=1)
    throw std::runtime_error("Original Qwen FP8 N64 task params/arity/launch ABI");
  const int k=params[2];
  std::vector<tb::TBInputOp *> ops;
  for (auto const &op:bgraph.operators) {
    if(op->op_type!=type::TB_INPUT_OP) throw std::runtime_error("Original FP8 input descriptor required");
    ops.push_back(static_cast<tb::TBInputOp *>(op));
  }
  const int rows[5]={5,64,5,1,5}, cols[5]={k,k,k/128,k/128,64};
  for(int i=0;i<5;i++) {
    auto const &d=ops[i]->dtensor;
    const auto dtype=i<2 ? type::DT_UINT8 : (i<4 ? type::DT_FLOAT32 : type::DT_BFLOAT16);
    if(d.num_dims!=2 || d.dim[0]!=rows[i] || d.dim[1]!=cols[i]
        || d.stride[0]!=cols[i] || d.stride[1]!=1 || d.data_type!=dtype)
      throw std::runtime_error("Original Qwen FP8 raw-byte/block128 layout changed");
    if(i<4) {
      auto const &out=ops[4]->dtensor;
      if((d.base_guid ? d.base_guid : d.guid)==(out.base_guid ? out.base_guid : out.guid))
        throw std::runtime_error("Original FP8 output must not alias inputs");
    }
  }
  mirage::transpiler::CodeKeeper code;
  code.inc_indent();
  code.e("qwen_original_fp8_v5::projection_n64<5,"+std::to_string(k)+">(");
  code.e(" static_cast<uint8_t const *>(task_desc->input_ptrs[0]),");
  code.e(" static_cast<uint8_t const *>(task_desc->input_ptrs[1]),");
  code.e(" static_cast<float const *>(task_desc->input_ptrs[2]),");
  code.e(" static_cast<float const *>(task_desc->input_ptrs[3]),");
  code.e(" static_cast<nv_bfloat16 *>(task_desc->output_ptrs[0]));");
  return register_task_variant(TASK_QWEN_ORIGINAL_FP8_N64,code.to_string());
}
