// Original checkpoint-layout QAT M1N64K128 tile only; not a full projection.
int TaskRegister::register_gemma31b_original_qat_tile_task(
    threadblock::Graph const &bgraph, std::vector<int> const &params) {
  if (params != std::vector<int>({1,64,128}) || bgraph.operators.size()!=4
      || bgraph.block_dim.x!=128 || bgraph.block_dim.y!=1 || bgraph.block_dim.z!=1
      || bgraph.grid_dim.x!=1 || bgraph.grid_dim.y!=1 || bgraph.grid_dim.z!=1)
    throw std::runtime_error("Original QAT tile params/arity/launch ABI");
  std::vector<tb::TBInputOp *> ops;
  for (auto const &op:bgraph.operators) {
    if (op->op_type!=type::TB_INPUT_OP) throw std::runtime_error("Original QAT tile descriptor required");
    ops.push_back(static_cast<tb::TBInputOp *>(op));
  }
  const int rows[4]={1,64,64,1}, cols[4]={128,16,4,64};
  for (int i=0;i<4;i++) {
    auto const &d=ops[i]->dtensor;
    if (d.num_dims!=2 || d.dim[0]!=rows[i] || d.dim[1]!=cols[i]
        || d.stride[0]!=cols[i] || d.stride[1]!=1
        || d.data_type!=(i==1 ? type::DT_INT32 : type::DT_BFLOAT16))
      throw std::runtime_error("Original QAT checkpoint tensor shape/stride/dtype");
    if (i<3) {
      auto const &out=ops[3]->dtensor;
      if ((d.base_guid ? d.base_guid : d.guid)==(out.base_guid ? out.base_guid : out.guid))
        throw std::runtime_error("Original QAT output must not alias inputs");
    }
  }
  mirage::transpiler::CodeKeeper code;
  code.inc_indent();
  code.e("gemma31b_qat_v2::tile_m1_n64_k128(");
  code.e(" static_cast<nv_bfloat16 const *>(task_desc->input_ptrs[0]),");
  code.e(" static_cast<int32_t const *>(task_desc->input_ptrs[1]),");
  code.e(" static_cast<nv_bfloat16 const *>(task_desc->input_ptrs[2]),");
  code.e(" static_cast<nv_bfloat16 *>(task_desc->output_ptrs[0]));");
  return register_task_variant(TASK_GEMMA31B_ORIGINAL_QAT_TILE,code.to_string());
}
