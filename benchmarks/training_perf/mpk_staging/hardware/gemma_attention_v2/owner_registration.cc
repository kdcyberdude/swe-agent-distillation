// OriginalBF16 KV append as explicit persistent owner task; shared readers omit it.
int TaskRegister::register_gemma4_owner_task(threadblock::Graph const &bgraph,
                                          std::vector<int> const &params) {
  auto require=[](bool ok) { if (!ok) throw std::runtime_error("Gemma4 KV owner ABI rejected"); };
  require(params.size()==1);
  int const d=params[0];require(d==256 || d==512);
  require(bgraph.operators.size()==5);
  require(bgraph.grid_dim.x==1 && bgraph.grid_dim.y==1 && bgraph.grid_dim.z==1);
  require(bgraph.block_dim.x==128 && bgraph.block_dim.y==1 && bgraph.block_dim.z==1);
  std::vector<tb::TBInputOp*> ops;
  for (auto const& op:bgraph.operators) {
    require(op->op_type==mirage::type::TB_INPUT_OP);
    ops.push_back(static_cast<tb::TBInputOp*>(op));
  }
  for (int i:{0,1,3,4}) {
    auto const& x=ops[i]->dtensor;
    require(x.data_type==type::DT_BFLOAT16 && x.num_dims==2);
    require(x.dim[0]==(i<2 ? 1:32768) && x.dim[1]==d);
    require(x.stride[0]==d && x.stride[1]==1);
  }
  auto const& p=ops[2]->dtensor;
  require(p.data_type==type::DT_INT64 && p.num_dims==1 && p.dim[0]==1 && p.stride[0]==1);
  for (int i=0;i<5;++i)
    require(ops[i]->input_map.x==-1 && ops[i]->input_map.y==-1 && ops[i]->input_map.z==-1);
  auto storage=[](auto const& x){return x.base_guid ? x.base_guid : x.guid;};
  require(storage(ops[3]->dtensor)!=storage(ops[4]->dtensor));
  for (int i:{0,1,2}) for(int j:{3,4})
    require(storage(ops[i]->dtensor)!=storage(ops[j]->dtensor));
  mirage::transpiler::CodeKeeper code;
  code.e("gemma4_mpk::owner_store<$>(",d);
  code.e(" task_desc->input_ptrs[0],task_desc->input_ptrs[1],");
  code.e(" static_cast<int64_t const*>(task_desc->input_ptrs[2]),task_desc->output_ptrs[0],task_desc->output_ptrs[1]);");
  return register_task_variant(TASK_GEMMA4_KV_OWNER,code.to_string());
}
