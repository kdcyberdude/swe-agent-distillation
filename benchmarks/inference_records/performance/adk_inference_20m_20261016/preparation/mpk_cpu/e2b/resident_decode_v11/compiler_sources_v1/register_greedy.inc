// Insert after existing gemma4_span/disjoint definitions.
int TaskRegister::register_gemma4_greedy_task(threadblock::Graph const &g,std::vector<int> const &params) {
  auto require=[](bool ok){if(!ok)throw std::runtime_error("Gemma4 greedy task ABI rejected");};
  require(params.size()==1 && (params[0]==0 || params[0]==1));
  bool final=params[0]==1;
  require(g.grid_dim.x==(final?1:256) && g.grid_dim.y==1 && g.grid_dim.z==1 &&
          g.block_dim.x==128 && g.block_dim.y==1 && g.block_dim.z==1 && g.forloop_range==1);
  require(g.operators.size()==3);
  std::vector<tb::TBInputOp*> ops;
  for(auto const &op:g.operators) {
    require(op->op_type==type::TB_INPUT_OP);
    auto *input=static_cast<tb::TBInputOp*>(op);
    require(input->output_tensors.size()==1);ops.push_back(input);
  }
  for(int i=0;i<3;i++) {
    auto const &d=ops[i]->dtensor;
    require(d.num_dims==(final && i==2?1:2));
    if(d.num_dims==2)require(d.dim[0]==1 && d.stride[0]==d.dim[1] && d.stride[1]==1);
    else require(d.dim[0]==1 && d.stride[0]==1);
    auto expected=final ? (i==0?type::DT_FLOAT32:type::DT_INT64) : (i==0?type::DT_BFLOAT16:(i==1?type::DT_FLOAT32:type::DT_INT64));
    require(d.data_type==expected);
    if(!final)require(d.dim[1]==(i==0?262144:256));
    else if(i<2)require(d.dim[1]==256);
    require(ops[i]->input_map.x==(final?-1:1) && ops[i]->input_map.y==-1 && ops[i]->input_map.z==-1);
    require(ops[i]->forloop_dim==(final && i==2?0:1));
    auto const &local=ops[i]->output_tensors[0];
    if(!final)require(local.dim[0]==1 && local.dim[1]==(i==0?1024:1));
    else if(i<2)require(local.dim[0]==1 && local.dim[1]==256);
    else require(local.num_dims==1 && local.dim[0]==1);
    gemma4_span(d);
  }
  for(int i=0;i<3;i++)for(int j=i+1;j<3;j++)gemma4_disjoint(ops[i]->dtensor,ops[j]->dtensor);
  mirage::transpiler::CodeKeeper code;
  if(final)code.e("kernel::gemma4_greedy_final(task_desc->input_ptrs[0],task_desc->input_ptrs[1],task_desc->output_ptrs[0]);");
  else code.e("kernel::gemma4_greedy_partial<bfloat16>(task_desc->input_ptrs[0],task_desc->output_ptrs[0],task_desc->output_ptrs[1],task_desc->task_metadata.task_offset);");
  return register_task_variant(final?TASK_GEMMA4_GREEDY_FINAL:TASK_GEMMA4_GREEDY_PARTIAL,code.to_string());
}
