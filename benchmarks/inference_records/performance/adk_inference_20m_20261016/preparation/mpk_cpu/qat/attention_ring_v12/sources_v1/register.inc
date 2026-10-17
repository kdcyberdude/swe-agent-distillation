int TaskRegister::register_gemma31b_attention_task(threadblock::Graph const& graph,std::vector<int> const& params) {
  auto require=[](bool ok){if(!ok)throw std::runtime_error("Original31B multi-KV attention ABI rejected");};
  require(params.size()==4);int d=params[0],nk=params[1],window=params[2];bool owner=params[3]==0;
  require(params[3]==0||params[3]==1);
  require((d==256&&nk==16&&window==1024)||(d==512&&nk==4&&window==0));
  require(graph.grid_dim.x==(owner?nk:32)&&graph.grid_dim.y==1&&graph.grid_dim.z==1);
  require(graph.block_dim.x==128&&graph.block_dim.y==1&&graph.block_dim.z==1&&graph.forloop_range==1&&graph.operators.size()==5);
  std::vector<tb::TBInputOp*> ops;
  for(auto const& op:graph.operators){require(op->op_type==type::TB_INPUT_OP);auto* input=static_cast<tb::TBInputOp*>(op);require(input->output_tensors.size()==1);ops.push_back(input);}
  for(int i=0;i<5;++i){
    auto const& t=ops[i]->dtensor;bool pos=i==(owner?2:3);bool cache=owner?i>=3:(i==1||i==2);bool partition=owner?i<2:(i==0||i==4);
    require(t.data_type==(pos?type::DT_INT64:type::DT_BFLOAT16));
    if(pos)require(t.num_dims==1&&t.dim[0]==1&&t.stride[0]==1);
    else if(cache)require(t.num_dims==3&&t.dim[0]==(d==256?1024:32768)&&t.dim[1]==nk&&t.dim[2]==d&&t.stride[0]==nk*d&&t.stride[1]==d&&t.stride[2]==1);
    else require(t.num_dims==2&&t.dim[0]==(owner?nk:32)&&t.dim[1]==d&&t.stride[0]==d&&t.stride[1]==1);
    require(ops[i]->input_map.x==(partition?0:-1)&&ops[i]->input_map.y==-1&&ops[i]->input_map.z==-1&&ops[i]->forloop_dim==-1);
    auto const& local=ops[i]->output_tensors[0];require(local.num_dims==t.num_dims);
    for(int j=0;j<t.num_dims;++j)require(local.dim[j]==((partition&&j==0)?1:t.dim[j]));
    gemma4_span(t);
  }
  for(int i=0;i<5;++i)for(int j=i+1;j<5;++j)gemma4_disjoint(ops[i]->dtensor,ops[j]->dtensor);
  mirage::transpiler::CodeKeeper code;
  if(owner){
    code.e("gemma31b_attention_ring_v12::store<$,$>(",d,nk);
    code.e("task_desc->input_ptrs[0],task_desc->input_ptrs[1],static_cast<int64_t const*>(task_desc->input_ptrs[2]),task_desc->output_ptrs[0],task_desc->output_ptrs[1],task_desc->task_metadata.task_offset);");
  }else{
    code.e("gemma31b_attention_ring_v12::attend<$,$,$>(",d,nk,window);
    code.e("task_desc->input_ptrs[0],task_desc->input_ptrs[1],task_desc->input_ptrs[2],static_cast<int64_t const*>(task_desc->input_ptrs[3]),task_desc->output_ptrs[0],task_desc->task_metadata.task_offset);");
  }
  return register_task_variant(owner?TASK_GEMMA31B_MULTI_KV_STORE:TASK_GEMMA31B_GQA_ATTENTION,code.to_string());
}
