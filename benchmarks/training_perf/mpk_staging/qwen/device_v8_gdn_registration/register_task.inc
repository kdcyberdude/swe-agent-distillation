// Six immutable inputs, two mutable outputs. State is read/write output memory.
int TaskRegister::register_qwen_original_gdn_mtp5_task(
    threadblock::Graph const &bgraph, std::vector<int> const &params) {
  if(params.size()!=3 || params[0]<2 || params[0]>6 || params[1]<0 || params[1]>1 || params[2]<0 || params[2]>1
      || bgraph.operators.size()!=8 || bgraph.grid_dim.x!=1 || bgraph.grid_dim.y!=1 || bgraph.grid_dim.z!=1
      || bgraph.block_dim.x!=128 || bgraph.block_dim.y!=1 || bgraph.block_dim.z!=1 || bgraph.forloop_range!=1)
    throw std::runtime_error("Original GDN exact task ABI required");
  std::vector<tb::TBInputOp *> ops;
  for(auto const &op:bgraph.operators) {
    if(op->op_type!=type::TB_INPUT_OP) throw std::runtime_error("Original GDN task input op required");
    ops.push_back(static_cast<tb::TBInputOp *>(op));
  }
  const int rows[8]={5,5,1,1,1,1,params[0],5},cols[8]={10240,6240,48,48,128,8,786432,6144};
  const type::DataType types[8]={type::DT_BFLOAT16,type::DT_BFLOAT16,type::DT_FLOAT32,
    params[1] ? type::DT_BFLOAT16:type::DT_FLOAT32,params[2] ? type::DT_BFLOAT16:type::DT_FLOAT32,
    type::DT_INT32,type::DT_FLOAT32,type::DT_BFLOAT16};
  for(int i=0;i<8;++i) {
    auto const &d=ops[i]->dtensor;
    if(d.num_dims!=2 || d.dim[0]!=rows[i] || d.dim[1]!=cols[i] || d.stride[0]!=cols[i] || d.stride[1]!=1 || d.data_type!=types[i]
        || ops[i]->input_map.x!=-1 || ops[i]->input_map.y!=-1 || ops[i]->input_map.z!=-1 || ops[i]->forloop_dim!=-1)
      throw std::runtime_error("Original GDN dtype/shape/stride/partition changed");
    for(int j=0;j<i;++j) {
      auto const &other=ops[j]->dtensor;
      if((d.base_guid ? d.base_guid:d.guid)==(other.base_guid ? other.base_guid:other.guid))
        throw std::runtime_error("Original GDN buffers must not alias");
    }
  }
  mirage::transpiler::CodeKeeper code;
  code.e("extern __shared__ __align__(16) unsigned char qwen_gdn_scratch[];");
  code.e("qwen_original_gdn_v6::GdnDecodeStrides strides{10240,6240,6240,6240,786432};");
  code.e("for(int head=0;head<48;++head) {");
  code.e("qwen_original_gdn_v6::original_gdn_post_conv_callback<float,3,false,mirage::runtime::MAX_DYNAMIC_SHARED_MEMORY_SIZE>(");
  code.e("static_cast<nv_bfloat16 const*>(task_desc->input_ptrs[0]),");
  code.e("static_cast<nv_bfloat16 const*>(task_desc->input_ptrs[1]),static_cast<nv_bfloat16 const*>(task_desc->input_ptrs[1])+48,");
  code.e("static_cast<float const*>(task_desc->input_ptrs[2]),task_desc->input_ptrs[3],");
  code.e("static_cast<int const*>(task_desc->input_ptrs[5])+3,static_cast<int const*>(task_desc->input_ptrs[5]),static_cast<int const*>(task_desc->input_ptrs[5])+2,");
  code.e("static_cast<float*>(task_desc->output_ptrs[0]),static_cast<nv_bfloat16 const*>(task_desc->input_ptrs[1])+96,task_desc->input_ptrs[4],");
  code.e("static_cast<nv_bfloat16*>(task_desc->output_ptrs[1]),16,48,5,"+std::to_string(params[1])+","+std::to_string(params[2])+",0.08838834764831845f,1.e-6f,strides,0,head,qwen_gdn_scratch);");
  code.e("}");
  return register_task_variant(TASK_QWEN_ORIGINAL_GDN_MTP5,code.to_string());
}
