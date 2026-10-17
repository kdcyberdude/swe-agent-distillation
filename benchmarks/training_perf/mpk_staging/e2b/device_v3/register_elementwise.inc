// Params[mode,N,AUX]. Inputs A,B only for modes0/1/7/9; otherwise A only.
int TaskRegister::register_gemma4_elementwise_task(
    threadblock::Graph const &bgraph,std::vector<int> const &params) {
  if(params.size()!=3) throw std::runtime_error("Gemma4 elementwise params ABI");
  int mode=params[0],n=params[1],aux=params[2];
  int ni=(mode==0 || mode==1 || mode==7 || mode==9)?2:1;
  if(mode<0 || mode>9 || n<1 || bgraph.operators.size()!=size_t(ni+1))
    throw std::runtime_error("Gemma4 elementwise mode/arity/length");
  std::vector<tb::TBInputOp *> ops;
  for(auto const &op:bgraph.operators) {
    if(op->op_type!=mirage::type::TB_INPUT_OP) throw std::runtime_error("Gemma4 elementwise descriptors");
    ops.push_back(static_cast<tb::TBInputOp *>(op));
  }
  for(int i=0;i<=ni;i++) {
    auto const &d=ops[i]->dtensor;
    auto expected=(mode==7 && i==0)?type::DT_INT64:((mode==9 && i==1 && aux==1)?type::DT_FLOAT32:type::DT_BFLOAT16);
    if(d.data_type!=expected || d.num_dims<1 || d.stride[d.num_dims-1]!=1)
      throw std::runtime_error("Gemma4 elementwise dtype/contiguous stride");
  }
  auto const &out=ops[ni]->output_tensors[0];
  if(out.num_dims!=2 || out.dim[0]!=1 || out.dim[1]!=n)
    throw std::runtime_error("Gemma4 elementwise output row");
  auto const &a=ops[0]->dtensor;
  if(mode==7) {
    auto const &table=ops[1]->dtensor;
    if(a.num_dims!=1 || a.dim[0]!=1 || table.num_dims!=2 || table.dim[1]!=n
        || table.dim[0]!=(aux<0?-aux:aux) || table.stride[0]!=n)
      throw std::runtime_error("Gemma4 lookup original table/token shape");
  } else {
    if(a.num_dims!=2 || a.dim[0]!=1 || a.stride[0]!=a.dim[1])
      throw std::runtime_error("Gemma4 elementwise original input row");
    if(mode==8) {
      if(aux<0 || aux+n>a.dim[1]) throw std::runtime_error("Gemma4 slice bounds");
    } else if(a.dim[1]!=(mode==6?2*n:n)) {
      throw std::runtime_error("Gemma4 elementwise original input width");
    }
    if(mode==0 || mode==1) {
      auto const &b=ops[1]->dtensor;
      if(b.num_dims!=2 || b.dim[0]!=1 || b.dim[1]!=n || b.stride[0]!=n)
        throw std::runtime_error("Gemma4 binary original operand shape");
    }
    if(mode==9) {
      auto const &b=ops[1]->dtensor;
      if(b.num_dims!=1 || b.dim[0]!=1 || (aux!=0 && aux!=1))
        throw std::runtime_error("Gemma4 original scalar shape/dtype mode");
    }
  }
  mirage::transpiler::CodeKeeper code;code.inc_indent();
  code.e("kernel::gemma4_elementwise_task_impl<bfloat16, $, $, $>(",mode,n,aux);
  code.e(" task_desc->input_ptrs[0],");
  code.e(ni==2?" task_desc->input_ptrs[1],":" nullptr,");
  code.e(" task_desc->output_ptrs[0]);");
  return register_task_variant(TASK_GEMMA4_ELEMENTWISE,code.to_string());
}
