// Insert into src/kernel/task_register.cc, inside mirage::runtime.
// Params:[mode,width,heads], modes0weightednorm/1weightlessnorm/2RoPE.
int TaskRegister::register_gemma4_primitive_task(
    threadblock::Graph const &bgraph, std::vector<int> const &params) {
  if (params.size() != 3) throw std::runtime_error("Gemma4 primitive params ABI");
  int mode=params[0], width=params[1], heads=params[2];
  int ni = mode == 0 ? 2 : (mode == 1 ? 1 : 3);
  if (mode < 0 || mode > 2 || width <= 0 || width % 128 || heads < 1)
    throw std::runtime_error("Gemma4 primitive shape/mode");
  if (mode == 2 && width != 256 && width != 512)
    throw std::runtime_error("Gemma4 RoPE head dimension");
  if (bgraph.operators.size() != size_t(ni+1))
    throw std::runtime_error("Gemma4 primitive arity");
  std::vector<tb::TBInputOp *> ops;
  for (auto const &op : bgraph.operators) {
    if (op->op_type != mirage::type::TB_INPUT_OP)
      throw std::runtime_error("Gemma4 primitive requires input descriptors");
    ops.push_back(static_cast<tb::TBInputOp *>(op));
  }
  auto const &x=ops[0]->output_tensors[0];
  auto const &y=ops[ni]->output_tensors[0];
  if (x.num_dims != 2 || y.num_dims != 2 || x.dim[0] != 1 || y.dim[0] != 1
      || x.dim[1] != heads*width || y.dim[1] != heads*width)
    throw std::runtime_error("Gemma4 primitive requires one contiguous task row");
  if (mode != 2 && heads != 1)
    throw std::runtime_error("Gemma4 norm requires one head per task");
  for (int i=0;i<=ni;i++) {
    auto const &d=ops[i]->dtensor;
    bool position = mode==2 && i==2;
    if (d.data_type != (position ? type::DT_INT64 : type::DT_BFLOAT16))
      throw std::runtime_error("Gemma4 primitive original dtype required");
    if (d.stride[d.num_dims-1] != 1)
      throw std::runtime_error("Gemma4 primitive contiguous innermost stride required");
  }
  if (mode==0 && (ops[1]->dtensor.num_dims!=1 || ops[1]->dtensor.dim[0]!=width))
    throw std::runtime_error("Gemma4 norm learned-weight shape");
  if (mode==2) {
    auto const &cache=ops[1]->dtensor;
    auto const &pos=ops[2]->dtensor;
    if (cache.num_dims!=2 || cache.dim[0]<32768 || cache.dim[1]!=width || cache.stride[0]!=width
        || pos.num_dims!=1 || pos.dim[0]!=1)
      throw std::runtime_error("Gemma4 RoPE cache/position shape");
    auto const &di=ops[0]->dtensor;
    auto const &dout=ops[ni]->dtensor;
    if ((di.base_guid ? di.base_guid : di.guid) == (dout.base_guid ? dout.base_guid : dout.guid))
      throw std::runtime_error("Gemma4 RoPE input/output storage must be disjoint");
  }
  mirage::transpiler::CodeKeeper code;
  code.inc_indent();
  if (mode < 2) {
    code.e("kernel::gemma4_rmsnorm_task_impl<bfloat16, $, $>(",width,mode==0 ? "true" : "false");
    code.e(" task_desc->input_ptrs[0],");
    code.e(mode==0 ? " task_desc->input_ptrs[1]," : " nullptr,");
    code.e(" task_desc->output_ptrs[0]);");
    return register_task_variant(TASK_GEMMA4_RMSNORM,code.to_string());
  }
  code.e("kernel::gemma4_rope_task_impl<bfloat16, $, $>(",heads,width);
  code.e(" task_desc->input_ptrs[0], task_desc->input_ptrs[1],");
  code.e(" task_desc->input_ptrs[2], task_desc->output_ptrs[0]);");
  return register_task_variant(TASK_GEMMA4_ROPE,code.to_string());
}
