// Native ced6857afa0e B1/group32/BF16 dispatch and stripe accounting.
static std::vector<int> qat128_native_plan(std::vector<int> const& p) {
  auto require=[](bool ok){if(!ok)throw std::runtime_error("Original native128 projection plan");};
  require(p.size()==8);int n=p[0],k=p[1],sms=p[2],smem=p[3],cta=p[4];
  require(n>=64 && n<=65536 && n%64==0 && (k==5376 || k==21504) && sms>=1 && sms<=512 && smem>=512 && smem<=101376 && cta>=0 && cta<sms);
  auto ceildiv=[](int a,int b){return(a+b-1)/b;};
  auto cache=[&](int tk,int tn){int b=4*tk*tn/8*4,red=16*(tn+8)*2;return std::max(std::max(b,red),std::min(b,red)+tn*2)+4*16*tk*2+4*ceildiv(tk,32)*tn*2;};
  int tk=0,tn=0,threads=0;
  for(auto const& config:std::vector<std::vector<int>>{{128,128,256},{64,128,128},{128,64,128}}) {
    if(k%config[0]==0 && n%config[1]==0 && cache(config[0],config[1])<=smem-512) {tk=config[0];tn=config[1];threads=config[2];break;}
  }
  require(threads!=0);
  if(n/tn*4<=sms && cache(128,64)<=smem){tk=128;tn=64;threads=128;}
  require(threads==128 && p[5]==tn && p[6]==tk);
  int kt=k/tk,nt=n/tn,part2=nt,part1=0;
  if(nt>sms){part2=nt%sms;if(part2*3<=sms)part2+=sms;part1=(nt-part2)/sms;}
  int iters=ceildiv(kt*part2,sms);std::vector<int> chunks;
  for(int repeat=0;repeat<part1;++repeat){chunks.push_back(cta+repeat*sms);chunks.push_back(0);}
  int begin=iters*cta,end=std::min(iters*(cta+1),kt*part2);
  while(begin<end){int col=begin/kt,row=begin%kt,length=std::min(end-begin,kt-row);
    int first=iters*ceildiv(kt*col,iters),off=first-kt*col,count=ceildiv(kt-off,iters)+(off>0?1:0),delta=iters*cta-first;
    int index=(delta<0 || (off==0 && delta==0))?count-1:count-1-delta/iters-(off>0?1:0);
    chunks.push_back(nt-part2+col);chunks.push_back(index);begin+=length;
  }
  require(chunks.size()/2>=1 && chunks.size()/2<=3 && p[7]==int(chunks.size()/2));return chunks;
}
static std::vector<tb::TBInputOp*> qat128_inputs(threadblock::Graph const& g,int count) {
  auto require=[](bool ok){if(!ok)throw std::runtime_error("Original native128 graph ABI");};
  require(g.grid_dim.x==1 && g.grid_dim.y==1 && g.grid_dim.z==1 && g.block_dim.x==128 && g.block_dim.y==1 && g.block_dim.z==1 && g.forloop_range==1 && int(g.operators.size())==count);
  std::vector<tb::TBInputOp*> result;
  for(auto const& op:g.operators){require(op->op_type==type::TB_INPUT_OP);auto* i=static_cast<tb::TBInputOp*>(op);require(i->output_tensors.size()==1 && i->input_map.x==-1 && i->input_map.y==-1 && i->input_map.z==-1 && i->forloop_dim==-1);require(i->output_tensors[0].num_dims==i->dtensor.num_dims);
    for(int d=0;d<i->dtensor.num_dims;++d)require(i->output_tensors[0].dim[d]==i->dtensor.dim[d]);
    gemma4_span(i->dtensor);require(i->dtensor.view_offset%16==0);result.push_back(i);}
  return result;
}
int TaskRegister::register_gemma31b_native_CTA_task(threadblock::Graph const& g,std::vector<int> const& p) {
  auto chunks=qat128_native_plan(p);int n=p[0],k=p[1],tn=p[5],tk=p[6],outputs=p[7];
  auto ops=qat128_inputs(g,4+outputs);auto require=[](bool ok){if(!ok)throw std::runtime_error("Original native128 operand ABI");};
  int rows[]={1,k/16,k/32,1},cols[]={k,n*2,n,n};
  for(int i=0;i<4+outputs;++i){auto const& d=ops[i]->dtensor;
    require(d.num_dims==2 && d.dim[0]==(i<4?rows[i]:1) && d.dim[1]==(i<4?cols[i]:16*tn) && d.stride[1]==1 && d.stride[0]==d.dim[1]);
    require(d.data_type==(i==1?type::DT_INT32:(i<4?type::DT_BFLOAT16:type::DT_FLOAT32)));
  }
  for(int i=4;i<4+outputs;++i)for(int j=0;j<i;++j)gemma4_disjoint(ops[i]->dtensor,ops[j]->dtensor);
  mirage::transpiler::CodeKeeper code;code.e("int4* original_rows[] = {");
  for(int i=0;i<outputs;++i)code.e("static_cast<int4*>(task_desc->output_ptrs["+std::to_string(i)+"]),");code.e("};");
  code.e("marlin::original_CTA_rows_v11<marlin::QAT_BF16_V11,marlin::QAT_U4B8_V11,marlin::QAT_BF16_V11,marlin::QAT_BF16_V11,128,1,"+std::to_string(tn/16)+","+std::to_string(tk/16)+",true,4,2,false>(");
  code.e("static_cast<int4 const*>(task_desc->input_ptrs[0]),static_cast<int4 const*>(task_desc->input_ptrs[1]),static_cast<int4*>(task_desc->input_ptrs[3]),nullptr,nullptr,nullptr,static_cast<int4 const*>(task_desc->input_ptrs[2]),nullptr,nullptr,1,"+std::to_string(n)+","+std::to_string(k)+","+std::to_string(k)+",nullptr,false,false,true,"+std::to_string(p[3])+","+std::to_string(p[4])+","+std::to_string(p[2])+",original_rows,"+std::to_string(outputs)+");");
  return register_task_variant(TASK_GEMMA31B_NATIVE_CTA_PARTIALS,code.to_string());
}
int TaskRegister::register_gemma31b_native_BF16_epilogue_task(threadblock::Graph const& g,std::vector<int> const& p) {
  auto require=[](bool ok){if(!ok)throw std::runtime_error("Original native BF16 epilogue ABI");};require(p.size()==1 && (p[0]==64 || p[0]==128));int n=p[0];auto ops=qat128_inputs(g,2);
  auto const& a=ops[0]->dtensor;auto const& b=ops[1]->dtensor;
  require(a.num_dims==2 && a.dim[0]==1 && a.dim[1]==16*n && a.stride[0]==16*n && a.stride[1]==1 && a.data_type==type::DT_FLOAT32);
  require(b.num_dims==2 && b.dim[0]==1 && b.dim[1]==n && b.stride[0]>=n && b.stride[0]<=65536 && b.stride[0]%n==0 && b.stride[1]==1 && b.data_type==type::DT_BFLOAT16);gemma4_disjoint(a,b);
  mirage::transpiler::CodeKeeper code;code.e("marlin::original_BF16_epilogue_v11<"+std::to_string(n)+">(static_cast<float const*>(task_desc->input_ptrs[0]),static_cast<int4*>(task_desc->output_ptrs[0]),"+std::to_string(b.stride[0])+",0);");
  return register_task_variant(TASK_GEMMA31B_NATIVE_BF16_EPILOGUE,code.to_string());
}
