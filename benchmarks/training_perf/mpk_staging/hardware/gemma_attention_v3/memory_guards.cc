// All byte ranges are relative to actual DTensor root storage, never GUID-only.
struct Gemma4Span { type::GuidType root; uint64_t begin,end; };
static Gemma4Span gemma4_span(kn::DTensor const& x) {
  auto require=[](bool ok){ if(!ok) throw std::runtime_error("Gemma4 tensor memory span rejected"); };
  require(x.num_dims>=1 && x.num_dims<=mirage::config::MAX_TENSOR_DIMS);
  require(x.view_offset>=0 && (x.base_guid!=0 || x.view_offset==0));
  auto const root=x.resolve_base_guid();require(root>0);
  uint64_t const limit=uint64_t(INT64_MAX);
  uint64_t const bytes=type::get_datatype_size(x.data_type);
  require(bytes>0 && uint64_t(x.view_offset)%bytes==0);
  uint64_t elements=1;
  for(int i=0;i<x.num_dims;++i) {
    require(x.dim[i]>0 && x.stride[i]>0);
    uint64_t n=uint64_t(x.dim[i]-1),stride=uint64_t(x.stride[i]);
    require(n==0 || stride<=(limit-elements)/n);
    elements+=n*stride;
  }
  require(elements<=limit/bytes);
  uint64_t const span=elements*bytes,begin=uint64_t(x.view_offset);
  require(begin<=limit-span);
  return {root,begin,begin+span};
}
static void gemma4_disjoint(kn::DTensor const& a,kn::DTensor const& b) {
  auto const x=gemma4_span(a),y=gemma4_span(b);
  if(x.root==y.root && x.begin<y.end && y.begin<x.end)
    throw std::runtime_error("Gemma4 overlapping tensor views rejected");
}
