"""Original checkpoint address contract; no payload/model loads."""
def addresses(N,K,n,k):
    if N%64 or K%128 or not 0<=n<N or not 0<=k<K:raise ValueError('Original projection bounds')
    return dict(packed_I32_byte_offset=4*(n*(K//8)+k//8),nibble=k%8,original_BF16_scale_byte_offset=2*(n*(K//32)+k//32),activation_BF16_byte_offset=2*k)
def require_header(header,prefix,N,K):
    if header[prefix+'.weight_packed']['shape']!=[N,K//8] or header[prefix+'.weight_packed']['dtype']!='I32' or header[prefix+'.weight_scale']['shape']!=[N,K//32] or header[prefix+'.weight_scale']['dtype']!='BF16':raise ValueError('Original header representation changed')

def marlin_word_nibble(N,K,n,k):
    """Pinned gptq_marlin_repack.cu original BF16/int4 tile16Kx64N mapping."""
    if N%64 or K%16 or not 0<=n<N or not 0<=k<K:raise ValueError('Native repack tile bounds')
    nl,kl=n%64,k%16;warp=nl//16;column=nl%8;pair=(kl%8)//2
    lane=column*4+pair
    within=(0 if kl<8 else 2)+(kl%2)+(4 if nl%16>=8 else 0)
    pack=(0,2,4,6,1,3,5,7);nibble=pack.index(within)
    word=((k//16)*(N//64)+n//64)*128+lane*4+warp
    return word,nibble
