from types import SimpleNamespace as S

from inference_31b_value_columns_pairs import PairColumnRouter


def test_selector_handles_only_one_or_two_complete_five_query_groups():
    calls=[];sentinel=object()
    class Kernel:
        def __init__(self,name):self.name=name
        def __getitem__(self,grid):
            def call(*args,**kwargs):calls.append((self.name,grid,args,kwargs));return sentinel
            return call
    router=PairColumnRouter(Kernel('native'),Kernel('columns'),4,'BF16')
    for sequences,queries,selected in ((1,5,True),(2,10,True),(2,8,False),(3,15,False)):
        q=S(shape=(queries,32,512),dtype='BF16')
        kwargs=dict(query_ptr=q,key_cache_ptr=q,value_cache_ptr=q,num_seqs=sequences,num_query_heads=32,
            num_queries_per_kv=8,BLOCK_M=16,BLOCK_Q=2,HEAD_SIZE=512,HEAD_SIZE_PADDED=512,
            SLIDING_WINDOW=0,KV_QUANT_MODE=0,IS_3D=False,USE_TD=False,USE_TD_QO=False,USE_FP8=False,Q_IS_FP8=False)
        grid=(queries//2+sequences,4)
        assert router[grid](**kwargs) is sentinel
        name,actual,args,parameters=calls[-1]
        assert name==('columns' if selected else 'native')
        assert actual==(grid+(4,) if selected else grid)
        assert all(parameters[k] is v for k,v in kwargs.items())
    assert router.selected==2 and router.fallback==2
