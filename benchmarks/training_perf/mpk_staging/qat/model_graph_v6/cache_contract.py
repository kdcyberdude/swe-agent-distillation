"""Logical cache interval for original31B, independent of physical/paged allocation."""
def interval(config,layer,position):
    c=config['text_config']
    if type(position)is not int or not 0<=position<32768 or not 0<=layer<60:raise ValueError('Original32K layer/position required')
    full=c['layer_types'][layer]=='full_attention'
    start=0 if full else max(0,position-c['sliding_window']+1)
    return dict(owner=layer,start=start,stop=position+1,head_dim=512 if full else 256,KV_heads=4 if full else 16)
