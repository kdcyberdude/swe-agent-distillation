"""Route per-document BF16 gradients back to the original six data ranks.

Each parameter has one physical stage owner. Store six separate document
gradient rows on that owner, then all-to-all bytes once after all backward
tasks. The original rank d receives document d and can call the original
mean_allreduce unchanged. No cross-document BF16 sum or extra division.
"""


def layout(rows,owner_by_layer):
    assert len(owner_by_layer)==60 and set(owner_by_layer)==set(range(6))
    sizes=[0]*6;entries=[]
    for name,parameter,layer in rows:
        owner=owner_by_layer[layer]
        entries.append(dict(name=name,shape=tuple(parameter.shape),owner=owner,
            elements=parameter.numel(),offset=sizes[owner]))
        sizes[owner]+=parameter.numel()
    assert entries and min(sizes)>0 and len({entry['name'] for entry in entries})==len(entries)
    base=[];offset=0
    for size in sizes:base.append(offset);offset+=size
    return dict(entries=entries,elements_by_owner=sizes,owner_bases=base,total_elements=offset)


def document_slots(send,description,rank,document):
    assert 0<=rank<6 and 0<=document<6
    assert tuple(send.shape)==(6,description['elements_by_owner'][rank])
    return {entry['name']:send[document].narrow(0,entry['offset'],entry['elements']).view(entry['shape'])
        for entry in description['entries'] if entry['owner']==rank}


def route(torch,dist,send,description):
    rank=dist.get_rank();assert dist.get_world_size()==6 and send.dtype==torch.bfloat16
    assert send.is_contiguous() and tuple(send.shape)==(6,description['elements_by_owner'][rank])
    received=torch.empty(description['total_elements'],device=send.device,dtype=send.dtype)
    dist.all_to_all_single(received,send.reshape(-1),
        output_split_sizes=description['elements_by_owner'],
        input_split_sizes=[description['elements_by_owner'][rank]]*6)
    return received


def assign(rows,received,description):
    assert received.ndim==1 and received.numel()==description['total_elements']
    assert [name for name,_,_ in rows]==[entry['name'] for entry in description['entries']]
    for (name,parameter,_),entry in zip(rows,description['entries']):
        assert parameter.dtype==received.dtype and parameter.device==received.device
        assert tuple(parameter.shape)==entry['shape']
        offset=description['owner_bases'][entry['owner']]+entry['offset']
        parameter.grad=received.narrow(0,offset,entry['elements']).view(entry['shape'])
