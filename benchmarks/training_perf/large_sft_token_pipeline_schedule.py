"""Blocking six-stage, full-document token wave; no inter-document overlap.

Every rank finishes its document's reverse wave before reusing its activation
storage. Send/receive order is identical at every boundary, including unequal
natural tails. Gradients remain separate by document until the final routing.
"""
STAGES=((2,0,9),(0,9,20),(3,20,29),(1,29,41),(4,41,48),(5,48,60))
GPU_MLP=(8,16,18,19,28,39,40,46,57,58)


def tasks(stage,lengths):
    assert stage in range(6) and len(lengths)==6 and all(0<t<=32212 for t in lengths)
    result=[]
    for document,total in enumerate(lengths):
        result.append(dict(kind='begin',document=document,total=total))
        starts=list(range(0,total,1024))
        for start in starts:
            common=dict(document=document,start=start,end=min(total,start+1024))
            result.append(dict(kind='root' if stage==0 else 'recvF',**common))
            result.append(dict(kind='forward',**common))
            if stage<5:result.append(dict(kind='sendF',**common))
        if stage==5:result.append(dict(kind='head',document=document,total=total))
        result.append(dict(kind='begin_backward',document=document,total=total))
        for start in reversed(starts):
            common=dict(document=document,start=start,end=min(total,start+1024))
            result.append(dict(kind='head_gradient' if stage==5 else 'recvB',**common))
            result.append(dict(kind='backward',**common))
            if stage>0:result.append(dict(kind='sendB',**common))
        result.append(dict(kind='finish',document=document,total=total))
    return result
