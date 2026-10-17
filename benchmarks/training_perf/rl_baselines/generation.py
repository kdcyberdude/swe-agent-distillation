"""Count actual response tokens, excluding padding after native generation EOS."""


def lengths(torch,tokens,prompt_columns,eos_ids):
    if isinstance(eos_ids,int):eos_ids=[eos_ids]
    result=[]
    for row in tokens[:,prompt_columns:]:
        terminal=torch.zeros_like(row,dtype=torch.bool)
        for eos in eos_ids or []:terminal|=row==eos
        positions=torch.nonzero(terminal,as_tuple=False)
        result.append(int(positions[0,0])+1 if len(positions) else row.numel())
    return result
