"""Two unchanged frozen linear products with one strided-batched GEMM."""


def pair(torch,inputs,weights):
    if inputs.ndim != 3 or inputs.shape[0] != 1 or weights.ndim != 3 or weights.shape[0] != 2:
        raise ValueError('One document and two identically shaped frozen matrices required')
    flat = inputs.reshape(-1,inputs.shape[-1])
    result = torch.bmm(flat.unsqueeze(0).expand(2,-1,-1),weights.transpose(1,2))
    return result[0].unsqueeze(0),result[1].unsqueeze(0)
