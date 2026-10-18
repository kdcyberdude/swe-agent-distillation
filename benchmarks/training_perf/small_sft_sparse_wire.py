"""Fixed sparse BF16 row packet with exact signed-zero storage.

Only storage is transformed. Callers must globally check the returned overflow
and decode guards before Adam; a false guard cannot qualify an update.
"""

CAPACITY = 64


class SparseRows:
    def __init__(self,torch,rows,width,device):
        if not 0 < rows <= 32768 or width <= 0:
            raise ValueError('Positive bounded row/feature geometry required')
        self.torch,self.rows,self.width = torch,rows,width
        self.mask_bytes = (rows*width+7)//8
        mask_storage = ((self.mask_bytes+7)//8)*8
        values_start = 16+CAPACITY*8+mask_storage
        self.packet = torch.empty((values_start+CAPACITY*width*2,),device=device,dtype=torch.uint8)
        self.header = self.packet[:16].view(torch.int64)
        self.indices = self.packet[16:16+CAPACITY*8].view(torch.int64)
        self.mask_storage = self.packet[16+CAPACITY*8:values_start]
        self.signs = self.mask_storage[:self.mask_bytes]
        self.values = self.packet[values_start:].view(torch.int16).reshape(1,CAPACITY,width)
        self.output = torch.empty((1,rows+1,width),device=device,dtype=torch.int16)
        self.shifts = torch.arange(8,device=device,dtype=torch.uint8)

    def encode(self,tensor,sequence):
        torch = self.torch
        if (tensor.shape != (1,self.rows,self.width) or tensor.dtype != torch.bfloat16
                or tensor.device != self.packet.device or tensor.stride(-1) != 1):
            raise ValueError('Same-device BF16 row tensor with contiguous features required')
        bits = tensor.detach().view(torch.int16)
        active = bits.bitwise_and(32767).ne(0).any(dim=-1).reshape(-1)
        torch.nonzero_static(active,size=CAPACITY,fill_value=-1,out=self.indices[:,None])
        torch.index_select(bits,1,self.indices.clamp_min(0),out=self.values)
        self.values.masked_fill_(self.indices.reshape(1,CAPACITY,1)<0,0)
        negative_zero = bits.eq(-32768).reshape(-1).to(torch.uint8)
        padding = self.mask_bytes*8-negative_zero.numel()
        if padding:
            negative_zero = torch.nn.functional.pad(negative_zero,(0,padding))
        packed = negative_zero.reshape(-1,8).bitwise_left_shift(self.shifts).sum(dim=-1).to(torch.uint8)
        self.signs.copy_(packed)
        self.mask_storage[self.mask_bytes:].zero_()
        self.header.fill_(sequence)
        return active.sum() <= CAPACITY

    def decode(self,sequence):
        torch = self.torch
        sign_bits = self.signs[:,None].bitwise_right_shift(self.shifts).bitwise_and(1).reshape(-1)
        self.output[:,:self.rows].copy_(sign_bits[:self.rows*self.width].to(torch.int16).reshape(1,self.rows,self.width)*(-32768))
        self.output[:,self.rows:].zero_()
        valid = (self.indices>=0)&(self.indices<self.rows)
        destinations = torch.where(valid,self.indices,self.rows)
        self.output.index_copy_(1,destinations,self.values)
        ordered = self.indices.sort().values
        unique = ((ordered[1:]!=ordered[:-1])|(ordered[1:]==-1)).all()
        guard = self.header.eq(sequence).all() & (valid|self.indices.eq(-1)).all() & unique
        # Borrowed workspace; the transport owner must consume/copy before reuse.
        return self.output[:,:self.rows].view(torch.bfloat16),guard
