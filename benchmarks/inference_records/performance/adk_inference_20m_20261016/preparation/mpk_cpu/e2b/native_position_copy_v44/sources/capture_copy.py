"""Copy actual native BF16 boundaries only at useful original decode positions."""
import triton
import triton.language as tl


@triton.jit
def copy_kernel(source, destination, count, epoch_out, position_out, positions,
                armed_epoch, N:tl.constexpr, BLOCK:tl.constexpr):
    position=tl.load(positions)
    epoch=tl.load(armed_epoch)
    if (epoch==1) & (position>=112) & (position<=445):
        offsets=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
        value=tl.load(source+offsets,offsets<N,other=0)
        tl.store(destination+offsets,value,offsets<N)
        if tl.program_id(0)==0:
            tl.store(count,tl.load(count)+1)
            tl.store(epoch_out,epoch)
            tl.store(position_out,position)


def copy_boundary(source,row,positions,epoch):
    n=source.numel()
    copy_kernel[((n+255)//256,)](source,row['value'],row['count'],row['epoch'],
        row['position'],positions,epoch,N=n,BLOCK=256,num_warps=4)
