"""Forward/backward wire-only groups, one CTA per communicator.

Keep the admitted wire program, buffers and individual request ownership.
The original world group remains the owner of gradient routing and AVG.
"""
from datetime import timedelta
import os

try:
    from . import large_sft_overlap_wire_runtime as parent
except ImportError:
    import large_sft_overlap_wire_runtime as parent


class Directions:
    def __init__(self,dist,gpus,stage):
        assert sorted(gpus)==list(range(6)) and stage in range(6)
        assert dist.get_rank()==gpus[stage] and dist.get_world_size()==6
        for name in ('NCCL_MIN_CTAS','NCCL_MAX_CTAS','NCCL_MIN_NCHANNELS','NCCL_MAX_NCHANNELS',
            'NCCL_MIN_P2P_NCHANNELS','NCCL_MAX_P2P_NCHANNELS'):
            assert name not in os.environ,'Global channel override would invalidate isolated wire options'
        self.dist,self.gpus,self.stage=dist,list(gpus),stage
        self.world=dist.group.WORLD;self.groups={};self.closed=False
        self.proof=dict(group_order=['F','B'],min_ctas=1,max_ctas=1,wire_groups=2,
            original_world_group_preserved=True,wire_groups_closed=False)
        for phase in ('F','B'):
            options=dist.ProcessGroupNCCL.Options();options.config.min_ctas=options.config.max_ctas=1
            self.groups[phase]=dist.new_group(ranks=list(range(6)),backend='nccl',timeout=timedelta(seconds=90),
                pg_options=options,group_desc='large_sft_wire_'+phase+'_one_CTA')
        assert self.groups['F'] is not self.groups['B'] and all(group is not self.world for group in self.groups.values())
        assert dist.group.WORLD is self.world

    def get_rank(self):return self.dist.get_rank()
    def get_world_size(self):return self.dist.get_world_size()

    def phase(self,peer,kind):
        assert not self.closed and kind in ('send','recv') and peer in self.gpus
        direction=self.gpus.index(peer)-self.stage;assert direction in (-1,1),'Only adjacent stages own a wire'
        return 'F' if direction==(1 if kind=='send' else -1) else 'B'

    def isend(self,value,dst):
        return self.dist.isend(value,dst=dst,group=self.groups[self.phase(dst,'send')])

    def irecv(self,value,src):
        return self.dist.irecv(value,src=src,group=self.groups[self.phase(src,'recv')])

    def close(self):
        assert not self.closed and self.dist.group.WORLD is self.world
        for phase in ('B','F'):self.dist.destroy_process_group(self.groups[phase])
        assert self.dist.group.WORLD is self.world and self.get_world_size()==6
        self.closed=True;self.proof['wire_groups_closed']=True


class Runtime(parent.Runtime):
    def __init__(self,torch,dist,compiled,stage):
        super().__init__(torch,dist,compiled,stage)
        self.dist=Directions(dist,compiled['gpus'],stage)

    def message(self,row,kind):
        wire=super().message(row,kind)
        assert wire['phase']==self.dist.phase(row['peer'],kind),'Wire phase differs from directional group'
        return wire

    def close(self):
        assert self.passes>0 and not self.inputs and not self.ready_outputs and not self.pending_sends
        self.torch.cuda.synchronize(self.device)
        self.dist.close();return self.dist.proof
