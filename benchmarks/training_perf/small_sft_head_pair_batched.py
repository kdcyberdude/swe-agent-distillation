"""Avoid eager unbatched-P2P serialization without changing any tensor math."""
from small_sft_head_pair import HeadPair as Original


class HeadPair(Original):
    def send(self,tensor):
        op=self.dist.P2POp(self.dist.isend,tensor,self.peer,self.group)
        return self.dist.batch_isend_irecv([op])[0]

    def receive(self,tensor):
        op=self.dist.P2POp(self.dist.irecv,tensor,self.peer,self.group)
        return self.dist.batch_isend_irecv([op])[0]
