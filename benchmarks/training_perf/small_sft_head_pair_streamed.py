"""Release each partial gradient after its unchanged native head concatenation."""
import textwrap

import small_sft_head_pair_backward as parent


before = '''            result=tuple(t.cat((a.transpose(1,2),b.transpose(1,2)),1).transpose(1,2)
                         for a,b in zip(local,remote.unbind(0)))'''
after = '''            parts=list(local)
            del local
            result=[]
            for index in range(3):
                a=parts.pop(0)
                result.append(t.cat((a.transpose(1,2),remote[index].transpose(1,2)),1).transpose(1,2))
                del a
            result=tuple(result)'''
assert parent.source.count(before) == 1
source = parent.source.replace(before,after,1)
assert source.replace(after,before,1) == parent.source
scope = {}
exec(compile(textwrap.dedent(source),__file__+':source-gradient-release','exec'),scope)
source_backward = scope['backward']


class HeadPair(parent.HeadPair):
    def backward(self,g,q,k,v,y,lse):
        if self.source:return source_backward(self,g,q,k,v,y,lse)
        return super().backward(g,q,k,v,y,lse)
