"""Bounded streaming of original complete frames; never proves executed fsync."""
import ast
import copy
from pathlib import Path
import struct
import grpo31_ACTING_observer_profile_action_journal_resume_20261009 as codec

tree=ast.parse(Path(codec.__file__).read_text())
original=next(item for item in tree.body if isinstance(item,ast.FunctionDef) and item.name=='recover')
node=copy.deepcopy(original);node.name='_recover_packet'
node.args.args.extend([ast.arg(arg='initial_sequence'),ast.arg(arg='initial_previous')])
previous=[]
for item in ast.walk(node):
    if isinstance(item,ast.Assign) and ast.unparse(item)=='previous = ZERO':
        previous.append(item);item.value=ast.Name(id='initial_previous',ctx=ast.Load())


class Sequence(ast.NodeTransformer):
    def __init__(self):self.replaced=[]
    def visit_Call(self,item):
        if ast.unparse(item)=='len(actions)':
            self.replaced.append(item)
            return ast.BinOp(left=ast.Name(id='initial_sequence',ctx=ast.Load()),op=ast.Add(),right=item)
        return self.generic_visit(item)


transform=Sequence();node=transform.visit(node)
codec.require(len(previous)==1 and len(transform.replaced)==2,'Only original packet sequence/chain seeds routed')
routed=copy.deepcopy(node)


class Undo(ast.NodeTransformer):
    def visit_BinOp(self,item):
        if ast.unparse(item)=='initial_sequence + len(actions)':return item.right
        return self.generic_visit(item)


node=Undo().visit(node);node.name=original.name;node.args.args=node.args.args[:-2]
for item in ast.walk(node):
    if isinstance(item,ast.Assign) and ast.unparse(item)=='previous = initial_previous':item.value=ast.Name(id='ZERO',ctx=ast.Load())
codec.require(ast.dump(node,include_attributes=False)==ast.dump(original,include_attributes=False),
    'Original entire checksum/source/sequence/record parser inverse exact')
namespace=dict(codec.__dict__)
exec(compile(ast.fix_missing_locations(ast.Module(body=[routed],type_ignores=[])),__file__,'exec'),namespace)
_recover_packet=namespace['_recover_packet']


def iter_journal(path,binding,max_bytes,max_frames):
    """Yield (action,row) or the first (failure,typed retained tail)."""
    codec.require(type(max_bytes) is int and max_bytes>0 and type(max_frames) is int and 0<max_frames<=16384,
        'Explicit original-output and reviewed finite request-byte limits')
    path=Path(path);codec.require(path.is_file() and not path.is_symlink(),'Exact retained journal file')
    offset=0;sequence=0;previous=codec.ZERO
    with path.open('rb') as stream:
        while True:
            head=stream.read(len(codec.MAGIC)+8)
            if not head:return
            if len(head)<len(codec.MAGIC)+8:
                yield 'failure',dict(kind='incomplete_frame_header',offset=offset,bytes=len(head));return
            if head[:len(codec.MAGIC)]!=codec.MAGIC:
                yield 'failure',dict(kind='invalid_frame_magic',offset=offset);return
            header_bytes,payload_bytes=struct.unpack('>II',head[len(codec.MAGIC):])
            if not (0<header_bytes<=codec.MAX_HEADER and 0<payload_bytes<=codec.MAX_PAYLOAD):
                yield 'failure',dict(kind='invalid_frame_length',offset=offset);return
            size=len(head)+header_bytes+payload_bytes+32+len(codec.COMMIT)
            if offset+size>max_bytes or sequence>=max_frames:
                yield 'failure',dict(kind='reviewed_request_quota_exceeded',offset=offset,required_bytes=size,sequence=sequence);return
            body=stream.read(size-len(head));packet=head+body
            if len(packet)!=size:
                yield 'failure',dict(kind='incomplete_frame_body',offset=offset,bytes=len(packet),required_bytes=size);return
            actions,tail=_recover_packet(packet,binding,sequence,previous)
            if tail is not None:
                yield 'failure',dict(tail,offset=offset+tail['offset']);return
            codec.require(len(actions)==1 and actions[0]['sequence']==sequence,'One original complete validated packet')
            row=actions[0];yield 'action',row
            previous=row['frame_sha256'];sequence+=1;offset+=size
