"""Restricted stdlib torch.save ZIP metadata/payload reader; never imports Torch."""
from collections import OrderedDict
from dataclasses import dataclass
import io,math,pickle,zipfile
@dataclass(frozen=True)
class DType:
 name:str
 size:int
@dataclass(frozen=True)
class Storage:
 key:str
 dtype:DType
 count:int
@dataclass(frozen=True)
class Tensor:
 storage:Storage
 offset:int
 shape:tuple
 stride:tuple
 dtype:DType
DTYPES={'BFloat16Storage':DType('torch.bfloat16',2),'HalfStorage':DType('torch.float16',2),'FloatStorage':DType('torch.float32',4),'DoubleStorage':DType('torch.float64',8),'LongStorage':DType('torch.int64',8),'IntStorage':DType('torch.int32',4),'ByteStorage':DType('torch.uint8',1),'UntypedStorage':DType('torch.uint8',1),'float8_e4m3fn':DType('torch.float8_e4m3fn',1),'bfloat16':DType('torch.bfloat16',2),'float32':DType('torch.float32',4)}
def rebuild_v2(storage,offset,shape,stride,*unused):return Tensor(storage,offset,tuple(shape),tuple(stride),storage.dtype)
def rebuild_v3(storage,offset,shape,stride,requires_grad,hooks,dtype,*unused):return Tensor(storage,offset,tuple(shape),tuple(stride),dtype)
class Restricted(pickle.Unpickler):
 def find_class(self,module,name):
  if module=='collections' and name=='OrderedDict':return OrderedDict
  if module=='torch._utils' and name in ('_rebuild_tensor_v2','_rebuild_tensor_v3'):return {'_rebuild_tensor_v2':rebuild_v2,'_rebuild_tensor_v3':rebuild_v3}[name]
  if module in ('torch','torch.storage') and name in DTYPES:return DTYPES[name]
  raise ValueError('Unsupported/unsafe serialized global: '+module+'.'+name)
 def persistent_load(self,identifier):
  if len(identifier)!=5 or identifier[0]!='storage' or not isinstance(identifier[1],DType) or not str(identifier[3]).startswith('cpu'):raise ValueError('Require original saved CPU storage metadata')
  return Storage(str(identifier[2]),identifier[1],identifier[4])
def read(path):
 with zipfile.ZipFile(path) as archive:
  names=archive.namelist()
  if len(names)!=len(set(names)) or any(info.file_size>128*1024*1024 for info in archive.infolist()) or sum(info.file_size for info in archive.infolist())>256*1024*1024:raise ValueError('Duplicate/excess native ZIP payload; bounded CPU reader')
  metadata=[n for n in names if n.endswith('/data.pkl')]
  if len(metadata)!=1:raise ValueError('Require one native torch.save ZIP dictionary')
  prefix=metadata[0][:-len('data.pkl')]
  if archive.read(prefix+'byteorder')!=b'little':raise ValueError('Require original little-endian payload')
  raw=archive.read(metadata[0])
  if len(raw)>4*1024*1024:raise ValueError('Excess tensor metadata')
  tensors=Restricted(io.BytesIO(raw)).load()
  if not isinstance(tensors,dict) or any(not isinstance(t,Tensor) for t in tensors.values()):raise ValueError('Require plain named tensor snapshot')
  result={}
  for name,tensor in tensors.items():
   if any(type(n)is not int or n<1 for n in tensor.shape) or len(tensor.shape)!=len(tensor.stride):raise ValueError('Invalid tensor shape/stride metadata')
   stride=[];product=1
   for n in reversed(tensor.shape):stride.insert(0,product);product*=n
   if tuple(stride)!=tensor.stride:raise ValueError('Noncontiguous native snapshot requires explicit audited stride decoder')
   storage=archive.read(prefix+'data/'+tensor.storage.key)
   if len(storage)!=tensor.storage.count*tensor.storage.dtype.size:raise ValueError('Saved storage byte capacity mismatch')
   start=tensor.offset*tensor.dtype.size;end=start+product*tensor.dtype.size
   if start<0 or end>len(storage):raise ValueError('Tensor exceeds real storage bytes')
   result[name]={'shape':list(tensor.shape),'stride':list(tensor.stride),'dtype':tensor.dtype.name,'payload':storage[start:end]}
  return result
