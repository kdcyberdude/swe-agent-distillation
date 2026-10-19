"""Verify unchanged represented tensors before linking retained proof inputs."""
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def binding(torch,output,records,*,sha):
    from safetensors import safe_open
    from safetensors import torch as storage
    output=Path(output).resolve();original=storage.save_file;proof=[]
    def save(tensors,filename,*args,**kwargs):
        path=Path(filename)
        if path.parent.resolve()!=output or path.name not in records:return original(tensors,filename,*args,**kwargs)
        assert not args and not kwargs
        retained=records[path.name];source=Path(retained['path'])
        assert sha(source)==retained['sha256'] and not path.exists()
        with safe_open(str(source),framework='pt',device='cpu') as reader:
            exact=set(reader.keys())==set(tensors)
            for name,value in tensors.items():
                if name not in reader.keys():exact=False;continue
                old=reader.get_tensor(name)
                exact=exact and value.dtype==old.dtype and value.shape==old.shape
                if exact:exact=torch.equal(value.contiguous().view(torch.uint8),old.contiguous().view(torch.uint8))
        if not exact:
            failed=path.with_name('unexpected_'+path.name);original(tensors,str(failed))
            proof.append(dict(path=str(failed),sha256=sha(failed),unexpected_input=True))
            raise AssertionError('Represented input changed; actual failure tensors retained')
        path.symlink_to(source)
        proof.append(dict(path=str(path),retained=retained,all_words_checked=True,symlink=True))
    storage.save_file=save
    try:yield proof
    finally:
        assert storage.save_file is save
        storage.save_file=original
