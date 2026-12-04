"""Diagnostic local gradients before DDP Node post-hooks, plus decoder boundaries."""
import hashlib
import json


class Capture:
    def __init__(self, torch, *, rank, output):
        self.torch, self.rank, self.output = torch, rank, output
        self.update = None
        self.handles, self.local, self.samples, self.records = [], {}, {}, {}
        self.layers_seen = set()

    def set_update(self, update):
        if update not in (0,1):
            raise ValueError('Exactly warmup and one reset measured update')
        self.update = update

    def record(self, name, value, *, sample=False):
        if name in self.records:
            raise ValueError('One immutable diagnostic value required: '+name)
        cpu = value.detach().cpu().contiguous().clone()
        if not self.torch.isfinite(cpu).all():
            raise ValueError('Nonfinite diagnostic value: '+name)
        self.records[name] = dict(shape=list(cpu.shape), dtype=str(cpu.dtype),
            sha256=hashlib.sha256(cpu.reshape(-1).view(self.torch.uint8).numpy().tobytes()).hexdigest())
        if sample and self.rank == 2:
            if cpu.ndim != 3 or cpu.shape[0] != 1 or cpu.shape[-1] not in (256,1536):
                raise ValueError('Original decoder BTD boundary required')
            indices = self.torch.linspace(0,cpu.shape[1]-1,min(512,cpu.shape[1])).long()
            self.samples[name] = cpu.index_select(1,indices)
            self.records[name]['sampled_token_indices'] = indices.tolist()
        return cpu

    def attach(self, parameters, names):
        if len(parameters) != 100 or len(names) != 100 or len(set(names)) != 100:
            raise ValueError('All100 original named adapters required')
        for index, (parameter, name) in enumerate(zip(parameters,names)):
            def capture(value, index=index, name=name):
                if value.grad is None:
                    raise ValueError('Actual accumulated local gradient required')
                key = f'update{self.update}.parameter_{index}'
                cpu = self.record(key,value.grad)
                self.records[key]['parameter_name'] = name
                self.local[key] = cpu
                # Returning None preserves .grad and all original DDP Node hooks.
            self.handles.append(parameter.register_post_accumulate_grad_hook(capture))

    def attach_decoder(self, policy):
        unwrapped = policy.module if hasattr(policy,'module') else policy
        layers = unwrapped.text_model.layers
        if len(layers) != 35:
            raise ValueError('Original35decoder layers required')
        def observed(name, tensor):
            self.record(name,tensor,sample=True)
            if tensor.requires_grad:
                def gradient(value):
                    self.record(name+'.gradient',value,sample=True)
                    return None
                self.handles.append(tensor.register_hook(gradient))
        for index, layer in enumerate(layers):
            def before(module, inputs, index=index):
                if self.update != 1 or ('input',index) in self.layers_seen:
                    return None
                self.layers_seen.add(('input',index))
                if not inputs or not self.torch.is_tensor(inputs[0]):
                    raise ValueError('Actual decoder input required')
                observed(f'layer{index}.input',inputs[0])
                if len(inputs)>1 and self.torch.is_tensor(inputs[1]):
                    observed(f'layer{index}.PLE',inputs[1])
                return None
            def after(module, inputs, output, index=index):
                if self.update != 1 or ('output',index) in self.layers_seen:
                    return None
                self.layers_seen.add(('output',index))
                if not self.torch.is_tensor(output):
                    raise ValueError('Actual decoder output required')
                observed(f'layer{index}.output',output)
                return None
            self.handles.extend((layer.register_forward_pre_hook(before),layer.register_forward_hook(after)))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        from safetensors.torch import save_file
        self.output.mkdir(parents=True,exist_ok=True)
        if self.local:
            save_file(self.local,str(self.output/f'rank{self.rank}.local-gradients.safetensors'))
        if self.samples:
            save_file(self.samples,str(self.output/f'rank{self.rank}.decoder-samples.safetensors'))
        complete = len(self.local) == 200 and len(self.layers_seen) == 70
        (self.output/f'rank{self.rank}.local-capture.json').write_text(json.dumps(dict(
            complete=complete, rank=self.rank, records=self.records, local_gradients=len(self.local),
            decoder_forward_boundaries=len(self.layers_seen), hooks_removed=True,
            scope='Diagnostic only. Tensor post-accumulate hooks copy .grad before original DDP AccumulateGrad Node post-hooks; no comm hook/no replacement gradient. Full CPU hashes on all6ranks,512-row decoder samples only on rank2. CPU copies add synchronization; no performance evidence.'),indent=2)+'\n')
