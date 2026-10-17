"""Original native control, bounded head observation and completed KV export."""
from native_export import E2BNativePrefillExport


class FullStepExport(E2BNativePrefillExport):
    def e2b_head_arm(self):
        if getattr(self, '_head_model', None) is not None:
            raise ValueError('Native head observer already armed')
        model = self.get_model().language_model
        original = model.compute_logits
        self._head_values = []
        def observe(*args, **kwargs):
            result = original(*args, **kwargs)
            if len(self._head_values) >= 2:
                raise ValueError('Only two native head observations admitted')
            self._head_values.append(result.detach().clone())
            return result
        self._head_model = model
        self._head_original = original
        model.compute_logits = observe
        return dict(armed=True, maximum_calls=2)

    def e2b_head_take(self):
        try:
            if len(self._head_values) != 2:
                raise ValueError('Both native cap2 logits required')
            import torch
            torch.cuda.synchronize()
            return dict(logits=[value.cpu() for value in self._head_values],
                suppressed_token_ids=tuple(self.get_model()._suppress_token_ids or ()))
        finally:
            model = getattr(self, '_head_model', None)
            if model is not None:
                model.compute_logits = self._head_original
            self._head_model = None
            self._head_values = []

    def e2b_export_take(self):
        raw = super().e2b_export_take()
        import torch
        raw['suppressed_token_ids'] = tuple(self.get_model()._suppress_token_ids or ())
        checks = {}
        for i in range(15):
            source = self.get_model().language_model.model.layers[i].self_attn.attn.kv_cache
            cache = raw['symbols'][f'cache.{i}']
            start, stop, d = cache['valid_start'], cache['valid_stop'], cache['head_dim']
            pages = torch.tensor(cache['block_table_pages'], dtype=torch.int64, device=source.device)
            offsets = torch.arange(start, stop, dtype=torch.int64, device=source.device) % source.shape[2]
            k, v = cache['k'][start:stop], cache['v'][start:stop]
            k_equal = torch.equal(k, source[pages, 0, offsets, :d])
            v_equal = torch.equal(v, source[pages, 0, offsets, d:])
            finite = bool(torch.isfinite(k).all() and torch.isfinite(v).all())
            if not (k_equal and v_equal and finite):
                raise ValueError('Native KV export differs from actual physical pages')
            checks[str(i)] = dict(start=start, stop=stop, head_dim=d, finite=finite,
                original_K_equal=k_equal, original_V_equal=v_equal,
                source_shape=list(source.shape), source_stride=list(source.stride()))
        raw['cache_checks'] = checks
        contracts={}
        for i in (0,4,15):
            layer=self.get_model().language_model.model.layers[i].self_attn.attn
            impl=layer.impl
            if impl.alibi_slopes is not None or impl.sinks is not None:
                raise ValueError('Original text-only attention requires no ALiBi/sinks')
            contracts[str(i)]=dict(backend=type(impl).__module__,scale=impl.scale,
                window=list(impl.sliding_window),softcap=impl.logits_soft_cap,
                use_alibi_sqrt=impl.use_alibi_sqrt,chunk_lookback=impl.chunk_lookback,
                use_td=impl.use_td,kv_quant_mode=impl._kv_quant_mode.name,
                mm_prefix_clamp_sliding_window=getattr(layer,'mm_prefix_clamp_sliding_window',False))
        raw['attention_contracts']=contracts
        return raw
