"""Token-weighted APC observations from interior, source-retained native scrapes."""
import math
import re


def summarize(samples, begin, end):
    if not math.isfinite(begin) or not math.isfinite(end) or end <= begin:
        raise ValueError('Invalid measurement interval')
    selected=[]
    for sample in samples:
        left,right=[sample[key]['monotonic_ns']/1e9 for key in ('before','after')]
        if not math.isfinite(left) or not math.isfinite(right) or right < left:
            raise ValueError('Invalid scrape clocks')
        if begin <= left and right <= end:
            if selected and left < selected[-1]['after']['monotonic_ns']/1e9:
                raise ValueError('Overlapping or unordered scrapes')
            selected.append(sample)
    if len(selected)<2:
        raise ValueError('Require at least two wholly interior scrapes')
    ranks=[]
    for rank in range(6):
        series={'queries':[],'hits':[]}
        for sample in selected:
            metrics={key.replace(chr(92),''):value for key,value in sample['metrics'].items()}
            metrics={key:value for key,value in metrics.items()
                     if re.search(r'(?:\{|,)engine="'+str(rank)+r'"(?:,|})',key)}
            configs=[(key,value) for key,value in metrics.items() if key.startswith('vllm:cache_config_info{')]
            if (len(configs)!=1 or configs[0][1]!=1
                    or not re.search(r'(?:\{|,)enable_prefix_caching="True"(?:,|})',configs[0][0])):
                raise ValueError('Require APC enabled on every observed rank')
            for kind in series:
                values=[value for key,value in metrics.items()
                        if key.startswith(f'vllm:prefix_cache_{kind}_total'+'{')]
                if len(values)!=1 or not math.isfinite(values[0]) or values[0]<0 or int(values[0])!=values[0]:
                    raise ValueError('Missing, duplicate or invalid prefix counter')
                series[kind].append(values[0])
        deltas={}
        for kind,values in series.items():
            if any(right<left for left,right in zip(values,values[1:])):
                raise ValueError('Prefix counter reset')
            deltas[kind]=values[-1]-values[0]
        if deltas['hits']>deltas['queries']:
            raise ValueError('Hit tokens exceed queried tokens')
        ranks.append(dict(rank=rank,queried_tokens=deltas['queries'],cached_tokens=deltas['hits'],
            token_hit_rate=deltas['hits']/deltas['queries'] if deltas['queries'] else None))
    queries=sum(row['queried_tokens'] for row in ranks)
    hits=sum(row['cached_tokens'] for row in ranks)
    return dict(APC_enabled_all_six=True,interior_scrapes=len(selected),
        observed_start_monotonic=selected[0]['before']['monotonic_ns']/1e9,
        observed_end_monotonic=selected[-1]['after']['monotonic_ns']/1e9,
        queried_tokens=queries,cached_tokens=hits,token_hit_rate=hits/queries if queries else None,
        per_rank=ranks,scope='Native token counters between interior scrape endpoints. '
            'Not a request hit rate, full-window exact token total, avoided-FLOP estimate, '
            'latency speedup, task-quality or MFU claim.')
