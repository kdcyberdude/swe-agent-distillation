"""Matched static-buffer operation graph timing; called only after root runtime admission."""
import statistics


def graph_screen(torch,baseline,fused,native_outputs,candidate_outputs):
    current=torch.cuda.current_stream()
    graphs={};pools={};streams={}
    outputs={'native':native_outputs,'candidate':candidate_outputs}
    # Copies remain alive until both graphs retire; captured ops only use the original static outputs.
    expected={name:tuple(x.clone() for x in pair) for name,pair in outputs.items()}
    samples={'native':[],'candidate':[]}
    try:
        for name,fn in (('native',baseline),('candidate',fused)):
            streams[name]=torch.cuda.Stream()
            streams[name].wait_stream(current)
            with torch.cuda.stream(streams[name]):
                for _ in range(2):fn()
            current.wait_stream(streams[name])
            streams[name].synchronize()
            # A distinct private pool per graph prevents any pool-sharing lifetime assumptions.
            pools[name]=torch.cuda.graph_pool_handle()
            graphs[name]=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[name],pool=pools[name],stream=streams[name]):
                for _ in range(200):fn()
            current.wait_stream(streams[name])
        for name in ('native','candidate'):
            for _ in range(2):graphs[name].replay()
        current.synchronize()
        for name in ('native','candidate'):
            assert all(bool(torch.equal(a,b)) for a,b in zip(outputs[name],expected[name]))
        for block in range(6):
            order=('native','candidate') if block%2==0 else ('candidate','native')
            for name in order:
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record();graphs[name].replay();end.record();end.synchronize()
                samples[name].append(start.elapsed_time(end)*1000/200)
        medians={name:statistics.median(values) for name,values in samples.items()}
        return dict(samples_us=samples,median_us=medians,speedup=medians['native']/medians['candidate'],
            graph=True,operations_per_replay=200,samples_per_side=6,two_side_stream_warmups=True,
            two_graph_replay_warmups=True,separate_graph_pools=True,static_output_equality=True,
            native_chain_is_three_explicit_calls=True,actual_actor_compiler_fusion_unknown=True,
            scope='Captured operation chain only; not actual actor compiled-graph latency')
    finally:
        # No reset/pool release until all users on all capture/replay streams have retired.
        torch.cuda.synchronize()
        for graph in graphs.values():graph.reset()
        graphs.clear();pools.clear();streams.clear()
