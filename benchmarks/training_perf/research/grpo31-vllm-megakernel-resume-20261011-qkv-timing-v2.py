"""Matched captured operation timing; caller owns admission, operands and limits."""
import statistics


def matched_graph_timing(torch, native, candidate, *, repeats=7, replays=100):
    """Retain allocated native outputs and both private graph pools until done."""
    if not 3 <= repeats <= 9 or not 1 <= replays <= 200:
        raise ValueError('Bounded operation timing required')
    graphs = {}
    # Each capture executes the original operation, including native allocations.
    # No out= substitution or candidate-buffer copies enter the native control.
    for name, operation in (('native', native), ('candidate', candidate)):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                outputs = operation()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=stream):
            outputs = operation()
        # Graph does not own Python tensors: retain returned outputs explicitly.
        graphs[name] = (graph, pool, stream, outputs)
    samples = {'native': [], 'candidate': []}
    for graph, _, _, _ in graphs.values():
        for _ in range(3):
            graph.replay()
    torch.cuda.synchronize()
    for trial in range(repeats):
        order = ('native', 'candidate') if trial % 2 == 0 else ('candidate', 'native')
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays):
                graphs[name][0].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / replays)
    # Returned references also make lifetime explicit for subsequent checks.
    return dict(samples_us=samples,
                median_us={name: statistics.median(values) for name, values in samples.items()},
                repeats=repeats, replays_per_sample=replays,
                alternating_order=True, private_graph_pools=True,
                native_allocations_preserved=True), graphs
