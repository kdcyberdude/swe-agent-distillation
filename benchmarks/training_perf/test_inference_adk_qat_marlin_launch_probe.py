from types import SimpleNamespace

from inference_adk_qat_marlin_launch_probe import graph_call


def test_graph_replay_keeps_the_capture_output_without_recalling_python():
    events = []
    class Graph:
        def replay(self):
            events.append('replay')
    class Capture:
        def __enter__(self):
            events.append('begin')
        def __exit__(self, *args):
            events.append('end')
    calls = []
    def operation():
        value = object(); calls.append(value)
        return value
    torch = SimpleNamespace(cuda=SimpleNamespace(CUDAGraph=Graph,
        synchronize=lambda: events.append('sync'), graph=lambda graph: Capture()))
    replay = graph_call(torch, operation)
    assert len(calls) == 4 and events == ['sync', 'begin', 'end']
    assert replay() is calls[-1] and replay() is calls[-1]
    assert len(calls) == 4 and events[-2:] == ['replay', 'replay']
