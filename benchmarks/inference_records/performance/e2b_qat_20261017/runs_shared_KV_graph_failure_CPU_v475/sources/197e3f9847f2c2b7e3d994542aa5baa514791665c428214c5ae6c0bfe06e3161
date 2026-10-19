"""Close GPU467 only after its successful terminal receipt."""
import argparse
import json
from pathlib import Path
import runpy


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    close = runpy.run_path(str(Path(__file__).with_name('engine_integrity_v468.py')))['close']
    result = close(args.output)
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(passed=result['passed'], requests=result['reconciliation']['completed_requests'],
        actual_candidate_graph_frames=result['shared_graph_admission']['uniform_candidate_graph_frames'],
        source_pins_verified=result['source_pins_verified'],
        observational_wall_ratios=result['observed_native_bracket_wall_ratios'])))
