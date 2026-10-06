"""Preserved V1 restore, admitted with an explicit current-boot model receipt."""
from types import FunctionType

import launch_resum_native_K6_restore_parent_v1 as previous

for name, value in previous.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in previous.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is previous.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

PARENT_PACKET = G / 'reports/launch_resum_native_K6_restore_parent_v2_CPU_candidate.json'
_build_v1 = build
_source_pins_v1 = source_pins


def source_pins():
    pins = _source_pins_v1()
    test = G / 'tests/test_launch_resum_native_K6_restore_parent_v2.py'
    pins[str(test.relative_to(R))] = p.sha(test)
    return dict(sorted(pins.items()))


def build(args):
    global MODEL_PROOF, MODEL_PROOF_SHA
    supplied = args.model_receipt is not None or args.model_receipt_sha is not None
    c.require(args.update is None or supplied, 'Actual restore requires an explicit current model receipt and SHA')
    if supplied:
        c.require(args.model_receipt is not None and bool(args.model_receipt_sha),
            'Both current model receipt path and SHA required')
        MODEL_PROOF = args.model_receipt.resolve()
        MODEL_PROOF_SHA = args.model_receipt_sha
        c.require(MODEL_PROOF.is_relative_to(G / 'reports'), 'Root model receipt must be a campaign report')
        c.checked(MODEL_PROOF, MODEL_PROOF_SHA)
        sys.path.insert(0, str(G / 'adapters'))
        import native_current_density_probe_v1 as native
        native.checkpoint_gate({'path': str(MODEL_PROOF), 'sha256': MODEL_PROOF_SHA})
    return _build_v1(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--parent-packet-sha')
    parser.add_argument('--id', default='RESUMNATIVEK6RESTORE1')
    parser.add_argument('--update', type=Path)
    parser.add_argument('--model-receipt', type=Path)
    parser.add_argument('--model-receipt-sha')
    args = parser.parse_args()
    if args.execute:
        packet = c.checked(PARENT_PACKET, args.parent_packet_sha or '')
        c.require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False,
            'Exact current-receipt restore CPU source packet required')
        c.verify_pins(packet['source_sha256'])
    manifest, ready = build(args)
    print(json.dumps(execute(manifest, ready) if args.execute else {'manifest': manifest, **ready}), flush=True)


if __name__ == '__main__':
    main()
