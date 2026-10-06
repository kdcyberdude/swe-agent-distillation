"""Read-only audit of the six explicit-target, never-loaded compiler artifacts."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
ARTIFACTS = LAB / 'reports/persistent_MLP_input_vjp_OFFLINE_compile_v1'
OUTPUT = LAB / 'reports/persistent_MLP_input_vjp_OFFLINE_IR_publication_audit_v1.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lines_with(lines, text):
    return [i + 1 for i, line in enumerate(lines) if text in line]


def main():
    source = LAB / 'adapters/persistent_MLP_input_vjp_megakernel_v1.py'
    source2 = LAB / 'adapters/persistent_MLP_input_vjp_megakernel_v2.py'
    proofs = {str(p.relative_to(ROOT)): sha(p) for p in (source, source2, Path(__file__),
        LAB / 'reports/offline_compile_persistent_MLP_input_vjp_v1.py')}
    rows = []
    for arch in (89, 120):
        report_path = ARTIFACTS / f'sm{arch}/offline_result.json'
        report = json.loads(report_path.read_text())
        proofs[str(report_path.relative_to(ROOT))] = sha(report_path)
        assert report['status'] == 'pass_CPU_OFFLINE_only'
        assert report['CUDA_initialized'] is report['Triton_driver_initialized'] is False
        assert report['GPU_binary_loaded_or_run'] is report['hardware_properties_queried'] is False
        assert report['pointer_alignment_specialization_attrs'] == {}
        for m in (1, 1024, 575):
            case = report['cases'][str(m)]
            assert case['constants'] == {'M': m, 'N': 5376, 'K': 21504, 'BM': 32,
                'BN': 64, 'BK': 64, 'POLL_LIMIT': 131072}
            assert case['metadata']['shared'] == 12288
            assert case['metadata']['num_warps'] == 4
            assert case['compiled_handles_all_None'] is True and case['CUDA_initialized'] is False
            for item in case['artifacts'].values():
                path = Path(item['path'])
                assert sha(path) == item['sha256'] and path.stat().st_size == item['bytes']
                proofs[str(path.relative_to(ROOT))] = item['sha256']
            ptx = Path(case['artifacts']['ptx']['path']).read_text().splitlines()
            ttgir = Path(case['artifacts']['ttgir']['path']).read_text().splitlines()
            publish = lines_with(ptx, 'atom.global.gpu.release.add.u32')
            acquires = lines_with(ptx, 'ld.global.gpu.acquire.b32')
            assert len(publish) == 1 and len(acquires) == 2
            # This publication follows the BF16 producer store and source CTA barrier.
            previous_store = max(i for i in lines_with(ptx, 'st.global.b16') if i < publish[0])
            assert any('bar.sync' in line for line in ptx[previous_store:publish[0] - 1])
            assert any('131071' in line for line in ptx)
            stores = lines_with(ttgir, 'tt.store %9, %10, %output_mask')
            barriers = lines_with(ttgir, 'ttg.barrier all')
            ir_publish = lines_with(ttgir, 'tt.atomic_rmw add, release, gpu')
            ir_acquires = lines_with(ttgir, 'tt.atomic_rmw add, acquire, gpu')
            assert len(stores) == 1 and len(ir_publish) == 1 and len(ir_acquires) == 2
            assert stores[0] < ir_publish[0]
            assert any(stores[0] < i < ir_publish[0] for i in barriers)
            consumer = next(i for i, line in enumerate(ttgir) if '%1 = arith.cmpi eq, %polls#0, %c2_i32' in line)
            success = '\n'.join(ttgir[consumer:])
            assert success.index('ttg.barrier all') < success.index('%gate_55 = tt.load')
            assert success.index('%gate_55 = tt.load') < success.index('%up_58 = tt.load')
            assert success.index('%value = arith.addf') < success.index('%value_60 = arith.truncf')
            timeout = success.split('} else {', 1)[1].split('} loc(', 1)[0]
            assert 'tt.load' not in timeout and '%c2_i32' in timeout and 'tt.store' in timeout
            rows.append({'arch': arch, 'M': m, 'shared_bytes': 12288,
                'ptx_release_publication_line': publish[0], 'ptx_acquire_poll_lines': acquires,
                'ptx_last_producer_BF16_store_line': previous_store,
                'ttgir_producer_store_line': stores[0], 'ttgir_release_line': ir_publish[0],
                'ttgir_acquire_lines': ir_acquires,
                'producer_store_CTA_barrier_release_preserved': True,
                'consumer_acquire_success_CTA_barrier_then_masked_BF16_loads_preserved': True,
                'separate_producer_BF16_rounding_then_FP32_add_BF16_rounding_preserved': True,
                'timeout_branch_no_unpublished_operand_load': True,
                'compiled_artifacts_sha256_checked': True})
        log = LAB / f'reports/persistent_MLP_input_vjp_OFFLINE_sm{arch}_v1.log'
        proofs[str(log.relative_to(ROOT))] = sha(log)
    row = {'kind': 'persistent_MLP_input_vjp_OFFLINE_IR_publication_audit_v1',
        'status': 'pass_CPU_OFFLINE_compile_and_IR_source_scope_only',
        'source_and_compiler_artifact_sha256': proofs, 'cases': rows,
        'queue_liveness_source_scope': 'Fixed 3t/3t+1 producer tickets precede 3t+2 consumer. '
            'Claimed producer tasks have no dependency waits. Only the success branch reads producer data; '
            'polling is bounded. This does not establish actual GPU scheduling/residency or poll sufficiency.',
        'publication_scope': 'Emitted TTGIR retains GPU release atomic and acquire atomic semantics. '
            'PTX lowers add-zero acquire to acquire load, with CTA scalar broadcast barriers; '
            'producer BF16 stores and CTA barrier precede the one scalar GPU release publication.',
        'no_CUDA_runtime_or_device_queries': True, 'GPU_binary_loaded_or_run': False,
        'actual_hardware_resources_bytes_timing_qualified': False,
        'actual_pointer_specialization_or_runtime_binary_identity_qualified': False,
        'limitations': ['No actual pointer alignment/divisibility attrs were supplied.',
            'Compiled shared memory is 12KiB; register allocation/residency not queried by loading a binary.',
            'BF16 arithmetic/reduction parity with cuBLAS, hardware liveness and performance require actual owned execution.',
            'Architecture target is explicit, not a queried GPU identity. No model or operand payloads were read.']}
    with OUTPUT.open('x') as handle:
        json.dump(row, handle, indent=2, sort_keys=True)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    print(json.dumps({'path': str(OUTPUT), 'sha256': sha(OUTPUT), 'cases': len(rows), 'status': row['status']}))


if __name__ == '__main__':
    main()
