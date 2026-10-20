"""Derive the memory screen that retains adequate host-client headroom."""
import importlib.util
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent


if __name__=='__main__':
    helper_spec=importlib.util.spec_from_file_location('derive',HERE/'query3_M32_v502_cache/prepare.py')
    helper=importlib.util.module_from_spec(helper_spec);helper_spec.loader.exec_module(helper)
    footprint=helper.read(HERE/'fork_client_footprint_v648/readout.json')
    assert footprint['passed'] and footprint['fixture_clients']==3 and footprint['planned_actor_lanes']==768
    private=max(footprint['scaled_private_dirty_GiB_at_768'])
    assert 4<private<6
    rejected=HERE/'native_MTP2_P32768_CG640_mem97_wm3_RAM204_fd_v645'
    helper.write(rejected/'admission_rejection_v649.json',dict(GPU_enqueued=False,reason=
        'Planned768host clients alone scale to5.48GiB private dirty pages, exceeding4GiB '
        'outside-container margin before controller/shared-page/thread overhead. No queue budget '
        'expansion; retain original prepared bytes and select201GiB container with7GiB margin.',
        footprint_sha256=helper.sha(HERE/'fork_client_footprint_v648/readout.json')))
    source=HERE/'prepare_native_MTP2_RAM204_v645.py'
    target=HERE/'prepare_native_MTP2_RAM201_generated_v649.py'
    proof=helper.derive(source,target,[
        ('RAM204_fd_v645','RAM201_fd_v649'),('memory_gib=204','memory_gib=201'),
        ("=='204g'","=='201g'"),('200->204GiB','200->201GiB'),
        ('reservation;4GiB remains','reservation;7GiB remains'),
        ('208GiBqueue/204GiBDocker','208GiBqueue/201GiBDocker'),
        ('container_limit_GiB=204','container_limit_GiB=201'),
        ('outside_container_margin_GiB=4','outside_container_margin_GiB=7'),
        ('container_memory_GiB=204','container_memory_GiB=201'),
        ('hostRAM204-P32768','hostRAM201-P32768'),('20261020-v645','20261020-v649'),
        ('port=22536','port=22542'),('range(22536,22542)','range(22542,22548)'),
        ("HERE/'diagnose_current_host_pressure_v644.py',*list(PREP.rglob('*'))]",
         "HERE/'diagnose_current_host_pressure_v644.py',HERE/'prepare_native_MTP2_RAM201_v649.py',\n"
         "        HERE/'fork_client_footprint_v648/readout.json',HERE/'probe_fork_client_footprint_v648.py',\n"
         "        *list(PREP.rglob('*'))]")])
    runpy.run_path(str(target),run_name='__main__')
    prep=HERE/'native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'
    helper.write(prep/'headroom_derivation_v649.json',dict(passed=True,source_derivation=proof,
        scaled_host_clients_private_dirty_GiB=private,outside_container_margin_GiB=7,
        remaining_after_scaled_clients_GiB=7-private,
        caveat='Three-client measurement and conservative linear planning estimate, not actual '
               '768-client peak. Seven GiB allows over1.5GiB for controller/shared pages/threads; '
               'the original queue cap208GiB and CPU26 reservation stay fixed.'))
