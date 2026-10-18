"""Original-width GPU semantics after symmetric pair initialization in warmup."""
import inspect

import small_sft_peer_pipeline_probe as parent
import small_sft_peer_batch as candidate


EDITS = [
    ("    host = dist.new_group(backend='gloo', timeout=timedelta(seconds=120))\n",
     "    host = dist.new_group(backend='gloo', timeout=timedelta(seconds=120))\n"
     "    host_pair = dist.new_group([0,2], backend='gloo', timeout=timedelta(seconds=120))\n"),
    ('dist.all_gather_object(hashes, weight_sha, group=peer.group)',
     'dist.all_gather_object(hashes, weight_sha, group=host_pair)'),
    ('    records, retained, proof = [], [], None', '    records, retained = [], []'),
    ('    own_done = None\n', ''),
    ("assert torch.cuda.current_stream() == (peer.service if identity(module, x)[2] == 'peer' else owner)",
     'assert torch.cuda.current_stream() == owner'),
    ("assert torch.cuda.current_stream() == (peer.service if key[2] == 'peer' else owner)",
     'assert torch.cuda.current_stream() == owner'),
    ("        if rank == 0 and key[1:] == (0, 'own'):\n            own_done.record(owner)\n", ''),
    ('            dist.barrier(group=peer.group)\n', '            if cycle:dist.barrier(group=peer.group)\n'),
    ('            own_done = torch.cuda.Event(enable_timing=False)\n', ''),
    ('                if rank == 2 and cycle == 1 and layer == 2:\n'
     '                    # Synthetic dependency delay, excluded from any speed or MFU claim.\n'
     '                    torch.cuda._sleep(500_000_000)\n', ''),
    ('            peer_forward_done = torch.cuda.Event(enable_timing=False)\n'
     '            if rank == 0:\n'
     '                peer_forward_done.record(peer.service)\n', ''),
    ('            if rank == 0 and cycle == 1:\n'
     '                # This event precedes the final owner.wait_stream(service). No device sync here.\n'
     '                own_done.synchronize()\n'
     '                proof = dict(own_backward_complete=own_done.query(),\n'
     '                             peer_forward_complete=peer_forward_done.query())\n'
     "                write(args.output/'dependency-proof.json', proof)\n"
     "                assert proof['own_backward_complete'] and not proof['peer_forward_complete'], proof\n", ''),
    ("    state = transport['peer_pipeline']\n"
     "    assert state['completed_forwards'] == state['completed_backwards'] == (2 if rank == 0 else 0)\n"
     "    assert state['dense_peer_wide_calls'] == (2 if rank == 0 else 0)\n",
     "    state = transport['batched_peer']\n"
     "    assert state['batches'] == (24 if rank == 0 else 12) and state['packets'] == 24\n"
     "    assert state['first_batch_packets'] == (1 if rank == 0 else 2)\n"
     "    assert state['initial_pair_barriers'] == 1\n"
     "    assert state['pending_source_sends'] == 0\n"),
    ('dependency_proof=proof, transport=transport', 'transport=transport'),
    ('Synthetic delay establishes dependency overlap only; no speed, model training, useful32K or MFU claim.',
     'Paired source batching with original role order and math; exactly one symmetric pair initialization barrier in warmup. No synthetic delay or timing events. No speed, model training, useful32K or MFU claim.'),
]


def rewrite(source):
    for before, after in EDITS:
        if source.count(before) != 1:
            raise ValueError('Exact qualified original-width proof required: '+repr(before))
        source = source.replace(before, after, 1)
    return source


if __name__ == '__main__':
    source = rewrite(inspect.getsource(parent.main))
    scope = {**vars(parent), 'candidate':candidate, '__doc__':__doc__}
    exec(compile(source, __file__+':lazy_paired_probe', 'exec'), scope)
    scope['main']()
