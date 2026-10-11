"""Reusable direct peer export with retained learner and actor-local staging."""
LIVE_EXPORTS = {}


def require(ok, message):
    if not ok: raise ValueError(message)


class PeerExport:
    """Retain source/event/staging until the receiver confirms imported retirement.

    Driver function signatures and actual UUID/lease mapping are established by
    the root's proved peer setup. This class creates no process or GPU context.
    A failed/missing acknowledgement must retain this object until teardown.
    """
    def __init__(self, torch, driver, reduce_tensor, source, actor_device,
                 contexts, epoch, token, actor_uuid, guard, *, enabled=False):
        require(enabled is True, 'Peer export default off')
        guard(epoch, actor_uuid, source.device, actor_device)
        require(source.is_cuda and source.is_contiguous() and not source.requires_grad
                and source.dtype == torch.bfloat16 and source.device != actor_device,
                'Frozen contiguous BF16 donor view on a distinct learner GPU')
        self.source, self.epoch, self.token, self.actor_uuid = source, epoch, token, actor_uuid
        self.retired = False
        require((epoch, token) not in LIVE_EXPORTS, 'Fresh transport identity')
        # Strong registry retains even a partially initialized failed export.
        # Root must terminate its owner on failure; there is no unsafe retry.
        LIVE_EXPORTS[(epoch, token)] = self
        self.staging = torch.empty_like(source, device=actor_device)
        with torch.cuda.device(source.device):
            self.ready = torch.cuda.Event()
            self.ready.record()
        with torch.cuda.device(actor_device):
            stream = torch.cuda.current_stream()
            stream.wait_event(self.ready)
            actor_context, source_context = contexts
            code = driver.cuMemcpyPeerAsync(self.staging.data_ptr(), actor_context,
                source.data_ptr(), source_context, source.numel() * source.element_size(),
                stream.cuda_stream)
            require(code == 0, 'Direct peer copy')
            rebuild, metadata = reduce_tensor(self.staging)
            require(rebuild.__name__ == 'rebuild_cuda_tensor', 'Actor-local CUDA IPC export')
        self.message = dict(epoch=epoch, token=token, staging_uuid=actor_uuid, rebuild_args=metadata)

    def retire(self, acknowledgement):
        require(not self.retired and acknowledgement == dict(retired_epoch=self.epoch, token=self.token),
                'Exact completed-read/imported-view retirement acknowledgement')
        self.retired = True
        self.source = self.staging = self.ready = self.message = None
        del LIVE_EXPORTS[(self.epoch, self.token)]


def receive_owned(torch, rebuild_cuda_tensor, message, *, epoch, token,
                  actor_uuid, actor_device, guard, enabled=False):
    """Clone on actor GPU; return owned tensor and post-retirement acknowledgement."""
    require(enabled is True and message['epoch'] == epoch and message['token'] == token
            and message['staging_uuid'] == actor_uuid, 'Exact actor UUID and epoch/token')
    guard(epoch, actor_uuid, actor_device)
    metadata = list(message['rebuild_args'])
    metadata[6] = actor_device.index
    with torch.cuda.device(actor_device):
        imported = rebuild_cuda_tensor(*metadata)
        require(imported.device == actor_device and not imported.requires_grad,
                'Actor-local inference view')
        owned = imported.clone()
        require(owned.data_ptr() != imported.data_ptr(), 'Separate mutable actor clone')
        torch.cuda.synchronize(actor_device)
        del imported
    # CUDA storage destructor releases the IPC counter after the synchronous
    # clone. No imported tensor/view is returned to the actor reload bridge.
    return owned, dict(retired_epoch=epoch, token=token)
