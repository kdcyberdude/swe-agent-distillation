"""Only fresh panel path gate changes; exact frozen sampling/HTTP code retained."""
from types import FunctionType
import controlled_resum_4090_capture_runner_v1 as previous
BASE_URL=previous.BASE_URL;frozen=previous.frozen
request_controls=previous.request_controls
old='grpo_workstation_lab/experiments/CONTROLLEDRESUM4090PANEL1'
if previous.main.__code__.co_consts.count(old)!=1:raise ValueError('Frozen capture path shape differs')
main=FunctionType(previous.main.__code__.replace(co_consts=tuple(
    'grpo_workstation_lab/experiments/CONTROLLEDRESUM4090PANEL2' if value==old else value
    for value in previous.main.__code__.co_consts)),previous.__dict__)


if __name__=='__main__':main()
