"""Second fixed complete triplets; preserve each failure/cost and no expansion."""
from types import FunctionType
import controlled_resum_4090_panel_entry_v1 as previous
import controlled_resum_4090_common_v2 as common
_scope={**previous.__dict__,'PANEL':common.PANEL,'PANEL_UNIT':common.PANEL_UNIT,
    'owner_gate':common.owner_gate}
old=(3,3,3,4,4,4)
common.require(previous.main.__code__.co_consts.count(old)==1,'Frozen six-task gate shape changed')
common.require(previous.main.__code__.co_consts.count('initial_two_controlled_triplets_terminal')==1,'Frozen status shape changed')
main=FunctionType(previous.main.__code__.replace(co_consts=tuple(
    (8,8,8,19,19,19) if value==old else
    'next_two_controlled_triplets_terminal' if value=='initial_two_controlled_triplets_terminal' else value
    for value in previous.main.__code__.co_consts)),_scope)
validate_episode=previous.validate_episode


if __name__=='__main__':main()
