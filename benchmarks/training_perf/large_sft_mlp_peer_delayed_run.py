"""Bounded model pilot after delayed-receive native MLP operation admission."""
from types import FunctionType

try:
    from . import large_sft_mlp_peer_run as parent
    from . import large_sft_mlp_peer_delayed_receive as peer
except ImportError:
    import large_sft_mlp_peer_run as parent
    import large_sft_mlp_peer_delayed_receive as peer

base = parent.base
make_run = parent.make_run
rank_main = FunctionType(parent.rank_main.__code__,{**vars(parent),'peer':peer},'rank_main')
validate_plan = FunctionType(parent.validate_plan.__code__,{**vars(parent),'peer':peer},'validate_plan')


if __name__ == '__main__':
    group2 = parent.group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
