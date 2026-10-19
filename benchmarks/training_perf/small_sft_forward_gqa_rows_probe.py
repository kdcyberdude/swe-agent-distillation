"""Bounded actual forward screen for interleaved shared-K/V query rows."""
from types import FunctionType

import small_sft_forward_state_probe as parent
import small_sft_forward_gqa_rows as candidate

main = FunctionType(parent.main.__code__,
                    {**vars(parent), 'candidate': candidate, '__doc__': __doc__})


if __name__ == '__main__':
    main()
