"""Select native addition scopes after Python dispatch modes have redispatched."""
import small_sft_native_add_pool as parent

library = parent.library
stats = parent.stats


def primitive(source):
    edits = [
        ('#include <memory>', '#include <memory>\n#include <c10/core/impl/TorchDispatchModeTLS.h>'),
        ('  auto result = std::make_unique<Selected>();',
         '  if (c10::impl::dispatch_mode_enabled()) return nullptr;\n'
         '  auto result = std::make_unique<Selected>();'),
    ]
    changed = source
    for before,after in edits:
        assert changed.count(before)==1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(edits):
        inverse = inverse.replace(after,before,1)
    assert inverse==source
    return changed


def source():
    return primitive(parent.source())


if __name__=='__main__':
    from pathlib import Path
    script = Path(parent.__file__).read_text()
    before = "    cpp.write_text(source())"
    after = "    source = lambda: _primitive_source()\n    cpp.write_text(source())"
    assert script.count(before)==1
    script = script.replace(before,after,1)
    exec(compile(script,__file__+':build','exec'),dict(__name__='__main__',
        __file__=__file__,_primitive_source=source))
