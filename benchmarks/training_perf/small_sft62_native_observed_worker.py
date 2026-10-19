"""Unchanged current recipe and142 brackets with native event completion queries."""
from pathlib import Path
import sys

import small_sft62_native_completion as native
import small_sft62_native_observer as observer
import small_sft62_sustained_worker as parent

if __name__ == '__main__':
    option = sys.argv.index('--completion-extension')
    path = Path(sys.argv[option+1])
    del sys.argv[option:option+2]
    extension = native.load(path)
    original_configure = parent.configure_runner
    def configure(runner, *, screen):
        original_load = runner.load
        def selected(source, name):
            module = original_load(source, name)
            if source.name == 'small_sft_util50_projection_2ms_controller.py':
                original_observer_load = module.base.load
                def observed(source, name):
                    value = original_observer_load(source, name)
                    if source.name == 'small_sft20_fine_observer_v2.py':
                        observer.install(value.query, extension, path)
                    return value
                module.base.load = observed
            return module
        runner.load = selected
        try:
            original_configure(runner, screen=screen)
        finally:
            runner.load = original_load
    parent.configure_runner = configure
    parent.main()
