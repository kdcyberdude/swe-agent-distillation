// Compile-only source: no main, runtime calls, or GPU launch.
#include "mirage/persistent_kernel/runtime_header.h"
static_assert(mirage::runtime::MAX_DYNAMIC_SHARED_MEMORY_SIZE +
              mirage::runtime::WORKER_RESERVED_STATIC_SHARED_MEMORY_SIZE <=
              99 * 1024,
              "SM89/SM120 per-block shared-memory limit is 99 KiB");
