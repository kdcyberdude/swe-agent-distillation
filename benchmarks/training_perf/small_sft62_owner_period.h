#pragma once
#include <cstdint>
namespace small_sft62_owner {
constexpr uint64_t period_ns = 1000000000;
constexpr bool due(uint64_t now, uint64_t previous, bool stopped) {
    return stopped || previous == 0 || now-previous >= period_ns;
}
}
