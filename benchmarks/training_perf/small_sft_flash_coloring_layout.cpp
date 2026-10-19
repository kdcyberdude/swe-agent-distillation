// Check the pinned native scalar dQ accumulator copy partition on the host.
#include <array>
#include <cassert>
#include <iostream>
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using Copy = decltype(make_tiled_copy(
        Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, float>{},
        Layout<Shape<_8, _32>, Stride<_32, _1>>{},
        Layout<Shape<_1, _1>>{}));
    auto coordinates = make_identity_tensor(Shape<Int<64>, Int<256>>{});
    std::array<int, 64*256> hits{};
    std::array<int, 64*8*256> addresses{};
    for (int thread = 0; thread < 256; ++thread) {
        auto values = Copy{}.get_thread_slice(thread).partition_D(coordinates);
        assert(size(values) == 64);
        for (int index = 0; index < size(values); ++index) {
            auto coordinate = values(index);
            int row = get<0>(coordinate), column = get<1>(coordinate);
            assert(row >= 0 && row < 64 && column >= 0 && column < 256);
            ++hits[row*256 + column];
            for (int head = 0; head < 8; ++head) {
                ++addresses[row*8*256 + head*256 + column];
            }
        }
    }
    for (int count : hits) assert(count == 1);
    for (int count : addresses) assert(count == 1);
    std::cout << "{\"passed\":true,\"threads\":256,\"values_per_thread\":64,"
                 "\"unique_coordinates_per_head\":16384,"
                 "\"unique_addresses_eight_heads\":131072}\n";
}
