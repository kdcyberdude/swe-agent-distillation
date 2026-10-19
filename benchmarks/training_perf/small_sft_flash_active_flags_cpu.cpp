// Host proof of the proposed bounded BF16-bit scan; no CUDA runtime.
#include <algorithm>
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    std::fesetround(FE_TONEAREST);
    for (int pattern = 0; pattern < 256; ++pattern) {
        volatile float sum = 0.f;
        for (int term = 0; term < 18; ++term) {
            volatile float zero = ((pattern >> (term%8)) & 1) ? -0.f : 0.f;
            sum = sum + zero;
        }
        assert(sum == 0.f && !std::signbit(sum));
    }
    int cases = 0;
    uint64_t valid_reads = 0;
    for (int length : {65, 513, 32212}) {
        for (int head_major : {0, 1}) {
            const int64_t row_stride = head_major ? 256 : 8*256;
            const int64_t head_stride = head_major ? int64_t(length)*256 : 256;
            auto address = [&](int row, int head, int dimension) {
                const auto offset = row*row_stride + head*head_stride + dimension;
                assert(offset >= 0 && offset < int64_t(length)*8*256);
                return offset;
            };
            for (int pattern = 0; pattern < 4; ++pattern) {
                std::vector<uint16_t> incoming(int64_t(length)*8*256, pattern ? 0x8000 : 0);
                if (pattern >= 2) {
                    const uint16_t signals[] = {0x0001, 0x3f80, 0x7f80, 0x7fc1};
                    for (int head = 0; head < 8; ++head) {
                        const int row = head == 7 ? length-1 : std::min(length-1, head*32);
                        incoming[address(row, head, (head*37)%256)] = signals[head%4];
                    }
                }
                if (pattern == 3) {
                    for (int i = 0; i < 1000; ++i) {
                        incoming[address((i*997)%length, i%8, (i*73)%256)] = 0x8080;
                    }
                }
                for (int head = 0; head < 8; ++head) {
                    for (int query = 0; query < (length+63)/64; ++query) {
                        bool scan = false, reference = false;
                        int reads = 0;
                        // Same thread-strided coordinate rule proposed for CUDA.
                        for (int thread = 0; thread < 256; ++thread) {
                            bool local = false;
                            for (int index = thread; index < 64*256; index += 256) {
                                const int row = query*64 + index/256;
                                if (row < length) {
                                    local |= (incoming[address(row, head, index%256)] & 0x7fff) != 0;
                                    ++reads;
                                }
                            }
                            scan |= local;
                        }
                        for (int row = query*64; row < std::min(length, (query+1)*64); ++row) {
                            for (int dimension = 0; dimension < 256; ++dimension) {
                                reference |= (incoming[address(row, head, dimension)] & 0x7fff) != 0;
                            }
                        }
                        assert(scan == reference);
                        assert(reads == std::min(64, length-query*64)*256);
                        if (pattern < 2) assert(!scan);
                        valid_reads += reads;
                    }
                }
                ++cases;
            }
        }
    }
    std::cout << "{\"passed\":true,\"cases\":" << cases
              << ",\"valid_reads\":" << valid_reads
              << ",\"signed_zero_addition_cases\":256}\n";
}
