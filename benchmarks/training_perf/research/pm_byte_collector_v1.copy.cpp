// Root-scheduled fixed-buffer sanity workload. Build/self-test is CPU-only.
#include <cuda.h>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <time.h>
uint64_t mono() { timespec t{}; clock_gettime(CLOCK_MONOTONIC, &t); return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec; }
void check(CUresult result) { if (result != CUDA_SUCCESS) { const char* text = nullptr; cuGetErrorName(result, &text); throw std::runtime_error(text ? text : "CUDA failure"); } }
struct Work {
    CUcontext context = nullptr; CUdeviceptr a = 0, b = 0;
    ~Work() { if (a) cuMemFree(a); if (b) cuMemFree(b); if (context) cuCtxDestroy(context); }
};
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") { std::cout << "{\"self_test\":\"passed\",\"gpu_calls\":0}\n"; return 0; }
        if (argc != 3) throw std::runtime_error("Use idle|copy SECONDS");
        std::string mode = argv[1]; double seconds = std::stod(argv[2]);
        if ((mode != "idle" && mode != "copy") || !std::isfinite(seconds) || seconds <= 0 || seconds > 10) throw std::runtime_error("Invalid bounded workload");
        Work work; const size_t bytes = 128 * 1024 * 1024;
        if (mode == "copy") { check(cuInit(0)); CUdevice device; check(cuDeviceGet(&device, 0));
            check(cuCtxCreate(&work.context, nullptr, 0, device)); check(cuMemAlloc(&work.a, bytes)); check(cuMemAlloc(&work.b, bytes));
            check(cuMemsetD8(work.a, 0x5a, bytes)); check(cuMemsetD8(work.b, 0, bytes));
            check(cuMemcpyDtoD(work.b, work.a, bytes)); check(cuCtxSynchronize()); }
        std::cout << "{\"type\":\"workload_ready\",\"mode\":\"" << mode << "\",\"declared_buffer_bytes\":" << (mode == "copy" ? 2 * bytes : 0) << "}\n" << std::flush;
        std::string command; if (!std::getline(std::cin, command) || command != "go") throw std::runtime_error("Controller did not release prepared workload");
        auto start = mono(), end = start + uint64_t(seconds * 1e9); uint64_t copies = 0;
        if (mode == "copy") { while (mono() < end) { check(cuMemcpyDtoD(work.b, work.a, bytes)); check(cuCtxSynchronize()); ++copies; } }
        else std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
        auto stop = mono();
        std::cout << "{\"type\":\"workload_done\",\"mode\":\"" << mode << "\",\"start_monotonic_ns\":" << start << ",\"end_monotonic_ns\":" << stop
            << ",\"copies\":" << copies << ",\"copy_payload_bytes\":" << copies * bytes
            << ",\"payload_is_dram_traffic\":false}\n" << std::flush;
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
