// Bounded device-wide PM pilot. No workload, CUDA context, kernel, or allocation.
// CPU --offline/--self-test never call cuInit, NVML, or a CUPTI target API.
#include <cuda.h>
#include <cupti.h>
#include <cupti_pmsampling.h>
#include <cupti_profiler_host.h>
#include <cupti_profiler_target.h>
#include <cupti_target.h>
#include <nvml.h>
#include <nvperf_target.h>
#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <csignal>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <unistd.h>
#include <dlfcn.h>
#include <sched.h>

#define PARAM(type, name) type name{}; name.structSize = type##_STRUCT_SIZE
#define CALL(expression) check((expression), #expression)
constexpr uint64_t MiB = 1024 * 1024, PERIOD_NS = 10000000;
constexpr size_t MAX_IMAGE = 256 * MiB, HW_BUFFER = 16 * MiB;
constexpr uint32_t MAX_SAMPLES = 75000; // No reset: a partially decoded sample is never erased.
const std::string LAB = "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/";
const char* UUIDS[] = {"GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4", "GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67",
    "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445", "GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7",
    "GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c", "GPU-1738707b-dfa6-96df-839a-a291d4272011"};
volatile sig_atomic_t interrupted = 0;
void signal_stop(int) { interrupted = 1; }
void require(bool ok, const std::string& why) { if (!ok) throw std::runtime_error(why); }
void check(CUptiResult result, const char* call) {
    if (result != CUPTI_SUCCESS) { const char* text = nullptr; cuptiGetResultString(result, &text);
        throw std::runtime_error(std::string(call) + ": " + (text ? text : "unknown CUPTI failure")); }
}
void nvcheck(nvmlReturn_t result) { require(result == NVML_SUCCESS, nvmlErrorString(result)); }
std::string quoted(const std::string& s) {
    std::ostringstream out; out << '"'; for (unsigned char c : s) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c);
        else out << c;
    } return out.str() + '"';
}
uint64_t clock_ns(clockid_t clock) { timespec t{}; require(clock_gettime(clock, &t) == 0, "clock_gettime failed");
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec; }
uint64_t mono() { return clock_ns(CLOCK_MONOTONIC); }
void anchor(const char* name) { uint64_t ts = 0, before = mono(); CALL(cuptiGetTimestamp(&ts)); uint64_t after = mono();
    std::cout << "{\"type\":\"clock_anchor\",\"name\":" << quoted(name) << ",\"monotonic_before_ns\":" << before
        << ",\"cupti_ns\":" << ts << ",\"monotonic_after_ns\":" << after
        << ",\"realtime_ns\":" << clock_ns(CLOCK_REALTIME)
        << ",\"monotonic_raw_ns\":" << clock_ns(CLOCK_MONOTONIC_RAW) << "}\n"; }
void cpu_gate(size_t threads, size_t cores, bool affinity_contained) {
    require(threads <= 32, "collector exceeds32 SDK/process threads");
    require(cores > 0 && cores <= 2 && affinity_contained, "collector thread escaped the inherited two-core CPU allocation");
}
void rss_gate() { rusage usage{}; require(getrusage(RUSAGE_SELF, &usage) == 0, "RSS check failed");
    require(uint64_t(usage.ru_maxrss) * 1024 <= 1024 * MiB, "collector exceeded 1 GiB RSS");
    static cpu_set_t allocation = [] { cpu_set_t set; CPU_ZERO(&set);
        require(sched_getaffinity(0, sizeof(set), &set) == 0, "Cannot read inherited CPU affinity"); return set; }();
    size_t cores = CPU_COUNT(&allocation), threads = 0; bool contained = true;
    double cpu_seconds = usage.ru_utime.tv_sec + usage.ru_utime.tv_usec / 1e6 + usage.ru_stime.tv_sec + usage.ru_stime.tv_usec / 1e6;
    std::cout << "{\"type\":\"resources\",\"monotonic_ns\":" << mono() << ",\"peak_rss_bytes\":" << uint64_t(usage.ru_maxrss) * 1024
        << ",\"process_cpu_seconds\":" << cpu_seconds << ",\"cpu_affinity\":[";
    bool first = true; for (int core = 0; core < CPU_SETSIZE; ++core) if (CPU_ISSET(core, &allocation)) {
        if (!first) std::cout << ','; first = false; std::cout << core; }
    std::cout << "],\"threads\":[";
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task")) {
        pid_t tid = std::stoi(entry.path().filename().string()); cpu_set_t affinity; CPU_ZERO(&affinity);
        if (sched_getaffinity(tid, sizeof(affinity), &affinity) != 0) {
            require(!std::filesystem::exists(entry.path()), "Cannot read SDK thread CPU affinity"); continue; }
        std::ifstream comm(entry.path() / "comm"), stat(entry.path() / "stat"); std::string name, text; std::getline(comm, name); std::getline(stat, text);
        if (text.empty() && !std::filesystem::exists(entry.path())) continue;
        require(!text.empty(), "Cannot read SDK thread resource state");
        std::istringstream fields(text.substr(text.rfind(')') + 2)); char state = '?'; std::string unused; uint64_t user_ticks = 0, system_ticks = 0;
        fields >> state; for (int i = 0; i < 10; ++i) fields >> unused; fields >> user_ticks >> system_ticks;
        if (threads++) std::cout << ',';
        std::cout << "{\"tid\":" << tid << ",\"name\":" << quoted(name) << ",\"state\":" << quoted(std::string(1, state))
            << ",\"user_cpu_ticks\":" << user_ticks << ",\"system_cpu_ticks\":" << system_ticks << ",\"affinity\":[";
        first = true; for (int core = 0; core < CPU_SETSIZE; ++core) if (CPU_ISSET(core, &affinity)) {
            contained = contained && CPU_ISSET(core, &allocation); if (!first) std::cout << ','; first = false; std::cout << core; }
        std::cout << "]}";
    }
    std::cout << "],\"process_thread_count\":" << threads << ",\"sdk_thread_ceiling\":32,\"cpu_ticks_per_second\":" << sysconf(_SC_CLK_TCK) << "}\n";
    cpu_gate(threads, cores, contained); require(cpu_seconds <= 120, "collector exceeded120 CPU seconds");
}
void library_provenance() {
    const char* symbols[] = {"cuptiGetVersion", "NVPW_InitializeHost"};
    const char* paths[] = {"/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64/libcupti.so.13.4",
        "/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/target/linux-desktop-glibc_2_11_3-x64/libnvperf_host.so"};
    for (int i = 0; i < 2; ++i) { Dl_info info{}; require(dladdr(dlsym(RTLD_DEFAULT, symbols[i]), &info) && info.dli_fname, "Cannot identify loaded profiling library");
        std::string actual = std::filesystem::canonical(info.dli_fname);
        std::cout << "{\"type\":\"library\",\"symbol\":" << quoted(symbols[i]) << ",\"real_path\":" << quoted(actual) << "}\n";
        require(actual == paths[i], "Wrong profiling library loaded; use the pinned LD_LIBRARY_PATH"); }
}
struct Archive {
    int fd = -1; const std::vector<uint8_t>* bytes = nullptr;
    Archive(const std::string& path, const std::vector<uint8_t>& data) : bytes(&data) {
        fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600); require(fd >= 0, "Archive path exists or is not writable"); }
    void save() { size_t at = 0; while (at < bytes->size()) { ssize_t n = write(fd, bytes->data() + at, bytes->size() - at);
            require(n > 0, "Raw evidence archive write failed"); at += n; }
        require(fsync(fd) == 0, "Raw evidence archive fsync failed"); close(fd); fd = -1; }
    ~Archive() { if (fd >= 0) { try { save(); } catch (...) { close(fd); } } }
};
std::vector<const char*> metrics(const std::string& chip, bool total_only) {
    require(chip == "ad102" || chip == "gb202", "Supported pilot chips are ad102 and gb202 only");
    if (total_only) return {"dram__bytes.sum"};
    return chip == "ad102" ? std::vector<const char*>{"dram__bytes_read.sum", "dram__bytes_write.sum", "dram__bytes.sum", "pcie__read_bytes.sum", "pcie__write_bytes.sum"}
        : std::vector<const char*>{"dram__bytes_op_read.sum", "dram__bytes_op_write.sum", "dram__bytes.sum", "pcie__read_bytes.sum", "pcie__write_bytes.sum"};
}
void pass_gate(size_t count) { require(count == 1, "Rejected configuration: pass count must equal one"); }
void decode_gate(uint8_t overflow, CUpti_PmSampling_DecodeStopReason reason) {
    require(!overflow, "Rejected hardware-buffer overflow");
    require(reason != CUPTI_PM_SAMPLING_DECODE_STOP_REASON_COUNTER_DATA_FULL, "Counter image full; no reset or lost sample permitted");
}
struct Totals {
    uint64_t last_end = 0, covered_ns = 0, gaps_ns = 0; size_t accepted = 0;
    double read = 0, write = 0, total = 0;
    void add(uint64_t start, uint64_t end, const std::vector<double>& values, bool discard) {
        require(end > start && (!last_end || start >= last_end), "Rejected nonpositive, nonmonotonic, or overlapping sample interval");
        for (double v : values) require(std::isfinite(v) && v >= 0, "Rejected nonfinite or negative byte value");
        require(values.size() == 1 || values.size() == 3, "Unexpected metric shape");
        if (values.size() == 3) require(std::abs(values[0] + values[1] - values[2]) <=
            std::max(1.0, std::abs(values[2]) * 16 * std::numeric_limits<double>::epsilon()), "read + write differs from total beyond evaluator precision");
        if (!discard) { if (last_end) gaps_ns += start - last_end; covered_ns += end - start;
            if (values.size() == 3) { read += values[0]; write += values[1]; } total += values.back(); ++accepted; }
        last_end = end;
    }
};
void add_final_sample(Totals& totals, size_t index, uint64_t start, uint64_t end,
                      const std::vector<double>& values, size_t& discarded_guard_samples) {
    if (index == 0) {
        require(discarded_guard_samples == 0 && totals.accepted == 0 && totals.last_end == 0,
                "Only the one initial guard can be discarded");
        ++discarded_guard_samples; return; // Entire documented first-sample outlier is excluded.
    }
    require(discarded_guard_samples == 1 && index == totals.accepted + 1,
            "Every post-guard sample must be accounted for exactly once in order");
    totals.add(start, end, values, false); // No post-guard timestamp exception or overlap tolerance.
}
struct FinalTime { uint64_t start, end; };
void stable_timestamp_gate(FinalTime expected, FinalTime actual) {
    require(expected.start == actual.start && expected.end == actual.end, "Stopped object timestamp mapping changed during finalization");
}
bool accepted_timestamp_gate(size_t index, FinalTime expected, FinalTime actual, size_t prefix = std::numeric_limits<size_t>::max()) {
    // The predeclared entire guard0 is never a byte total or time endpoint.
    if (index != 0 && index < prefix) stable_timestamp_gate(expected, actual);
    return expected.start == actual.start && expected.end == actual.end;
}
struct Host {
    CUpti_Profiler_Host_Object* object = nullptr; std::vector<uint8_t> config; std::string chosen_set;
    ~Host() { if (object) { PARAM(CUpti_Profiler_Host_Deinitialize_Params, p); p.pHostObject = object; cuptiProfilerHostDeinitialize(&p); } }
    void init(const std::string& chip, std::vector<const char*> names, const uint8_t* availability) {
        std::string api_chip = chip; std::transform(api_chip.begin(), api_chip.end(), api_chip.begin(), [](unsigned char c) { return std::toupper(c); });
        PARAM(CUpti_Profiler_Host_GetSupportedChips_Params, chips); CALL(cuptiProfilerHostGetSupportedChips(&chips));
        std::cout << "{\"type\":\"supported_chips\",\"chips\":[";
        for (size_t i = 0; i < chips.numChips; ++i) { if (i) std::cout << ','; std::cout << quoted(chips.ppChipNames[i]); }
        std::cout << "]}\n";
        PARAM(CUpti_Profiler_Host_GetSinglePassSets_Params, sets); sets.pChipName = api_chip.c_str();
        CALL(cuptiProfilerHostGetSinglePassSets(&sets)); std::vector<const char*> set_names(sets.numOfSinglePassSets);
        sets.ppSinglePassSets = set_names.data(); CALL(cuptiProfilerHostGetSinglePassSets(&sets));
        for (const char* name : set_names) {
            PARAM(CUpti_Profiler_Host_GetMetricsInSinglePassSet_Params, list); list.pChipName = api_chip.c_str(); list.pSinglePassSetName = name;
            CALL(cuptiProfilerHostGetMetricsInSinglePassSet(&list)); require(list.metricsBufferSize <= MAX_IMAGE, "Metric metadata too large");
            std::vector<uint8_t> data(list.metricsBufferSize); std::vector<size_t> indices(list.numOfMetricsInSinglePassSet);
            list.pMetricsBuffer = data.data(); list.pMetricsIndicesBuffer = indices.data(); CALL(cuptiProfilerHostGetMetricsInSinglePassSet(&list));
            std::cout << "{\"type\":\"single_pass_set\",\"name\":" << quoted(name) << ",\"dram_metrics\":["; bool first = true;
            for (size_t offset : indices) { require(offset < data.size(), "Invalid metric metadata offset");
                std::string metric(reinterpret_cast<const char*>(data.data() + offset)); if (metric.rfind("dram__", 0) == 0) {
                    if (!first) std::cout << ',';
                    std::cout << quoted(metric); first = false; } }
            std::cout << "]}\n";
            bool contains = true; for (const char* wanted : names) { bool found = false;
                for (size_t offset : indices) { require(offset < data.size(), "Invalid metric metadata offset");
                    // Single-pass lists use metric bases; requested .sum is a rollup, not a different counter.
                    std::string base(wanted); base = base.substr(0, base.find('.'));
                    std::string listed(reinterpret_cast<const char*>(data.data() + offset));
                    if (base == listed || wanted == listed) found = true; }
                contains = contains && found; }
            if (contains) { chosen_set = name; break; }
        }
        // Lists contain base metrics, and derived byte counters may be absent. NULL
        // uses the supported scheduler, as NVIDIA's installed sample does. The
        // resulting config must still have exactly one pass; no multiplexing.
        PARAM(CUpti_Profiler_Host_Initialize_Params, init); init.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
        init.pChipName = api_chip.c_str(); init.pCounterAvailabilityImage = availability;
        init.pSinglePassMetricSetName = chosen_set.empty() ? nullptr : chosen_set.c_str(); CALL(cuptiProfilerHostInitialize(&init)); object = init.pHostObject;
        for (const char* name : names) { PARAM(CUpti_Profiler_Host_GetMetricProperties_Params, prop); prop.pHostObject = object; prop.pMetricName = name;
            CALL(cuptiProfilerHostGetMetricProperties(&prop)); require(prop.metricType == CUPTI_METRIC_TYPE_COUNTER, "Metric is not a cumulative counter");
            require(prop.pDimUnit && std::string(prop.pDimUnit) == "byte", "Metric units are not bytes");
            require(prop.metricCollectionScope == CUPTI_METRIC_COLLECTION_SCOPE_DEVICE, "Metric is not device-wide");
            std::cout << "{\"type\":\"metric\",\"name\":" << quoted(name) << ",\"unit\":" << quoted(prop.pDimUnit)
                << ",\"description\":" << quoted(prop.pDescription ? prop.pDescription : "") << ",\"scope\":\"device\"}\n";
        }
        PARAM(CUpti_Profiler_Host_ConfigAddMetrics_Params, add); add.pHostObject = object; add.ppMetricNames = names.data(); add.numMetrics = names.size();
        CALL(cuptiProfilerHostConfigAddMetrics(&add)); PARAM(CUpti_Profiler_Host_GetConfigImageSize_Params, size); size.pHostObject = object;
        CALL(cuptiProfilerHostGetConfigImageSize(&size)); require(size.configImageSize <= MAX_IMAGE, "Config image too large"); config.resize(size.configImageSize);
        PARAM(CUpti_Profiler_Host_GetConfigImage_Params, image); image.pHostObject = object; image.configImageSize = config.size(); image.pConfigImage = config.data();
        CALL(cuptiProfilerHostGetConfigImage(&image)); PARAM(CUpti_Profiler_Host_GetNumOfPasses_Params, passes);
        passes.configImageSize = config.size(); passes.pConfigImage = config.data(); CALL(cuptiProfilerHostGetNumOfPasses(&passes)); pass_gate(passes.numOfPasses);
        std::cout << "{\"type\":\"config\",\"chip\":" << quoted(chip) << ",\"single_pass_set\":" << quoted(chosen_set)
            << ",\"num_passes\":" << passes.numOfPasses << ",\"config_bytes\":" << config.size()
            << ",\"availability_verified_on_device\":" << (availability ? "true" : "false") << "}\n";
    }
};
void inherited_lease(int fd, const std::string& path, int mode) {
    char target[4096]; std::string link = "/proc/self/fd/" + std::to_string(fd); auto n = readlink(link.c_str(), target, sizeof(target));
    require(n > 0 && std::string(target, n) == path, "Missing root-inherited canonical lease FD");
    // The OFD must already own this mode. A separate FD must be blocked by it.
    require(flock(fd, mode | LOCK_NB) == 0, "Inherited lease cannot be retained"); int probe = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    require(probe >= 0, "Lease verification open failed"); int result = flock(probe, LOCK_EX | LOCK_NB); close(probe);
    require(result != 0, "Inherited lab/GPU lease is not actually held");
}
std::set<unsigned> parse_pids(const std::string& text) { std::set<unsigned> result; std::istringstream in(text); std::string p;
    while (std::getline(in, p, ',')) { require(!p.empty() && p.find_first_not_of("0123456789") == std::string::npos, "Bad expected owner PID");
        result.insert(std::stoul(p)); } require(!result.empty(), "Declare expected workload PIDs"); return result; }
void owners(nvmlDevice_t device, const std::set<unsigned>& allowed) {
    for (auto query : {nvmlDeviceGetComputeRunningProcesses_v3, nvmlDeviceGetGraphicsRunningProcesses_v3}) {
    unsigned count = 0; auto result = query(device, &count, nullptr);
    require(result == NVML_SUCCESS || result == NVML_ERROR_INSUFFICIENT_SIZE, "Cannot enumerate device owners");
    require(count <= 64, "Too many compute owners"); std::vector<nvmlProcessInfo_t> ps(count);
    if (count) { nvcheck(query(device, &count, ps.data()));
        for (unsigned i = 0; i < count; ++i) {
            if (!allowed.count(ps[i].pid)) {
                std::ifstream status("/proc/" + std::to_string(ps[i].pid) + "/comm");
                std::string name; std::getline(status, name);
                std::cout << "{\"type\":\"unexpected_owner\",\"pid\":" << ps[i].pid
                    << ",\"owner_type\":" << quoted(query == nvmlDeviceGetComputeRunningProcesses_v3 ? "C" : "G")
                    << ",\"name\":" << quoted(name) << ",\"monotonic_ns\":" << mono() << "}\n" << std::flush;
                require(false, "Unexpected GPU owner PID=" + std::to_string(ps[i].pid) + "; device-wide bytes not attributable");
            }
        } }
    }
}
struct Target {
    CUpti_PmSampling_Object* object = nullptr; bool started = false, nvml = false, profiler = false;
    ~Target() { if (started) { PARAM(CUpti_PmSampling_Stop_Params, p); p.pPmSamplingObject = object; cuptiPmSamplingStop(&p); }
        if (object) { PARAM(CUpti_PmSampling_Disable_Params, p); p.pPmSamplingObject = object; cuptiPmSamplingDisable(&p); }
        if (profiler) { PARAM(CUpti_Profiler_DeInitialize_Params, p); cuptiProfilerDeInitialize(&p); } if (nvml) nvmlShutdown(); }
};
void collect(const std::string& chip, bool total_only, int physical, int lab_fd, int gpu_fd, const std::string& owner_pids, double seconds, const std::string& output) {
    require(physical >= 0 && physical < 6 && seconds > 0 && seconds <= 745 && std::isfinite(seconds), "Pilot excludes GPU6 and allows at most745 sampling seconds at10ms");
    inherited_lease(lab_fd, LAB + "lease.lock", LOCK_SH); inherited_lease(gpu_fd, LAB + "gpu-leases/" + UUIDS[physical] + ".lock", LOCK_EX);
    std::ifstream lab_state(LAB + "state.json"); std::string state((std::istreambuf_iterator<char>(lab_state)), {});
    require(std::regex_search(state, std::regex("\"active_lab_jobs\"\\s*:\\s*\\[\\s*\\]")), "Lab active-job list missing or nonempty");
    require(std::filesystem::is_directory(output), "Create a new owned pilot output directory before launch");
    const char* visible = getenv("CUDA_VISIBLE_DEVICES"); require(visible && std::string(visible) == UUIDS[physical], "Set CUDA_VISIBLE_DEVICES to exactly the selected canonical UUID");
    auto allowed = parse_pids(owner_pids); allowed.insert(getpid()); rss_gate(); Target target;
    nvcheck(nvmlInit_v2()); target.nvml = true; nvmlDevice_t device; nvcheck(nvmlDeviceGetHandleByUUID(UUIDS[physical], &device));
    unsigned index = 0; nvcheck(nvmlDeviceGetIndex(device, &index)); require(index == unsigned(physical), "NVML physical index changed"); owners(device, allowed);
    nvmlMemory_t before{}, after{}; nvcheck(nvmlDeviceGetMemoryInfo(device, &before));
    require(cuInit(0) == CUDA_SUCCESS, "cuInit failed"); int device_count = 0; require(cuDeviceGetCount(&device_count) == CUDA_SUCCESS && device_count == 1, "Expected exactly one CUDA-visible GPU");
    CUdevice cuda_device; require(cuDeviceGet(&cuda_device, 0) == CUDA_SUCCESS, "CUDA device lookup failed"); CUuuid actual{};
    require(cuDeviceGetUuid_v2(&actual, cuda_device) == CUDA_SUCCESS, "CUDA UUID lookup failed");
    std::ostringstream uuid; uuid << "GPU-" << std::hex << std::setfill('0'); for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) uuid << '-';
        uuid << std::setw(2) << unsigned(static_cast<unsigned char>(actual.bytes[i])); }
    require(uuid.str() == UUIDS[physical], "CUDA/NVML UUID mapping differs");
    int driver = 0; require(cuDriverGetVersion(&driver) == CUDA_SUCCESS, "CUDA driver version lookup failed");
    PARAM(CUpti_Profiler_Initialize_Params, init); CALL(cuptiProfilerInitialize(&init)); target.profiler = true;
    PARAM(CUpti_Device_GetChipName_Params, chip_name); chip_name.deviceIndex = 0; CALL(cuptiDeviceGetChipName(&chip_name));
    std::string actual_chip = chip_name.pChipName; std::transform(actual_chip.begin(), actual_chip.end(), actual_chip.begin(), [](unsigned char c) { return std::tolower(c); });
    require(chip == actual_chip, "Requested chip does not match selected CUDA device");
    PARAM(CUpti_PmSampling_GetCounterAvailability_Params, availability); availability.deviceIndex = 0;
    CALL(cuptiPmSamplingGetCounterAvailability(&availability)); require(availability.counterAvailabilityImageSize <= MAX_IMAGE, "Availability image too large");
    std::vector<uint8_t> avail(availability.counterAvailabilityImageSize); availability.pCounterAvailabilityImage = avail.data();
    CALL(cuptiPmSamplingGetCounterAvailability(&availability)); Host host; auto names = metrics(chip, total_only); host.init(chip, names, avail.data());
    rss_gate();
    { Archive a(output + "/availability.bin", avail); Archive c(output + "/config.bin", host.config); a.save(); c.save(); }
    PARAM(CUpti_PmSampling_Enable_Params, enable); enable.deviceIndex = 0; CALL(cuptiPmSamplingEnable(&enable)); target.object = enable.pPmSamplingObject;
    PARAM(CUpti_PmSampling_SetConfig_Params, config); config.pPmSamplingObject = target.object; config.pConfig = host.config.data(); config.configSize = host.config.size();
    config.hardwareBufferSize = HW_BUFFER; config.samplingInterval = PERIOD_NS; config.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
    config.hwBufferAppendMode = CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_OLDEST; CALL(cuptiPmSamplingSetConfig(&config));
    PARAM(CUpti_PmSampling_GetCounterDataSize_Params, size); size.pPmSamplingObject = target.object; size.pMetricNames = names.data(); size.numMetrics = names.size(); size.maxSamples = MAX_SAMPLES;
    CALL(cuptiPmSamplingGetCounterDataSize(&size)); require(size.counterDataSize + host.config.size() + avail.size() <= MAX_IMAGE, "Host counter images exceed 256 MiB");
    std::vector<uint8_t> image(size.counterDataSize); Archive raw(output + "/counter-image.bin", image);
    PARAM(CUpti_PmSampling_CounterDataImage_Initialize_Params, counter_init);
    counter_init.pPmSamplingObject = target.object; counter_init.pCounterData = image.data(); counter_init.counterDataSize = image.size(); CALL(cuptiPmSamplingCounterDataImageInitialize(&counter_init));
    rss_gate();
    nvcheck(nvmlDeviceGetMemoryInfo(device, &after)); require(after.used <= before.used + 32 * MiB, "Setup device-memory delta exceeds 32 MiB; workload must be paused during setup");
    std::cout << "{\"type\":\"target\",\"uuid\":" << quoted(UUIDS[physical]) << ",\"physical_index\":" << physical << ",\"cuda_ordinal\":0,\"driver_api_version\":" << driver
        << ",\"hardware_buffer_bytes\":" << HW_BUFFER << ",\"counter_image_bytes\":" << image.size() << ",\"setup_device_used_before\":" << before.used
        << ",\"setup_device_used_after\":" << after.used << ",\"period_ns\":" << PERIOD_NS << ",\"trigger\":\"GPU_TIME_INTERVAL\",\"append\":\"KEEP_OLDEST\"}\n";
    anchor("before_start"); PARAM(CUpti_PmSampling_Start_Params, start); start.pPmSamplingObject = target.object; CALL(cuptiPmSamplingStart(&start)); target.started = true;
    nvcheck(nvmlDeviceGetMemoryInfo(device, &after)); require(after.used <= before.used + 32 * MiB, "Start device-memory delta exceeds 32 MiB");
    auto begun = mono(), deadline = begun + uint64_t(seconds * 1e9); Totals sums; size_t cursor = 0; bool stopped = false, ready = false; uint64_t drain_deadline = 0; size_t pending = 0, decode_batch = 0;
    uint64_t previous_observed_end = 0;
    std::vector<std::vector<double>> observed_metrics;
    std::cout << "{\"type\":\"sampling_started\",\"monotonic_ns\":" << begun << "}\n" << std::flush;
    while (true) {
        if (!stopped && (interrupted || mono() >= deadline)) { PARAM(CUpti_PmSampling_Stop_Params, stop); stop.pPmSamplingObject = target.object;
            CALL(cuptiPmSamplingStop(&stop)); target.started = false; stopped = true; drain_deadline = mono() + 2000000000; anchor("after_stop"); }
        PARAM(CUpti_PmSampling_DecodeData_Params, decode); decode.pPmSamplingObject = target.object; decode.pCounterDataImage = image.data(); decode.counterDataImageSize = image.size();
        CUptiResult result = cuptiPmSamplingDecodeData(&decode); std::cout << "{\"type\":\"decode\",\"monotonic_ns\":" << mono() << ",\"return_code\":" << int(result)
            << ",\"overflow\":" << int(decode.overflow) << ",\"stop_reason\":" << int(decode.decodeStopReason) << "}\n";
        CALL(result); decode_gate(decode.overflow, decode.decodeStopReason);
        PARAM(CUpti_PmSampling_GetCounterDataInfo_Params, info); info.pCounterDataImage = image.data(); info.counterDataImageSize = image.size(); CALL(cuptiPmSamplingGetCounterDataInfo(&info));
        require(info.numCompletedSamples >= cursor && info.numCompletedSamples <= info.numPopulatedSamples && info.numPopulatedSamples <= info.numTotalSamples, "Invalid counter sample accounting");
        pending = info.numPopulatedSamples - info.numCompletedSamples;
        std::cout << "{\"type\":\"counter_info\",\"total_slots\":" << info.numTotalSamples << ",\"populated_samples\":" << info.numPopulatedSamples
            << ",\"completed_samples\":" << info.numCompletedSamples << ",\"evaluated_cursor_before\":" << cursor << "}\n";
        anchor("decode_batch_before_evaluation"); ++decode_batch;
        uint64_t current_mapping_previous_start = 0, current_mapping_previous_end = 0;
        bool previous_requeried = false;
        if (cursor && cursor < info.numCompletedSamples) {
            PARAM(CUpti_PmSampling_CounterData_GetSampleInfo_Params, previous);
            previous.pPmSamplingObject = target.object; previous.pCounterDataImage = image.data();
            previous.counterDataImageSize = image.size(); previous.sampleIndex = cursor - 1;
            CUptiResult previous_result = cuptiPmSamplingCounterDataGetSampleInfo(&previous);
            std::cout << "{\"type\":\"previous_boundary_requery\",\"decode_batch\":" << decode_batch
                << ",\"index\":" << cursor - 1 << ",\"return_code\":" << int(previous_result)
                << ",\"original_observed_end_cpu_ns\":" << previous_observed_end
                << ",\"current_converted_start_cpu_ns\":" << previous.startTimestamp
                << ",\"current_converted_end_cpu_ns\":" << previous.endTimestamp << "}\n" << std::flush;
            CALL(previous_result); previous_requeried = true;
            current_mapping_previous_start = previous.startTimestamp; current_mapping_previous_end = previous.endTimestamp;
        }
        for (; cursor < info.numCompletedSamples; ++cursor) { PARAM(CUpti_PmSampling_CounterData_GetSampleInfo_Params, sample); sample.pPmSamplingObject = target.object;
            sample.pCounterDataImage = image.data(); sample.counterDataImageSize = image.size(); sample.sampleIndex = cursor; CALL(cuptiPmSamplingCounterDataGetSampleInfo(&sample));
            std::vector<double> values(names.size()); PARAM(CUpti_Profiler_Host_EvaluateToGpuValues_Params, eval); eval.pHostObject = host.object;
            eval.pCounterDataImage = image.data(); eval.counterDataImageSize = image.size(); eval.rangeIndex = cursor; eval.ppMetricNames = names.data(); eval.numMetrics = names.size(); eval.pMetricValues = values.data();
            CALL(cuptiProfilerHostEvaluateToGpuValues(&eval));
            NVPW_PeriodicSampler_CounterData_GetSampleTime_Params stored{};
            stored.structSize = NVPW_PeriodicSampler_CounterData_GetSampleTime_Params_STRUCT_SIZE;
            stored.pCounterDataImage = image.data(); stored.rangeIndex = cursor;
            NVPA_Status stored_result = NVPW_PeriodicSampler_CounterData_GetSampleTime(&stored);
            std::cout << "{\"type\":\"sample_observation\",\"index\":" << cursor
                << ",\"decode_batch\":" << decode_batch << ",\"completed_samples\":" << info.numCompletedSamples
                << ",\"start_cpu_ns\":" << sample.startTimestamp << ",\"end_cpu_ns\":" << sample.endTimestamp
                << ",\"previous_observed_end_cpu_ns\":" << previous_observed_end
                << ",\"nonpositive\":" << (sample.endTimestamp <= sample.startTimestamp ? "true" : "false")
                << ",\"overlap_with_original_previous\":" << (previous_observed_end && sample.startTimestamp < previous_observed_end ? "true" : "false")
                << ",\"uint64_max\":" << (sample.startTimestamp == UINT64_MAX || sample.endTimestamp == UINT64_MAX ? "true" : "false")
                << ",\"previous_requeried\":" << (previous_requeried ? "true" : "false")
                << ",\"current_mapping_previous_start_cpu_ns\":" << current_mapping_previous_start
                << ",\"current_mapping_previous_end_cpu_ns\":" << current_mapping_previous_end
                << ",\"stored_timestamp_return_code\":" << int(stored_result)
                << ",\"stored_start_ns\":" << stored.timestampStart << ",\"stored_end_ns\":" << stored.timestampEnd
                << ",\"stored_domain\":\"NVPW image values; not substituted for CPU timestamps\",\"metric_values_bytes\":[";
            for (size_t i = 0; i < values.size(); ++i) { if (i) std::cout << ','; std::cout << values[i]; }
            std::cout << "]}\n" << std::flush;
            require(stored_result == NVPA_STATUS_SUCCESS, "Stored timestamp diagnostic API failed");
            // Online converted endpoints are observations, never combined across calibration epochs.
            observed_metrics.push_back(values); previous_observed_end = sample.endTimestamp;
        }
        if (!ready && cursor) { nvcheck(nvmlDeviceGetMemoryInfo(device, &after));
            require(after.used <= before.used + 32 * MiB, "Guard device-memory delta exceeds 32 MiB");
            anchor("ready_after_observed_guard"); ready = true;
            std::cout << "{\"type\":\"ready\",\"monotonic_ns\":" << mono() << ",\"guard_completed_samples\":" << cursor
                << ",\"device_used_after_guard\":" << after.used
                << ",\"first_sample_discard\":true,\"whole_training_rate_available\":false}\n" << std::flush; }
        owners(device, allowed); rss_gate();
        if (stopped && decode.decodeStopReason == CUPTI_PM_SAMPLING_DECODE_STOP_REASON_END_OF_RECORDS) break;
        require(!stopped || mono() < drain_deadline, "Stop drain did not finish within two seconds");
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    require(stopped && !target.started && pending == 0, "Finalization requires Stop and complete drain");
    require(cursor && cursor == observed_metrics.size(), "Incomplete observed metric accounting");
    constexpr size_t trailing_guard_samples = 1000; // Prospectively exclude the newest ten seconds at10ms.
    require(cursor > trailing_guard_samples + 1, "Insufficient complete samples beyond both predeclared guards");
    size_t prefix = cursor - trailing_guard_samples;
    auto finalized_begin = mono(); std::vector<uint8_t> before_final = image;
    { Archive proof(output + "/counter-image-before-final.bin", before_final); proof.save(); }
    std::cout << "{\"type\":\"finalization_begin\",\"completed_samples\":" << cursor
        << ",\"accepted_prefix_samples\":" << prefix << ",\"trailing_guard_samples\":" << trailing_guard_samples
        << ",\"monotonic_ns\":" << finalized_begin << ",\"realtime_ns\":" << clock_ns(CLOCK_REALTIME)
        << ",\"sampling_stopped\":true,\"complete_drain\":true,\"further_decode_calls\":0}\n" << std::flush;
    auto query_time = [&](size_t index) {
        PARAM(CUpti_PmSampling_CounterData_GetSampleInfo_Params, p); p.pPmSamplingObject = target.object;
        p.pCounterDataImage = image.data(); p.counterDataImageSize = image.size(); p.sampleIndex = index;
        CALL(cuptiPmSamplingCounterDataGetSampleInfo(&p)); return FinalTime{p.startTimestamp, p.endTimestamp};
    };
    std::vector<FinalTime> final_times; final_times.reserve(cursor);
    for (size_t index = 0; index < cursor; ++index) {
        auto p = query_time(index); final_times.push_back(p);
        std::cout << "{\"type\":\"final_timestamp_snapshot\",\"index\":" << index
            << ",\"start_cpu_ns\":" << p.start << ",\"end_cpu_ns\":" << p.end << "}\n";
    }
    auto verify_mapping = [&](const char* stage) {
        bool guard0_stable = true, tail_stable = true;
        for (size_t index = 0; index < cursor; ++index) {
            auto p = query_time(index);
            if (p.start != final_times[index].start || p.end != final_times[index].end) {
                std::cout << "{\"type\":" << quoted(index == 0 ? "discarded_guard_timestamp_change" : index >= prefix ? "discarded_tail_timestamp_change" : "final_timestamp_instability") << ",\"stage\":" << quoted(stage)
                    << ",\"index\":" << index << ",\"snapshot_start_cpu_ns\":" << final_times[index].start
                    << ",\"snapshot_end_cpu_ns\":" << final_times[index].end
                    << ",\"requery_start_cpu_ns\":" << p.start << ",\"requery_end_cpu_ns\":" << p.end << "}\n" << std::flush;
            }
            bool stable = accepted_timestamp_gate(index, final_times[index], p, prefix);
            if (index >= prefix) tail_stable = tail_stable && stable;
            if (index == 0) guard0_stable = stable;
        }
        std::cout << "{\"type\":\"final_timestamp_stability\",\"stage\":" << quoted(stage)
            << ",\"samples_requeried\":" << cursor
            << ",\"all_bit_exact\":" << (guard0_stable && tail_stable ? "true" : "false")
            << ",\"all_prefix_bit_exact\":" << (guard0_stable ? "true" : "false")
            << ",\"accepted_prefix_samples\":" << prefix << ",\"trailing_guard_samples\":" << trailing_guard_samples
            << ",\"trailing_guard_included_in_time_or_bytes\":false"
            << ",\"all_accepted_samples_bit_exact\":true,\"accepted_samples_requeried\":" << prefix - 1
            << ",\"guard0_bit_exact\":" << (guard0_stable ? "true" : "false")
            << ",\"guard0_included_in_time_or_bytes\":false}\n" << std::flush;
    };
    // No Decode or cuptiGetTimestamp call occurs in this immutable-image finalization scope.
    verify_mapping("before_metrics"); size_t discarded_guard_samples = 0;
    for (size_t index = 0; index < cursor; ++index) {
        std::vector<double> values(names.size()); PARAM(CUpti_Profiler_Host_EvaluateToGpuValues_Params, eval);
        eval.pHostObject = host.object; eval.pCounterDataImage = image.data(); eval.counterDataImageSize = image.size();
        eval.rangeIndex = index; eval.ppMetricNames = names.data(); eval.numMetrics = names.size(); eval.pMetricValues = values.data();
        CALL(cuptiProfilerHostEvaluateToGpuValues(&eval));
        auto p = final_times[index];
        std::cout << "{\"type\":\"final_sample_before_validation\",\"index\":" << index
            << ",\"start_cpu_ns\":" << p.start << ",\"end_cpu_ns\":" << p.end
            << ",\"previous_accepted_end_cpu_ns\":" << sums.last_end
            << ",\"nonpositive\":" << (p.end <= p.start ? "true" : "false")
            << ",\"overlap_with_original_previous\":" << (sums.last_end && p.start < sums.last_end ? "true" : "false")
            << ",\"metric_values_match_online\":" << (values == observed_metrics[index] ? "true" : "false")
            << ",\"metric_values_bytes\":[";
        for (size_t i = 0; i < values.size(); ++i) { if (i) std::cout << ','; std::cout << values[i]; }
        std::cout << "]}\n" << std::flush;
        require(values == observed_metrics[index], "Completed sample metric values changed across finalization");
        if (index != 0) for (double value : values) require(std::isfinite(value) && value >= 0, "Invalid raw DRAM/PCIe byte counter");
        require(values.size() == 1 || values.size() == 5, "Unexpected raw DRAM/PCIe metric count");
        std::vector<double> dram(values.begin(), values.begin() + (values.size() == 1 ? 1 : 3));
        if (index < prefix) add_final_sample(sums, index, p.start, p.end, dram, discarded_guard_samples);
        std::cout << "{\"type\":\"sample\",\"index\":" << index << ",\"start_cpu_ns\":" << p.start
            << ",\"end_cpu_ns\":" << p.end << ",\"discard_first\":" << (index == 0 ? "true" : "false") << ",\"discard_tail\":" << (index >= prefix ? "true" : "false") << ",\"metric_values_bytes\":[";
        for (size_t i = 0; i < values.size(); ++i) { if (i) std::cout << ','; std::cout << values[i]; }
        std::cout << "]}\n";
    }
    verify_mapping("after_metrics");
    require(discarded_guard_samples == 1 && sums.accepted + discarded_guard_samples == prefix,
            "Exactly guard0 and the predeclared1000 complete trailing samples are excluded");
    require(image == before_final, "Counter image changed during finalization");
    std::cout << "{\"type\":\"finalization_end\",\"monotonic_ns\":" << mono()
        << ",\"counter_image_unchanged\":true,\"all_metric_values_match_online\":true,\"strict_final_intervals_valid\":true}\n" << std::flush;
    rss_gate(); require(sums.accepted && sums.covered_ns, "No accepted complete samples");
    raw.save(); PARAM(CUpti_PmSampling_Disable_Params, disable); disable.pPmSamplingObject = target.object;
    CALL(cuptiPmSamplingDisable(&disable)); target.object = nullptr;
    std::cout << "{\"type\":\"sampling_disabled\",\"success\":true}\n" << std::flush;
    require(std::cout.good(), "JSONL evidence output failed");
    std::cout << "{\"type\":\"summary\",\"status\":\"covered_intervals_only\",\"accepted_samples\":" << sums.accepted << ",\"covered_ns\":" << sums.covered_ns
        << ",\"raw_completed_samples\":" << cursor << ",\"accepted_prefix_samples\":" << prefix
        << ",\"trailing_guard_samples\":" << trailing_guard_samples
        << ",\"trailing_guard_included_in_time_or_bytes\":false"
        << ",\"gap_ns\":" << sums.gaps_ns << ",\"discarded_guard_samples\":" << discarded_guard_samples << ",\"read_bytes\":" << (total_only ? "null" : std::to_string(sums.read))
        << ",\"write_bytes\":" << (total_only ? "null" : std::to_string(sums.write)) << ",\"total_bytes\":" << sums.total
        << ",\"covered_dram_gb_s\":" << sums.total / double(sums.covered_ns)
        << ",\"incomplete_trailing_samples\":" << pending
        << ",\"whole_update_dram_gb_s\":null,\"six_gpu_training_dram_gb_s\":null,\"roi_edges_unverified\":true}\n";
}
void self_test() {
    int count = 0; auto rejected = [&](auto fn) { bool failed = false; try { fn(); } catch (const std::exception&) { failed = true; } require(failed, "Self-test expected rejection"); ++count; };
    pass_gate(1); rejected([] { pass_gate(2); }); rejected([] { pass_gate(0); });
    decode_gate(0, CUPTI_PM_SAMPLING_DECODE_STOP_REASON_END_OF_RECORDS); rejected([] { decode_gate(1, CUPTI_PM_SAMPLING_DECODE_STOP_REASON_OTHER); });
    rejected([] { decode_gate(0, CUPTI_PM_SAMPLING_DECODE_STOP_REASON_COUNTER_DATA_FULL); });
    Totals t; t.add(1, 2, {2, 3, 5}, true); t.add(2, 4, {2, 3, 5}, false); t.add(5, 6, {7}, false);
    require(t.total == 12 && t.covered_ns == 3 && t.gaps_ns == 1 && t.accepted == 2, "Aggregation does not preserve complete coverage");
    rejected([&] { t.add(5, 7, {1}, false); }); rejected([] { Totals x; x.add(1, 1, {1}, false); });
    rejected([] { Totals x; x.add(1, 2, {-1}, false); }); rejected([] { Totals x; x.add(1, 2, {NAN}, false); });
    rejected([] { Totals x; x.add(1, 2, {2, 3, 9}, false); });
    require(std::string(metrics("gb202", false)[0]) == "dram__bytes_op_read.sum" && std::string(metrics("ad102", false)[0]) == "dram__bytes_read.sum", "Architecture mapping incorrect");
    rejected([] { metrics("unknown", false); });
    cpu_gate(3, 2, true); cpu_gate(32, 2, true);
    rejected([] { cpu_gate(33, 2, true); }); rejected([] { cpu_gate(3, 3, true); }); rejected([] { cpu_gate(3, 2, false); });
    stable_timestamp_gate({1, 2}, {1, 2});
    rejected([] { stable_timestamp_gate({1, 2}, {1, 3}); });
    rejected([] { stable_timestamp_gate({1, 2}, {0, 2}); });
    require(!accepted_timestamp_gate(0, {9, 3}, {12, 3}), "Changed excluded guard must be reported truthfully");
    require(accepted_timestamp_gate(1, {1, 2}, {1, 2}), "Credited stable sample must pass");
    rejected([] { accepted_timestamp_gate(1, {1, 2}, {2, 2}); });
    rejected([] { accepted_timestamp_gate(2, {1, 2}, {1, 3}); });
    require(!accepted_timestamp_gate(1001, {1, 2}, {1, 3}, 1001), "Excluded tail change must be recorded truthfully");
    rejected([] { accepted_timestamp_gate(1000, {1, 2}, {1, 3}, 1001); });
    Totals guarded; size_t discarded = 0;
    add_final_sample(guarded, 0, 9, 3, {7}, discarded);
    require(discarded == 1 && guarded.accepted == 0 && guarded.last_end == 0 && guarded.total == 0 && guarded.covered_ns == 0,
            "Invalid guard0 must contribute no timestamp or bytes");
    add_final_sample(guarded, 1, 10, 20, {2, 3, 5}, discarded);
    require(guarded.accepted == 1 && guarded.total == 5 && guarded.covered_ns == 10 && guarded.gaps_ns == 0,
            "First valid post-guard accounting differs");
    rejected([] { Totals x; size_t d = 0; add_final_sample(x, 1, 1, 2, {1}, d); });
    rejected([] { Totals x; size_t d = 0; add_final_sample(x, 0, 9, 3, {1}, d); add_final_sample(x, 1, 4, 4, {1}, d); });
    rejected([] { Totals x; size_t d = 0; add_final_sample(x, 0, 9, 3, {1}, d); add_final_sample(x, 2, 4, 5, {1}, d); });
    rejected([] { Totals x; size_t d = 0; add_final_sample(x, 0, 9, 3, {1}, d); add_final_sample(x, 0, 4, 5, {1}, d); });
    rejected([] { Totals x; size_t d = 0; add_final_sample(x, 0, 9, 3, {1}, d); add_final_sample(x, 1, 4, 5, {1}, d); add_final_sample(x, 2, 6, 5, {1}, d); });
    rejected([] { Totals x; size_t d = 0; add_final_sample(x, 0, 9, 3, {1}, d); add_final_sample(x, 1, 4, 6, {1}, d); add_final_sample(x, 2, 5, 7, {1}, d); });
    std::cout << "{\"type\":\"self_test\",\"status\":\"passed\",\"rejection_cases\":" << count << ",\"gpu_calls\":0}\n";
}
int main(int argc, char** argv) {
    std::cout << std::setprecision(17); std::signal(SIGINT, signal_stop); std::signal(SIGTERM, signal_stop);
    try { require(argc >= 2, "Usage: --self-test | --offline CHIP [--total-only] | --collect CHIP PHYSICAL LAB_FD GPU_FD OWNER_PIDS SECONDS OUTPUT_DIRECTORY [--total-only]");
        std::string mode = argv[1]; bool total_only = argc > 2 && std::string(argv[argc - 1]) == "--total-only";
        if (mode == "--self-test") { self_test(); return 0; } library_provenance(); uint32_t version = 0; CALL(cuptiGetVersion(&version));
        std::cout << "{\"type\":\"api_version\",\"runtime\":" << version << ",\"headers\":" << CUPTI_API_VERSION << "}\n";
        if (mode == "--offline") { require(argc == 3 || (argc == 4 && total_only), "Offline arguments invalid"); Host host;
            host.init(argv[2], metrics(argv[2], total_only), nullptr); rss_gate(); return 0; }
        require(mode == "--collect" && (argc == 9 || (argc == 10 && total_only)), "Collect arguments invalid");
        collect(argv[2], total_only, std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]), argv[6], std::stod(argv[7]), argv[8]);
        return 0;
    } catch (const std::exception& error) { std::cout << "{\"type\":\"error\",\"capture_valid\":false,\"detail\":" << quoted(error.what()) << "}\n" << std::flush; return 1; }
}
