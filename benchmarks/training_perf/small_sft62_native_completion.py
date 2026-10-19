"""Native-thread actual CUDA-event queries; no event creation, fences or clock fit."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sysconfig

SOURCE = r'''
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cuda.h>
#include <array>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>
#include <time.h>
namespace py=pybind11;
static uint64_t now_ns() {
    timespec value{};
    if(clock_gettime(CLOCK_MONOTONIC,&value)) throw std::runtime_error("CLOCK_MONOTONIC failed");
    return uint64_t(value.tv_sec)*1000000000ULL+value.tv_nsec;
}
struct Row {
    CUevent event{};
    uint64_t lower=0,upper=0,first=0,last_before=0,last_after=0,gap=0,count=0,not_ready=0;
    unsigned error=0;
};
class Watch {
    CUcontext context{};
    size_t capacity;
    uint64_t period;
    std::mutex mutex,wait_mutex;
    std::condition_variable wake;
    std::vector<Row> rows;
    std::vector<size_t> active;
    std::unordered_set<uintptr_t> handles;
    std::atomic<bool> stop{false};
    std::atomic<unsigned> fatal{0};
    std::thread worker;
    static std::array<uint64_t,9> packed(const Row& row) {
        return {row.lower,row.upper,row.first,row.last_before,row.last_after,row.gap,row.count,row.not_ready,row.error};
    }
    void poll() {
        auto pushed=cuCtxPushCurrent(context);
        if(pushed!=CUDA_SUCCESS) {fatal=unsigned(pushed);return;}
        while(!stop.load()) {
            std::vector<std::pair<size_t,CUevent>> pending;
            {
                std::lock_guard<std::mutex> lock(mutex);
                for(auto index:active) pending.emplace_back(index,rows[index].event);
            }
            for(auto [index,event]:pending) {
                auto before=now_ns();
                CUresult status=cuEventQuery(event);
                auto after=now_ns();
                std::lock_guard<std::mutex> lock(mutex);
                auto& row=rows[index];
                if(!row.count) row.first=before;
                if(row.count) row.gap=std::max(row.gap,before-row.last_before);
                row.last_before=before;row.last_after=after;++row.count;
                if(status==CUDA_SUCCESS) row.upper=after;
                else if(status==CUDA_ERROR_NOT_READY) {row.lower=before;++row.not_ready;}
                else row.error=unsigned(status);
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                std::vector<size_t> waiting;
                for(auto index:active) if(!rows[index].upper&&!rows[index].error) waiting.push_back(index);
                active.swap(waiting);
            }
            std::unique_lock<std::mutex> wait_lock(wait_mutex);
            wake.wait_for(wait_lock,std::chrono::nanoseconds(period),[this]{return stop.load();});
        }
        CUcontext popped{};
        auto status=cuCtxPopCurrent(&popped);
        if(status!=CUDA_SUCCESS) fatal=unsigned(status);
    }
public:
    Watch(double interval,size_t maximum):capacity(maximum),period(uint64_t(interval*1e9)) {
        if(!(interval>0&&interval<=.01&&maximum>0&&maximum<=65536))
            throw std::invalid_argument("Bounded native completion observer required");
        auto status=cuCtxGetCurrent(&context);
        if(status!=CUDA_SUCCESS||!context) throw std::runtime_error("Already selected owned CUDA context required");
        rows.reserve(capacity);active.reserve(64);
        worker=std::thread([this]{poll();});
    }
    ~Watch() {if(worker.joinable()) close(0);}
    size_t add(uintptr_t handle,uint64_t before,uint64_t after) {
        std::lock_guard<std::mutex> lock(mutex);
        if(stop||fatal||!handle||!before||before>after||after>now_ns()||rows.size()>=capacity||handles.count(handle))
            throw std::invalid_argument("One distinct already recorded event and actual record brackets required");
        handles.insert(handle);
        Row row;row.event=reinterpret_cast<CUevent>(handle);row.lower=before;
        size_t index=rows.size();rows.push_back(row);active.push_back(index);return index;
    }
    std::vector<std::array<uint64_t,9>> snapshot(const std::vector<size_t>& indices) {
        std::lock_guard<std::mutex> lock(mutex);
        if(fatal) throw std::runtime_error("Native CUDA context/query thread failed: "+std::to_string(fatal.load()));
        std::vector<std::array<uint64_t,9>> result;
        for(auto index:indices) {
            const auto& row=rows.at(index);
            result.push_back(packed(row));
        }
        return result;
    }
    std::vector<std::pair<size_t,std::array<uint64_t,9>>> completed(const std::vector<size_t>& indices) {
        std::lock_guard<std::mutex> lock(mutex);
        if(fatal) throw std::runtime_error("Native CUDA context/query thread failed: "+std::to_string(fatal.load()));
        std::vector<std::pair<size_t,std::array<uint64_t,9>>> result;
        for(auto index:indices) {
            const auto& row=rows.at(index);
            if(row.upper||row.error) result.emplace_back(index,packed(row));
        }
        return result;
    }
    void close(double drain) {
        if(!(drain>=0&&drain<=1)) throw std::invalid_argument("Bounded host-only drain required");
        auto deadline=now_ns()+uint64_t(drain*1e9);
        while(!stop&&!fatal&&now_ns()<deadline) {
            {std::lock_guard<std::mutex> lock(mutex);if(active.empty()) break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        stop=true;wake.notify_all();if(worker.joinable()) worker.join();
    }
};
PYBIND11_MODULE(small_sft62_completion_ext,module) {
    py::class_<Watch>(module,"Watch")
      .def(py::init<double,size_t>())
      .def("add",&Watch::add)
      .def("snapshot",&Watch::snapshot)
      .def("completed",&Watch::completed)
      .def("close",&Watch::close,py::call_guard<py::gil_scoped_release>());
    module.def("clock_ns",&now_ns);
}
'''


def load(path):
    spec = importlib.util.spec_from_file_location('small_sft62_completion_ext', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(output):
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    packages = root/'benchmarks/.venv/lib/python3.12/site-packages'
    source = output/'completion.cpp'
    source.write_text(SOURCE)
    binary = output/('small_sft62_completion_ext'+sysconfig.get_config_var('EXT_SUFFIX'))
    command = [shutil.which('c++'), '-shared', '-std=c++17', '-pthread', '-fPIC', '-O2',
        '-MD', '-MF', str(output/'dependencies.d'), '-I'+sysconfig.get_paths()['include'],
        '-I'+str(packages/'torch/include'), '-I'+str(packages/'nvidia/cu13/include'),
        str(source), '-l:libcuda.so.1', '-o', str(binary)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    (output/'compile.stdout').write_text(result.stdout)
    (output/'compile.stderr').write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(result.stderr[-3000:])
    module = load(binary)
    import time
    before = time.monotonic_ns()
    actual = module.clock_ns()
    after = time.monotonic_ns()
    if not before <= actual <= after:
        raise ValueError('Native clock differs from Python CLOCK_MONOTONIC')
    dependencies = (output/'dependencies.d').read_text().replace('\\\n','').split(':',1)[1].split()
    report = dict(passed=True, extension=str(binary),
        extension_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(SOURCE.encode()).hexdigest(), command=command,
        dependencies_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in dependencies},
        GPU_calls=0, clock_bracket_verified=True,
        scope='CPU build/import and common host clock only. Actual CUDA event bounds/thread context/lifetime remain unqualified.')
    (output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    result = build(p.parse_args().output)
    print(json.dumps(dict(passed=True, extension=result['extension'], GPU_calls=0)))
