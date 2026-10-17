"""Private counter build: allow verified later children of initial compute owners."""
import json
from pathlib import Path
import subprocess

from common import sha, write

BASE = Path('/alex/gemma_swe_artifacts/rl_baselines_20261013/byte_collector_v2')
BUILD = BASE.with_name('byte_collector_v3')
OWNER_HELPER = r'''
struct ProcIdentity { unsigned parent = 0; uint64_t started = 0; };
ProcIdentity proc_identity(unsigned pid) {
    std::ifstream input("/proc/" + std::to_string(pid) + "/stat"); std::string text;
    std::getline(input, text); auto end = text.rfind(')');
    if (end == std::string::npos) return {};
    std::istringstream words(text.substr(end + 2)); std::vector<std::string> fields;
    std::string word; while (words >> word) fields.push_back(word);
    if (fields.size() < 20) return {};
    return {unsigned(std::stoul(fields[1])), std::stoull(fields[19])};
}
bool descendant_owner(unsigned pid, const std::map<unsigned,uint64_t>& roots) {
    std::set<unsigned> seen;
    while (pid && seen.size() < 64 && seen.insert(pid).second) {
        auto identity = proc_identity(pid); if (!identity.started) return false;
        auto found = roots.find(pid);
        if (found != roots.end()) return identity.started == found->second;
        pid = identity.parent;
    }
    return false;
}
void owner_self_test() {
    auto identity = proc_identity(getpid()); require(identity.started, "Self identity absent");
    std::map<unsigned,uint64_t> roots{{unsigned(getpid()),identity.started}};
    int child = fork(); require(child >= 0, "Ownership regression fork failed");
    if (!child) _exit(descendant_owner(getpid(), roots) ? 0 : 1);
    int state = 0; require(waitpid(child, &state, 0) == child && WIFEXITED(state) && WEXITSTATUS(state) == 0,
                          "Later owned descendant rejected");
    require(!descendant_owner(getpid(), {}), "Unowned process admitted");
    require(!descendant_owner(getpid(), {{unsigned(getpid()),identity.started+1}}), "Reused PID admitted");
    std::cout << "{\"type\":\"owner_self_test\",\"passed\":true,\"cases\":3,\"gpu_calls\":0}\n";
}
'''


def build():
    BUILD.mkdir(exist_ok=False)
    source = (BASE / 'collector.cpp').read_text()
    source = source.replace('#include <set>', '#include <set>\n#include <map>\n#include <sys/wait.h>')
    marker = 'void owners(nvmlDevice_t device, const std::set<unsigned>& allowed) {'
    assert source.count(marker) == 1
    source = source.replace(marker, OWNER_HELPER + '\n' + marker + '\n    static std::map<unsigned,uint64_t> compute_roots;')
    marker = 'for (unsigned i = 0; i < count; ++i) {\n            if (!allowed.count(ps[i].pid)) {'
    replacement = r'''for (unsigned i = 0; i < count; ++i) {
            unsigned pid = ps[i].pid;
            bool compute = query == nvmlDeviceGetComputeRunningProcesses_v3;
            if (compute && allowed.count(pid) && !compute_roots.count(pid)) {
                auto identity = proc_identity(pid); require(identity.started, "Missing initial compute owner identity");
                compute_roots[pid] = identity.started;
            }
            bool descendant = compute && !allowed.count(pid) && descendant_owner(pid, compute_roots);
            if (descendant) std::cout << "{\"type\":\"verified_owned_descendant\",\"pid\":" << pid
                                     << ",\"monotonic_ns\":" << mono() << "}\n";
            if (!allowed.count(pid) && !descendant) {
                auto identity = proc_identity(pid);
                std::ifstream cgroup("/proc/" + std::to_string(pid) + "/cgroup"); std::string group;
                std::getline(cgroup, group);
                std::cout << "{\"type\":\"foreign_owner_identity\",\"pid\":" << pid
                          << ",\"parent\":" << identity.parent << ",\"start_ticks\":" << identity.started
                          << ",\"cgroup\":" << quoted(group) << "}\n";
'''
    assert source.count(marker) == 1
    source = source.replace(marker, replacement)
    marker = 'if (mode == "--self-test") { self_test(); return 0; }'
    assert source.count(marker) == 1
    source = source.replace(marker, 'if (mode == "--owner-self-test") { owner_self_test(); return 0; }\n        '+marker)
    generated = BUILD / 'collector.cpp'; generated.write_text(source)
    command = json.loads((BASE / 'build.json').read_text())['command']
    command = [str(generated) if x==str(BASE / 'collector.cpp') else str(BUILD / 'collector')
               if x==str(BASE / 'collector') else x for x in command]
    for name in ('libcupti.so.13', 'libnvperf_host.so'):
        (BUILD / name).symlink_to((BASE / name).resolve())
    subprocess.run(command, check=True)
    tests = [subprocess.run([str(BUILD / 'collector'), mode], check=True, capture_output=True, text=True).stdout
             for mode in ('--self-test', '--owner-self-test')]
    write(BUILD / 'build.json', dict(source_sha256=sha(BASE / 'collector.cpp'),
        generated_source_sha256=sha(generated), binary_sha256=sha(BUILD / 'collector'),
        command=command, CPU_tests=tests, GPU_calls=0,
        change='Only later descendants of initial compute owners are accepted after PID/start-time ancestry checks. '
               'Graphics ancestors never grant compute ownership; unknown owners remain fatal and log parent/cgroup. '
               'Counter math, accepted timestamp validation and overflow/image checks unchanged.'))
    print(BUILD)


if __name__ == '__main__':
    build()
