"""Add opt-in GPU markers to a disposable DeepEP build, leaving notify outside.

Usage: python patch_deepep_window.py SOURCE NEW_DIRECTORY
Then build the extension in NEW_DIRECTORY with the usual NVSHMEM options.
"""
import argparse
import shutil
from pathlib import Path

STATE = r"""
namespace deep_ep {
void qos_publish(cudaStream_t stream, unsigned long long local,
                 unsigned long long group, unsigned int value);
struct QosDataWindow {
    unsigned long long local = 0, group = 0;
    unsigned int epoch = 0;
    void publish(cudaStream_t stream, bool pause) const {
        if (local) qos_publish(stream, local, group, pause ? epoch : 0);
    }
};
// The scheduler scopes the binding to a single eager, asynchronous operation.
// It is never inherited by another thread, notify, low-latency or graph calls.
static thread_local QosDataWindow qos_window;
}
"""
BINDING = r"""
    m.def("set_data_window", [](unsigned long long local, unsigned long long group,
                                 unsigned int epoch) {
        TORCH_CHECK((local && epoch) || (!local && !group && !epoch),
                    "Invalid DeepEP QoS window");
        TORCH_CHECK(!local || !deep_ep::qos_window.local, "Nested DeepEP QoS window");
        deep_ep::qos_window = {local, group, epoch};
    });
"""
KERNEL = r"""
namespace deep_ep {
__global__ void ep_qos_mark(unsigned int* local, unsigned int* group,
                            unsigned int value) {
    // The node-level READ gate watches only this rank's slot. SM copies use
    // the local word. Neither path waits on a peer or joins a host barrier.
    if (group && value)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(group), "r"(value) : "memory");
    unsigned int paused = value != 0;
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(local), "r"(paused) : "memory");
    if (group && !value)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(group), "r"(value) : "memory");
}

void qos_publish(cudaStream_t stream, unsigned long long local,
                 unsigned long long group, unsigned int value) {
    ep_qos_mark<<<1, 1, 0, stream>>>(reinterpret_cast<unsigned int*>(local),
                                    reinterpret_cast<unsigned int*>(group), value);
    CUDA_CHECK(cudaGetLastError());
}
}
"""


def inject(cpp, runtime):
    module = "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {"
    if cpp.count(module) != 1 or "qos_window" in cpp or "ep_qos_mark" in runtime:
        raise ValueError("Unsupported or already patched DeepEP source")
    cpp = cpp.replace(module, module + BINDING)
    for op in ("dispatch", "combine"):
        needle = "    internode::" + op + "("
        if cpp.count(needle) != 1:
            raise ValueError(f"Missing unique {op} launch")
        a = cpp.index(needle)
        b = cpp.index(";", a) + 1
        before = cpp[cpp.rindex("Buffer::internode_" + op, 0, a):a]
        if "internode::cached_notify(" not in before or "comm_stream" not in cpp[a:b]:
            raise ValueError("Unexpected notify or communication stream")
        if op == "dispatch" and "internode::notify_dispatch(" not in before:
            raise ValueError("Missing uncached dispatch notification")
        # Both launches enqueue on the same stream. Release precedes the
        # completion event even in the presence of asynchronous host returns.
        call = "\n".join("    " + line for line in cpp[a:b].splitlines())
        cpp = (cpp[:a] + "    qos_window.publish(comm_stream, true);\n    try {\n"
               + call + "\n    } catch (...) {\n"
               "        qos_window.publish(comm_stream, false);\n        throw;\n    }\n"
               "    qos_window.publish(comm_stream, false);" + cpp[b:])
    pos = cpp.index("namespace ")
    return cpp[:pos] + STATE + cpp[pos:], runtime + KERNEL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    if args.dest.exists() or args.src.resolve() in args.dest.resolve().parents:
        raise ValueError("Use a separate new build directory")
    src = args.src
    cpp = Path("csrc/deep_ep.cpp")
    runtime = Path("csrc/kernels/runtime.cu")
    new = inject((src / cpp).read_text(encoding="utf8"),
                 (src / runtime).read_text(encoding="utf8"))
    args.dest.mkdir(parents=True)
    for name in ("csrc", "deep_ep"):
        shutil.copytree(src / name, args.dest / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.o"))
    shutil.copy2(src / "setup.py", args.dest / "setup.py")
    for path, text in zip((cpp, runtime), new):
        (args.dest / path).write_text(text, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
