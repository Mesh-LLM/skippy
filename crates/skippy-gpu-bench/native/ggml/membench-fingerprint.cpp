// Memory bandwidth of every GPU the packaged ggml can use, for the runtimes
// whose SDK has no benchmark of its own (Vulkan).
//
// It times matrix-vector products over 512 MiB of F16 weights: reading them
// takes nearly all of the time, as in the decode of a dense model.
//
// ggml is loaded from the runtime's `lib` directory at start-up. Windows
// runtimes ship no import library to link against.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

static constexpr int     WARMUP_RUNS = 3;
static constexpr int     TIMED_RUNS  = 20;
static constexpr int     MATRICES    = 4;
static constexpr int64_t COLUMNS     = 4096;
static constexpr int64_t ROWS        = 16384;  // 128 MiB of F16 per matrix

#ifdef _WIN32
static const char * const BASE_LIBRARY = "ggml-base.dll";
static const char * const GGML_LIBRARY = "ggml.dll";

static fs::path executable_path() {
    std::wstring buffer(32768, L'\0');
    buffer.resize(GetModuleFileNameW(nullptr, buffer.data(), (DWORD) buffer.size()));
    return buffer;
}

static void * open_library(const fs::path & path) {
    // Also search the library's own directory for what it depends on.
    return (void *) LoadLibraryExW(path.c_str(), nullptr,
                                   LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
}

static void * find_symbol(void * library, const char * name) {
    return (void *) GetProcAddress((HMODULE) library, name);
}
#else
static const char * const BASE_LIBRARY = "libggml-base.so";
static const char * const GGML_LIBRARY = "libggml.so";

static fs::path executable_path() {
    return fs::read_symlink("/proc/self/exe");
}

static void * open_library(const fs::path & path) {
    return dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
}

static void * find_symbol(void * library, const char * name) {
    return dlsym(library, name);
}
#endif

struct Library {
    void *      handle;
    std::string name;

    explicit Library(const fs::path & path) : handle(open_library(path)), name(path.filename().string()) {
        if (!handle) throw std::runtime_error("could not load " + name);
    }

    template <typename Function> Function * symbol(const char * symbol_name, Function *) const {
        auto * found = (Function *) find_symbol(handle, symbol_name);
        if (!found) throw std::runtime_error(name + " has no " + symbol_name);
        return found;
    }
};

// The declaration in the header gives each pointer its type.
#define LOAD(library, function) const auto function##_ = (library).symbol(#function, &::function)

struct Result {
    std::string device;
    double      p50 = 0, p90 = 0, seconds = 0;
};

static Result measure(const Library & base, ggml_backend_dev_t device) {
    using Clock = std::chrono::steady_clock;
    const auto seconds_since = [](Clock::time_point start) {
        return std::chrono::duration<double>(Clock::now() - start).count();
    };

    LOAD(base, ggml_backend_dev_description);
    LOAD(base, ggml_backend_dev_init);
    LOAD(base, ggml_init);
    LOAD(base, ggml_new_tensor_2d);
    LOAD(base, ggml_mul_mat);
    LOAD(base, ggml_add);
    LOAD(base, ggml_nbytes);
    LOAD(base, ggml_new_graph);
    LOAD(base, ggml_build_forward_expand);
    LOAD(base, ggml_backend_alloc_ctx_tensors);
    LOAD(base, ggml_backend_buffer_clear);
    LOAD(base, ggml_backend_graph_compute);
    LOAD(base, ggml_backend_synchronize);
    LOAD(base, ggml_backend_buffer_free);
    LOAD(base, ggml_backend_free);
    LOAD(base, ggml_free);

    Result result;
    result.device = ggml_backend_dev_description_(device);

    ggml_backend_t backend = ggml_backend_dev_init_(device, nullptr);
    if (!backend) throw std::runtime_error("could not start " + result.device);

    ggml_context * context = ggml_init_({ 1 << 20, nullptr, /*no_alloc =*/ true });
    ggml_tensor *  vector  = ggml_new_tensor_2d_(context, GGML_TYPE_F32, COLUMNS, 1);
    ggml_tensor *  sum     = nullptr;
    size_t         bytes   = 0;
    for (int i = 0; i < MATRICES; i++) {
        ggml_tensor * weights = ggml_new_tensor_2d_(context, GGML_TYPE_F16, COLUMNS, ROWS);
        ggml_tensor * product = ggml_mul_mat_(context, weights, vector);
        bytes += ggml_nbytes_(weights);
        sum = sum ? ggml_add_(context, sum, product) : product;
    }
    ggml_cgraph * graph = ggml_new_graph_(context);
    ggml_build_forward_expand_(graph, sum);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_(context, backend);
    if (!buffer) throw std::runtime_error("not enough free memory on " + result.device);
    ggml_backend_buffer_clear_(buffer, 0);

    std::vector<double> samples;
    const auto          start = Clock::now();
    for (int run = 0; run < WARMUP_RUNS + TIMED_RUNS; run++) {
        const auto run_start = Clock::now();
        if (ggml_backend_graph_compute_(backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("the measurement failed on " + result.device);
        }
        ggml_backend_synchronize_(backend);
        if (run >= WARMUP_RUNS) samples.push_back((double) bytes / seconds_since(run_start) / 1e9);
    }
    result.seconds = seconds_since(start);

    std::sort(samples.begin(), samples.end());
    result.p50 = samples[TIMED_RUNS / 2];
    result.p90 = samples[TIMED_RUNS * 9 / 10 - 1];

    ggml_backend_buffer_free_(buffer);
    ggml_free_(context);
    ggml_backend_free_(backend);
    return result;
}

static std::string json_string(const std::string & text) {
    std::string out = "\"";
    for (const unsigned char c : text) {
        if (c == '"' || c == '\\') out += '\\';
        if (c >= 0x20) out += (char) c;
    }
    return out + '"';
}

static void print_json(const std::vector<Result> & results) {
    printf("[");
    for (size_t i = 0; i < results.size(); i++) {
        const Result & r = results[i];
        printf("%s{\"device\":%s,\"buffer_mb\":512,\"runs\":%d,\"p50_gbps\":%.2f,\"p90_gbps\":%.2f,"
               "\"noise_pct\":%.2f,\"runtime_s\":%.3f}",
               i ? "," : "", json_string(r.device).c_str(), TIMED_RUNS, r.p50, r.p90,
               (r.p90 - r.p50) / r.p90 * 100.0, r.seconds);
    }
    printf("]\n");
}

static std::vector<Result> measure_all() {
    const fs::path lib = executable_path().parent_path().parent_path() / "lib";
    const Library  base(lib / BASE_LIBRARY);
    const Library  ggml(lib / GGML_LIBRARY);
    LOAD(ggml, ggml_backend_dev_count);
    LOAD(ggml, ggml_backend_dev_get);
    LOAD(base, ggml_backend_dev_type);

    std::vector<Result> results;
    for (size_t i = 0; i < ggml_backend_dev_count_(); i++) {
        ggml_backend_dev_t device = ggml_backend_dev_get_(i);
        const auto         type   = ggml_backend_dev_type_(device);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            results.push_back(measure(base, device));
        }
    }
    if (results.empty()) throw std::runtime_error("no GPU found");
    return results;
}

int main(int argc, char ** argv) {
    const bool json = argc > 1 && strcmp(argv[1], "--json") == 0;
    try {
        const auto results = measure_all();
        if (json) {
            print_json(results);
        } else {
            for (const Result & r : results) {
                printf("%s: p50 %.1f GB/s, p90 %.1f GB/s (%.2f s)\n", r.device.c_str(), r.p50, r.p90, r.seconds);
            }
        }
        return 0;
    } catch (const std::exception & error) {
        if (json) printf("{\"error\":%s}\n", json_string(error.what()).c_str());
        else      fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
