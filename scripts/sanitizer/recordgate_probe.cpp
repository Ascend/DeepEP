// Copyright (c) 2026, Lu Lu
// Modified by ryan_li 2026
// Delegate native ABI exactly, then gate successful 56-AIV recording headers.
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fcntl.h>
#include <string>
#include <cstdint>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

namespace {
thread_local const void* last_self = nullptr;
thread_local unsigned long last_dim = 0;
std::atomic<unsigned> next_epoch{0};
thread_local bool kernel_response_wait = false;

bool enabled()
{
    const char* mode = getenv("EP16_RECORD_GATE_ENABLE");
    return mode && strcmp(mode, "1") == 0;
}

long long now_ns()
{
    timespec value{};
    clock_gettime(CLOCK_MONOTONIC, &value);
    return static_cast<long long>(value.tv_sec) * 1000000000LL + value.tv_nsec;
}

[[noreturn]] void fail(const char* reason, unsigned epoch = 0)
{
    dprintf(STDERR_FILENO, "[EP16 RECORD GATE] failed=%s rank=%s epoch=%u\n", reason,
            getenv("RANK") ? getenv("RANK") : "missing", epoch);
    _exit(86);
}

template <typename Function>
Function original(const char* symbol)
{
    auto pointer = reinterpret_cast<Function>(dlsym(RTLD_NEXT, symbol));
    if (!pointer) fail("missing_original_symbol");
    return pointer;
}

int number(const char* name, int lower, int upper)
{
    const char* text = getenv(name);
    if (!text || !*text) fail("missing_numeric_environment");
    char* end = nullptr;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (errno || *end || value < lower || value > upper) fail("invalid_numeric_environment");
    return static_cast<int>(value);
}

void event(const char* phase, unsigned epoch = 0)
{
    dprintf(STDERR_FILENO, "[EP16 RECORD GATE] phase=%s rank=%s epoch=%u dim=%lu mono_ns=%lld pid=%d\n", phase,
            getenv("RANK") ? getenv("RANK") : "missing", epoch, last_dim, now_ns(), static_cast<int>(getpid()));
}

void barrier(unsigned epoch)
{
    int rank = number("RANK", 0, 15);
    number("WORLD_SIZE", 16, 16);
    int seconds = number("EP16_RECORD_GATE_TIMEOUT", 1, 180);
    const char* root = getenv("EP16_RECORD_GATE_ROOT");
    if (!root || *root != '/') fail("invalid_gate_directory", epoch);
    std::filesystem::path directory = std::filesystem::path(root) / ("epoch_" + std::to_string(epoch));
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if (error) fail("create_gate_directory", epoch);
    auto marker = directory / ("ready_" + std::to_string(rank));
    // Empty exclusive markers are complete at creation; no partially written payload.
    int descriptor = open(marker.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
    if (descriptor < 0) fail("duplicate_or_unwritable_marker", epoch);
    close(descriptor);
    long long deadline = now_ns() + static_cast<long long>(seconds) * 1000000000LL;
    for (;;) {
        bool ready = true;
        for (int peer = 0; peer < 16; ++peer) {
            struct stat status {};
            auto path = directory / ("ready_" + std::to_string(peer));
            if (stat(path.c_str(), &status)) {
                ready = false;
                break;
            }
            if (!S_ISREG(status.st_mode) || status.st_size != 0) fail("invalid_peer_marker", epoch);
        }
        if (ready) break;
        if (now_ns() >= deadline) fail("all_rank_header_timeout", epoch);
        timespec delay{0, 2000000};
        nanosleep(&delay, nullptr);
    }
    event("released", epoch);
}

void self_location() {}  // Hidden local address avoids symbol-preemption ambiguity.
}  // namespace

extern "C" int setenv(const char* name, const char* value, int overwrite) noexcept
{
    using Function = int (*)(const char*, const char*, int);
    static Function delegate = original<Function>("setenv");
    if (enabled() && strcmp(name, "LD_PRELOAD") == 0 && strstr(value, "libmssanitizer_injection.so")) {
        Dl_info information{};
        if (!dladdr(reinterpret_cast<void*>(&self_location), &information) || !information.dli_fname ||
            information.dli_fname[0] != '/')
            fail("invalid_self_location");
        std::string prefix = std::string(information.dli_fname) + ":";
        if (strncmp(value, prefix.c_str(), prefix.size()) != 0) {
            std::string ordered = prefix + value;
            event("preload_reordered");
            return delegate(name, ordered.c_str(), overwrite);
        }
    }
    return delegate(name, value, overwrite);
}

extern "C" void probe_init(void*, unsigned long) asm("_ZN19SanitizerLaunchInit4InitEm");
extern "C" void probe_init(void* self, unsigned long dim)
{
    using Function = void (*)(void*, unsigned long);
    static Function delegate = original<Function>("_ZN19SanitizerLaunchInit4InitEm");
    last_self = self;
    last_dim = dim;
    if (enabled() && dim == 56) event("init_enter");
    delegate(self, dim);
    if (enabled() && dim == 56) event("init_return");
}

extern "C" bool probe_headers(const void*, unsigned char*) asm("_ZNK19SanitizerLaunchInit13BlockHeadsH2DEPh");
extern "C" bool probe_headers(const void* self, unsigned char* memory)
{
    using Function = bool (*)(const void*, unsigned char*);
    static Function delegate = original<Function>("_ZNK19SanitizerLaunchInit13BlockHeadsH2DEPh");
    bool success = delegate(self, memory);
    if (enabled() && last_dim == 56) {
        if (self != last_self) fail("init_header_object_mismatch");
        if (!success) {
            event("original_headers_failed");
            return success;
        }
        unsigned epoch = ++next_epoch;
        event("headers_ready", epoch);
        barrier(epoch);
    }
    return success;
}

extern "C" bool probe_interact(uint32_t, const std::string&, void*) asm(
    "_ZN14InteractHelper8InteractINSt7__cxx1112basic_stringIcSt11char_"
    "traitsIcESaIcEEE20KernelRecordResponseLj600EEEb10PacketTypeRKT_RT0_");
extern "C" bool probe_interact(uint32_t packet, const std::string& record, void* response)
{
    using Function = bool (*)(uint32_t, const std::string&, void*);
    static Function delegate = original<Function>(
        "_ZN14InteractHelper8InteractINSt7__cxx1112basic_stringIcSt11char_"
        "traitsIcESaIcEEE20KernelRecordResponseLj600EEEb10PacketTypeRKT_RT0_");
    struct Scope {
        bool previous;
        ~Scope()
        {
            kernel_response_wait = previous;
        }
    } scope{kernel_response_wait};
    kernel_response_wait = enabled() && packet == 1001;
    return delegate(packet, record, response);
}

extern "C" long probe_wait(const void*, std::string&, unsigned) asm(
    "_ZNK12LocalProcess4WaitERNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEj");
extern "C" long probe_wait(const void* self, std::string& response, unsigned timeout)
{
    using Function = long (*)(const void*, std::string&, unsigned);
    static Function delegate =
        original<Function>("_ZNK12LocalProcess4WaitERNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEj");
    if (!kernel_response_wait || timeout != 600) return delegate(self, response, timeout);
    unsigned seconds = timeout;
    if (getenv("EP16_RECORD_RESPONSE_TIMEOUT")) seconds = number("EP16_RECORD_RESPONSE_TIMEOUT", 1, 600);
    const long long start = now_ns(), deadline = start + static_cast<long long>(seconds) * 1000000000LL;
    unsigned attempts = 0;
    long bytes;
    do {
        // The pinned Wait counts empty reads. Retry its exact implementation
        // until the requested elapsed deadline, preserving every positive result.
        bytes = delegate(self, response, 1);
        ++attempts;
        if (bytes > 0 || now_ns() >= deadline) break;
        timespec delay{0, 1000000};
        nanosleep(&delay, nullptr);
    } while (true);
    dprintf(STDERR_FILENO, "[EP16 RECORD RESPONSE] rank=%s timeout_seconds=%u elapsed_ns=%lld attempts=%u bytes=%ld\n",
            getenv("RANK") ? getenv("RANK") : "missing", seconds, now_ns() - start, attempts, bytes);
    return bytes;
}
