// Copyright (c) 2026, Lu Lu
// Modified by ryan_li 2026
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <chrono>
#include <unistd.h>
int main(int argc, char** argv)
{
    if (argc != 5) return 2;
    if (strcmp(argv[1], "launch") == 0) {
        const char* previous = getenv("LD_PRELOAD");
        std::string value = std::string(argv[2]) + ":" + (previous ? previous : "");
        if (setenv("LD_PRELOAD", value.c_str(), 1)) return 3;
        if (setenv("FIXTURE_UNRELATED", "preserved", 1)) return 4;
        execl(argv[0], argv[0], "worker", argv[2], argv[3], argv[4], nullptr);
        return 5;
    }
    if (strcmp(argv[1], "response") != 0 &&
        strcmp(getenv("FIXTURE_UNRELATED") ? getenv("FIXTURE_UNRELATED") : "", "preserved"))
        return 6;
    void* library = dlopen(argv[2], RTLD_NOW | RTLD_GLOBAL);
    if (!library) {
        fprintf(stderr, "%s\n", dlerror());
        return 7;
    }
    if (strcmp(argv[1], "response") == 0) {
        auto response =
            reinterpret_cast<int (*)(unsigned, unsigned, std::string*)>(dlsym(library, "fixture_response_entry"));
        if (!response) return 8;
        std::string output;
        auto start = std::chrono::steady_clock::now();
        int result = response(strtoul(argv[3], nullptr, 10), strtoul(argv[4], nullptr, 10), &output);
        double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        bool expected = getenv("FIXTURE_EXPECT_FAILURE") ? result == 0 && output.empty() : result == 1;
        printf("FIXTURE_RESPONSE result=%d bytes=%zu elapsed_ms=%.6f passed=%d\n", result, output.size(), elapsed_ms,
               expected);
        return expected ? 0 : 9;
    }
    auto call = reinterpret_cast<int (*)(unsigned long)>(dlsym(library, "fixture_entry"));
    if (!call) return 8;
    unsigned long dim = strtoul(argv[3], nullptr, 10);
    int repeats = atoi(argv[4]);
    for (int i = 0; i < repeats; ++i)
        if (call(dim) != 1) return 9;
    printf("FIXTURE_OK rank=%s dim=%lu repeats=%d preload=%s\n", getenv("RANK"), dim, repeats, getenv("LD_PRELOAD"));
    return 0;
}
