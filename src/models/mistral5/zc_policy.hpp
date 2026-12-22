// Optional, single-device Mistral 5 RAM-expert dispatch. No CUDA dependencies.
#pragma once
#include <cstdlib>
#include <cstring>

namespace basalt::models::mistral5::zc {
enum class Mode { cpu, hybrid, gpu, invalid };

inline Mode parse(const char* v) {
    if (!v || !*v || !std::strcmp(v, "cpu")) return Mode::cpu;
    if (!std::strcmp(v, "hybrid")) return Mode::hybrid;
    if (!std::strcmp(v, "gpu")) return Mode::gpu;
    return Mode::invalid;
}

inline Mode mode() {
    // Read exactly once before loading. A change requires a new process.
#ifdef _MSC_VER
#pragma warning(suppress: 4996)
#endif
    static const Mode selected = parse(std::getenv("BASALT_M5_RAM_EXPERTS"));
    return selected;
}

// Hybrid chooses a stable quarter of expert IDs per layer. The fraction of actual
// routes varies with the model's router. Never change which experts it selected.
inline bool candidate(Mode m, int layer, int expert) {
    return m == Mode::gpu || (m == Mode::hybrid && ((expert + layer) & 3) == 0);
}
}  // namespace basalt::models::mistral5::zc
