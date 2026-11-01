// W1-GRU: PyTorch reset-after GRU, float32, gate order reset/update/new.
// One core serves full sequences, streaming chunks, and warmup. No score mask.
// ABI v1 receives PyTorch row-major parameters in named_parameters order.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <intrin.h>
#include <new>

#define API extern "C" __declspec(dllexport)

namespace {
constexpr int I = 112, H = 64, G = 3 * H;
constexpr int PARAMS = G * I + 3 * G * H + 4 * G + 2 * H + 2;

struct alignas(32) Layer {
    alignas(32) std::array<float, I * G> wi{};
    alignas(32) std::array<float, H * G> wh{};
    alignas(32) std::array<float, G> bi{}, bh{};
};
struct Model {
    Layer layers[2];
    float head[2 * H], bias[2];
};

// Output-channel SIMD preserves a sequential float32 input reduction.
// Explicit multiply/add (no FMA; /fp:precise) is part of build provenance.
void affine(const float* x, const float* w, const float* bias, int n, float* out) {
    for (int j = 0; j < G; j += 24) {
        __m256 a = _mm256_loadu_ps(bias + j);
        __m256 b = _mm256_loadu_ps(bias + j + 8);
        __m256 c = _mm256_loadu_ps(bias + j + 16);
        for (int k = 0; k < n; ++k) {
            const __m256 v = _mm256_set1_ps(x[k]);
            const float* row = w + k * G + j;
            a = _mm256_add_ps(a, _mm256_mul_ps(v, _mm256_loadu_ps(row)));
            b = _mm256_add_ps(b, _mm256_mul_ps(v, _mm256_loadu_ps(row + 8)));
            c = _mm256_add_ps(c, _mm256_mul_ps(v, _mm256_loadu_ps(row + 16)));
        }
        _mm256_storeu_ps(out + j, a);
        _mm256_storeu_ps(out + j + 8, b);
        _mm256_storeu_ps(out + j + 16, c);
    }
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

bool step(const Layer& layer, const float* x, int n, float* h) {
    alignas(32) float gi[G], gh[G];
    affine(x, layer.wi.data(), layer.bi.data(), n, gi);
    affine(h, layer.wh.data(), layer.bh.data(), H, gh);
    for (int j = 0; j < H; ++j) {
        const float r = sigmoid(gi[j] + gh[j]);
        const float z = sigmoid(gi[H + j] + gh[H + j]);
        const float candidate = std::tanh(gi[2 * H + j] + r * gh[2 * H + j]);
        h[j] = candidate + z * (h[j] - candidate);
        if (!std::isfinite(h[j])) return false;
    }
    return true;
}

void transpose(const float* source, float* target, int n) {
    for (int j = 0; j < G; ++j)
        for (int k = 0; k < n; ++k)
            target[k * G + j] = source[j * n + k];
}
}  // namespace

API int ac_gru_abi_version() { return 1; }
API int ac_gru_parameter_count() { return PARAMS; }

// Check OS vector state support as well as CPU support, before using the core.
API int ac_gru_supported_cpu() {
    int cpu[4];
    __cpuid(cpu, 0);
    if (cpu[0] < 7) return 0;
    __cpuid(cpu, 1);
    if (!(cpu[2] & (1 << 27)) || !(cpu[2] & (1 << 28))) return 0;
    if ((_xgetbv(0) & 6) != 6) return 0;
    __cpuidex(cpu, 7, 0);
    return (cpu[1] & (1 << 5)) ? 1 : 0;
}

API void* ac_gru_create(const float* parameters, std::int64_t count) {
    if (!parameters || count != PARAMS || !ac_gru_supported_cpu()) return nullptr;
    Model* model = new (std::nothrow) Model;
    if (!model) return nullptr;
    const float* p = parameters;
    for (int l = 0; l < 2; ++l) {
        const int n = l == 0 ? I : H;
        transpose(p, model->layers[l].wi.data(), n); p += G * n;
        transpose(p, model->layers[l].wh.data(), H); p += G * H;
        std::memcpy(model->layers[l].bi.data(), p, G * sizeof(float)); p += G;
        std::memcpy(model->layers[l].bh.data(), p, G * sizeof(float)); p += G;
    }
    std::memcpy(model->head, p, 2 * H * sizeof(float)); p += 2 * H;
    std::memcpy(model->bias, p, 2 * sizeof(float));
    return model;
}

API void ac_gru_destroy(void* handle) { delete static_cast<Model*>(handle); }

// State [2,64] is in/out; x [T,112], output [T,2]. T=0 is a no-op.
API int ac_gru_run(void* handle, const float* x, std::int64_t steps,
                   float* state, float* output) {
    if (!handle || !state || steps < 0 || (steps && (!x || !output))) return -1;
    const Model& model = *static_cast<Model*>(handle);
    for (std::int64_t t = 0; t < steps; ++t) {
        if (!step(model.layers[0], x + t * I, I, state)) return -2;
        if (!step(model.layers[1], state, H, state + H)) return -2;
        for (int target = 0; target < 2; ++target) {
            float value = model.bias[target];
            for (int j = 0; j < H; ++j)
                value += model.head[target * H + j] * state[H + j];
            if (!std::isfinite(value)) return -2;
            output[2 * t + target] = value;
        }
    }
    return 0;
}
