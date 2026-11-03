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
constexpr int RI = 120, RH = 32, RG = 3 * RH;
constexpr int PARAMS = G * I + 3 * G * H + 4 * G + 2 * H + 2;
constexpr int RPARAMS = RG * RI + 3 * RG * RH + 4 * RG + RH + 1;

template<int IN, int HIDDEN>
struct alignas(32) Layer {
    static constexpr int GATES = 3 * HIDDEN;
    alignas(32) std::array<float, IN * GATES> wi{};
    alignas(32) std::array<float, HIDDEN * GATES> wh{};
    alignas(32) std::array<float, GATES> bi{}, bh{};
};
struct Model {
    Layer<I, H> layer0;
    Layer<H, H> layer1;
    float head[2 * H], bias[2];
};
struct ResidualModel {
    Layer<RI, RH> layer0;
    Layer<RH, RH> layer1;
    float head[RH], bias;
};

struct V2ModelBase {
    const int input_size, hidden_size, layers, output_size;
    V2ModelBase(int input, int hidden, int output)
        : input_size(input), hidden_size(hidden), layers(2), output_size(output) {}
    virtual ~V2ModelBase() = default;
    virtual int run(const float* x, std::int64_t steps, float* state,
                    float* output, float* hidden) const = 0;
};

// Output-channel SIMD preserves a sequential float32 input reduction.
// Explicit multiply/add (no FMA; /fp:precise) is part of build provenance.
template<int GATES>
void affine(const float* x, const float* w, const float* bias, int n, float* out) {
    static_assert(GATES % 24 == 0, "SIMD gate count must be divisible by 24");
    for (int j = 0; j < GATES; j += 24) {
        __m256 a = _mm256_loadu_ps(bias + j);
        __m256 b = _mm256_loadu_ps(bias + j + 8);
        __m256 c = _mm256_loadu_ps(bias + j + 16);
        for (int k = 0; k < n; ++k) {
            const __m256 v = _mm256_set1_ps(x[k]);
            const float* row = w + k * GATES + j;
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

template<int IN, int HIDDEN>
bool step(const Layer<IN, HIDDEN>& layer, const float* x, float* h) {
    constexpr int GATES = 3 * HIDDEN;
    alignas(32) float gi[GATES], gh[GATES];
    affine<GATES>(x, layer.wi.data(), layer.bi.data(), IN, gi);
    affine<GATES>(h, layer.wh.data(), layer.bh.data(), HIDDEN, gh);
    for (int j = 0; j < HIDDEN; ++j) {
        const float r = sigmoid(gi[j] + gh[j]);
        const float z = sigmoid(gi[HIDDEN + j] + gh[HIDDEN + j]);
        const float candidate = std::tanh(
            gi[2 * HIDDEN + j] + r * gh[2 * HIDDEN + j]
        );
        h[j] = candidate + z * (h[j] - candidate);
        if (!std::isfinite(h[j])) return false;
    }
    return true;
}

void transpose(const float* source, float* target, int n, int gates) {
    for (int j = 0; j < gates; ++j)
        for (int k = 0; k < n; ++k)
            target[k * gates + j] = source[j * n + k];
}

int run_model(const Model& model, const float* x, std::int64_t steps,
              float* state, float* output, float* hidden) {
    for (std::int64_t t = 0; t < steps; ++t) {
        if (!step(model.layer0, x + t * I, state)) return -2;
        if (!step(model.layer1, state, state + H)) return -2;
        if (hidden) std::memcpy(hidden + t * H, state + H, H * sizeof(float));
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

template<int IN, int HIDDEN, int OUT>
struct V2Model final : V2ModelBase {
    Layer<IN, HIDDEN> layer0;
    Layer<HIDDEN, HIDDEN> layer1;
    std::array<float, OUT * HIDDEN> head{};
    std::array<float, OUT> bias{};

    V2Model() : V2ModelBase(IN, HIDDEN, OUT) {}

    int run(const float* x, std::int64_t steps, float* state,
            float* output, float* hidden) const override {
        for (std::int64_t t = 0; t < steps; ++t) {
            if (!step(layer0, x + t * IN, state)) return -2;
            if (!step(layer1, state, state + HIDDEN)) return -2;
            if (hidden)
                std::memcpy(hidden + t * HIDDEN, state + HIDDEN,
                            HIDDEN * sizeof(float));
            for (int target = 0; target < OUT; ++target) {
                float value = bias[target];
                for (int j = 0; j < HIDDEN; ++j)
                    value += head[target * HIDDEN + j] * state[HIDDEN + j];
                if (!std::isfinite(value)) return -2;
                output[OUT * t + target] = value;
            }
        }
        return 0;
    }
};

bool supported_v2_shape(int input, int hidden, int layers, int output) {
    return layers == 2 && (
        (input == 112 && hidden == 64 && output == 2) ||
        (input == 120 && hidden == 32 && output == 1) ||
        (input == 112 && hidden == 96 && output == 2) ||
        (input == 448 && hidden == 64 && output == 2)
    );
}

std::int64_t v2_parameter_count(int input, int hidden, int layers, int output) {
    if (!supported_v2_shape(input, hidden, layers, output)) return -1;
    return static_cast<std::int64_t>(3) * hidden * input
         + static_cast<std::int64_t>(9) * hidden * hidden
         + static_cast<std::int64_t>(12) * hidden
         + static_cast<std::int64_t>(output) * hidden + output;
}

template<int IN, int HIDDEN, int OUT>
V2ModelBase* create_v2_model(const float* parameters, std::int64_t count) {
    if (count != v2_parameter_count(IN, HIDDEN, 2, OUT)) return nullptr;
    V2Model<IN, HIDDEN, OUT>* model =
        new (std::nothrow) V2Model<IN, HIDDEN, OUT>;
    if (!model) return nullptr;
    constexpr int GATES = 3 * HIDDEN;
    const float* p = parameters;
    transpose(p, model->layer0.wi.data(), IN, GATES); p += GATES * IN;
    transpose(p, model->layer0.wh.data(), HIDDEN, GATES); p += GATES * HIDDEN;
    std::memcpy(model->layer0.bi.data(), p, GATES * sizeof(float)); p += GATES;
    std::memcpy(model->layer0.bh.data(), p, GATES * sizeof(float)); p += GATES;
    transpose(p, model->layer1.wi.data(), HIDDEN, GATES); p += GATES * HIDDEN;
    transpose(p, model->layer1.wh.data(), HIDDEN, GATES); p += GATES * HIDDEN;
    std::memcpy(model->layer1.bi.data(), p, GATES * sizeof(float)); p += GATES;
    std::memcpy(model->layer1.bh.data(), p, GATES * sizeof(float)); p += GATES;
    std::memcpy(model->head.data(), p, OUT * HIDDEN * sizeof(float));
    p += OUT * HIDDEN;
    std::memcpy(model->bias.data(), p, OUT * sizeof(float));
    return model;
}
}  // namespace

API int ac_gru_abi_version() { return 1; }
API int ac_gru_parameter_count() { return PARAMS; }
API int ac_gru_extended_abi_version() { return 1; }
API int ac_gru_r32_parameter_count() { return RPARAMS; }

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
    transpose(p, model->layer0.wi.data(), I, G); p += G * I;
    transpose(p, model->layer0.wh.data(), H, G); p += G * H;
    std::memcpy(model->layer0.bi.data(), p, G * sizeof(float)); p += G;
    std::memcpy(model->layer0.bh.data(), p, G * sizeof(float)); p += G;
    transpose(p, model->layer1.wi.data(), H, G); p += G * H;
    transpose(p, model->layer1.wh.data(), H, G); p += G * H;
    std::memcpy(model->layer1.bi.data(), p, G * sizeof(float)); p += G;
    std::memcpy(model->layer1.bh.data(), p, G * sizeof(float)); p += G;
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
    return run_model(model, x, steps, state, output, nullptr);
}

// Extended ABI: the exact same transition also exposes top-layer hidden [T,64].
API int ac_gru_run_hidden(void* handle, const float* x, std::int64_t steps,
                          float* state, float* output, float* hidden) {
    if (!handle || !state || steps < 0 || (steps && (!x || !output || !hidden))) return -1;
    const Model& model = *static_cast<Model*>(handle);
    return run_model(model, x, steps, state, output, hidden);
}

API void* ac_gru_r32_create(const float* parameters, std::int64_t count) {
    if (!parameters || count != RPARAMS || !ac_gru_supported_cpu()) return nullptr;
    ResidualModel* model = new (std::nothrow) ResidualModel;
    if (!model) return nullptr;
    const float* p = parameters;
    transpose(p, model->layer0.wi.data(), RI, RG); p += RG * RI;
    transpose(p, model->layer0.wh.data(), RH, RG); p += RG * RH;
    std::memcpy(model->layer0.bi.data(), p, RG * sizeof(float)); p += RG;
    std::memcpy(model->layer0.bh.data(), p, RG * sizeof(float)); p += RG;
    transpose(p, model->layer1.wi.data(), RH, RG); p += RG * RH;
    transpose(p, model->layer1.wh.data(), RH, RG); p += RG * RH;
    std::memcpy(model->layer1.bi.data(), p, RG * sizeof(float)); p += RG;
    std::memcpy(model->layer1.bh.data(), p, RG * sizeof(float)); p += RG;
    std::memcpy(model->head, p, RH * sizeof(float)); p += RH;
    model->bias = *p;
    return model;
}

API void ac_gru_r32_destroy(void* handle) {
    delete static_cast<ResidualModel*>(handle);
}

// Residual state [2,32] is in/out; x [T,120], output [T].
API int ac_gru_r32_run(void* handle, const float* x, std::int64_t steps,
                       float* state, float* output) {
    if (!handle || !state || steps < 0 || (steps && (!x || !output))) return -1;
    const ResidualModel& model = *static_cast<ResidualModel*>(handle);
    for (std::int64_t t = 0; t < steps; ++t) {
        if (!step(model.layer0, x + t * RI, state)) return -2;
        if (!step(model.layer1, state, state + RH)) return -2;
        float value = model.bias;
        for (int j = 0; j < RH; ++j) value += model.head[j] * state[RH + j];
        if (!std::isfinite(value)) return -2;
        output[t] = value;
    }
    return 0;
}

// ABI v2 is shape-parameterized but deliberately restricted to the four
// scientifically frozen two-layer GRU+Linear forms.  ABI v1 remains unchanged.
API int ac_gru_v2_abi_version() { return 2; }

API std::int64_t ac_gru_v2_parameter_count(
    int input, int hidden, int layers, int output
) {
    return v2_parameter_count(input, hidden, layers, output);
}

API void* ac_gru_v2_create(const float* parameters, std::int64_t count,
                           int input, int hidden, int layers, int output) {
    if (!parameters || !ac_gru_supported_cpu()
            || count != v2_parameter_count(input, hidden, layers, output))
        return nullptr;
    if (input == 112 && hidden == 64 && layers == 2 && output == 2)
        return create_v2_model<112, 64, 2>(parameters, count);
    if (input == 120 && hidden == 32 && layers == 2 && output == 1)
        return create_v2_model<120, 32, 1>(parameters, count);
    if (input == 112 && hidden == 96 && layers == 2 && output == 2)
        return create_v2_model<112, 96, 2>(parameters, count);
    if (input == 448 && hidden == 64 && layers == 2 && output == 2)
        return create_v2_model<448, 64, 2>(parameters, count);
    return nullptr;
}

API void ac_gru_v2_destroy(void* handle) {
    delete static_cast<V2ModelBase*>(handle);
}

// State is [2,H], input [T,I], output [T,O]. T=0 is a no-op.
API int ac_gru_v2_run(void* handle, const float* x, std::int64_t steps,
                      float* state, float* output) {
    if (!handle || !state || steps < 0 || (steps && (!x || !output))) return -1;
    const V2ModelBase& model = *static_cast<V2ModelBase*>(handle);
    return model.run(x, steps, state, output, nullptr);
}

// The same transition may expose the top-layer hidden stream [T,H].
API int ac_gru_v2_run_hidden(void* handle, const float* x, std::int64_t steps,
                             float* state, float* output, float* hidden) {
    if (!handle || !state || steps < 0 || (steps && (!x || !output || !hidden)))
        return -1;
    const V2ModelBase& model = *static_cast<V2ModelBase*>(handle);
    return model.run(x, steps, state, output, hidden);
}
