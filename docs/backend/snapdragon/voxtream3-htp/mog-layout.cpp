#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int hidden = 1024;
constexpr int intermediate = 4096;
constexpr int layers = 3;
constexpr float norm_eps = 1e-6f;
constexpr uint32_t seed = 314159;

const ggml_tensor * weight(ggml_context * ctx, const std::string & name, ggml_type type, int64_t columns, int64_t rows = 1) {
    const auto * tensor = ggml_get_tensor(ctx, name.c_str());
    if (!tensor || !tensor->data || tensor->type != type || tensor->ne[0] != columns ||
        tensor->ne[1] != rows || tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        throw std::runtime_error("Missing or incompatible GGUF tensor " + name);
    }
    return tensor;
}

std::vector<float> input_for_rows(int rows) {
    std::mt19937 rng(seed);
    std::vector<float> data(hidden * rows);
    for (float & value : data) {
        const float uniform = float(rng() >> 8) / 16777216.0f;
        value = 2.0f * uniform - 1.0f;
    }
    return data;
}

void write_raw(const std::string & path, const std::vector<float> & values) {
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    stream.close();
    if (!stream) {
        throw std::runtime_error("Could not write " + path);
    }
}

struct mog_graph {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_cgraph * graph;
    ggml_tensor * input;
    ggml_tensor * output;
};

mog_graph make_mog(ggml_backend_t backend, ggml_context * checkpoint, int rows) {
    ggml_context_ptr ctx(ggml_init({1 << 20, nullptr, true}));
    if (!ctx) {
        throw std::runtime_error("GGML context allocation failed");
    }
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, hidden, rows);
    ggml_set_input(x);
    std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> weights;
    const auto load = [&](const std::string & tensor_name, ggml_type type, int64_t columns, int64_t weight_rows = 1) {
        const auto * source = weight(checkpoint, tensor_name, type, columns, weight_rows);
        auto * tensor = ggml_dup_tensor(ctx.get(), source);
        ggml_set_name(tensor, source->name);
        weights.emplace_back(tensor, source);
        return tensor;
    };

    auto * cur = x;
    for (int block = 0; block < layers; ++block) {
        const std::string prefix = "blk." + std::to_string(block) + ".";
        const auto * attn_out = weight(checkpoint, prefix + "attn_output.weight", GGML_TYPE_Q8_0, 32, hidden);
        const auto * data = static_cast<const uint8_t *>(attn_out->data);
        if (!std::all_of(data, data + ggml_nbytes(attn_out), [](uint8_t byte) { return byte == 0; })) {
            throw std::runtime_error("Expected zero attention output weights in " + prefix);
        }
        auto * pre_scale = load(prefix + "ffn_norm.weight", GGML_TYPE_F32, hidden);
        auto * gate = load(prefix + "ffn_gate.weight", GGML_TYPE_Q8_0, hidden, intermediate);
        auto * up = load(prefix + "ffn_up.weight", GGML_TYPE_Q8_0, hidden, intermediate);
        auto * down = load(prefix + "ffn_down.weight", GGML_TYPE_Q8_0, intermediate, hidden);
        auto * post_scale = load(prefix + "post_ffw_norm.weight", GGML_TYPE_F32, hidden);

        auto * input = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), cur, norm_eps), pre_scale);
        auto * gated = ggml_geglu_split(ctx.get(), ggml_mul_mat(ctx.get(), gate, input), ggml_mul_mat(ctx.get(), up, input));
        auto * projected = ggml_mul_mat(ctx.get(), down, gated);
        auto * scaled = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), projected, norm_eps), post_scale);
        cur = ggml_add(ctx.get(), cur, scaled);
    }
    auto * scale = load("output_norm.weight", GGML_TYPE_F32, hidden);
    auto * output = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), cur, norm_eps), scale);
    ggml_set_output(output);

    auto * graph = ggml_new_graph_custom(ctx.get(), 64, false);
    ggml_build_forward_expand(graph, output);
    const char * name = ggml_backend_name(backend);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const auto * node = ggml_graph_node(graph, i);
        if (!ggml_backend_supports_op(backend, node)) {
            throw std::runtime_error(std::string(name) + " does not support " + ggml_op_desc(node));
        }
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        throw std::runtime_error(std::string(name) + " tensor allocation failed");
    }

    for (const auto & [tensor, source] : weights) {
        ggml_backend_tensor_set(tensor, source->data, 0, ggml_nbytes(source));
    }
    return {std::move(ctx), std::move(buffer), graph, x, output};
}

void compute_mog(ggml_backend_t backend, const mog_graph & mog) {
    const auto status = ggml_backend_graph_compute(backend, mog.graph);
    if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(ggml_backend_name(backend)) + " graph failed: " + ggml_status_to_string(status));
    }
}

void read_mog_output(const mog_graph & mog, std::vector<float> & values) {
    ggml_backend_tensor_get(mog.output, values.data(), 0, ggml_nbytes(mog.output));
    if (!std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("MoG produced a nonfinite result");
    }
}

std::vector<float> run_mog(ggml_backend_t backend, ggml_context * checkpoint, int rows) {
    const auto mog = make_mog(backend, checkpoint, rows);
    const auto input = input_for_rows(rows);
    ggml_backend_tensor_set(mog.input, input.data(), 0, ggml_nbytes(mog.input));

    using clock = std::chrono::steady_clock;
    constexpr int warmups = 4;
    std::vector<double> samples(31);
    for (int i = -warmups; i < int(samples.size()); ++i) {
        const auto start = clock::now();
        compute_mog(backend, mog);
        const auto elapsed = clock::now() - start;
        if (i >= 0) {
            samples[i] = std::chrono::duration<double, std::micro>(elapsed).count();
        }
    }
    std::sort(samples.begin(), samples.end());
    std::printf("backend=%s rows=%d nodes=%d p50_us=%.1f p95_us=%.1f\n",
            ggml_backend_name(backend), rows, ggml_graph_n_nodes(mog.graph), samples[15], samples[29]);

    std::vector<float> values(ggml_nelements(mog.output));
    read_mog_output(mog, values);
    return values;
}

void run_stdio(ggml_backend_t backend, ggml_context * checkpoint) {
    const auto mog = make_mog(backend, checkpoint, 2);
    const size_t frame_bytes = ggml_nbytes(mog.input);
    std::vector<float> values(ggml_nelements(mog.input));
    for (;;) {
        const size_t received = std::fread(values.data(), 1, frame_bytes, stdin);
        if (std::ferror(stdin)) {
            throw std::runtime_error("Cannot read a MoG request from stdin");
        }
        if (received == 0 && std::feof(stdin)) {
            return;
        }
        if (received != frame_bytes) {
            throw std::runtime_error("Truncated MoG request on stdin");
        }
        if (!std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("MoG request contains a nonfinite value");
        }
        ggml_backend_tensor_set(mog.input, values.data(), 0, frame_bytes);
        compute_mog(backend, mog);
        read_mog_output(mog, values);
        if (std::fwrite(values.data(), 1, frame_bytes, stdout) != frame_bytes || std::fflush(stdout) != 0) {
            throw std::runtime_error("Cannot write a MoG response to stdout");
        }
    }
}

void compare(const std::vector<float> & reference, const std::vector<float> & actual, const char * label, float max_tol, float rmse_tol) {
    float max_abs = 0.0f;
    double squared = 0.0;
    for (size_t i = 0; i < reference.size(); ++i) {
        const float delta = std::abs(reference[i] - actual[i]);
        max_abs = std::max(max_abs, delta);
        squared += double(delta) * delta;
    }
    const double rmse = std::sqrt(squared / reference.size());
    std::printf("comparison=%s values=%zu max_abs=%.8g rmse=%.8g max_tol=%.3g rmse_tol=%.3g\n",
            label, reference.size(), max_abs, rmse, max_tol, rmse_tol);
    if (max_abs > max_tol || rmse > rmse_tol) {
        throw std::runtime_error(std::string(label) + " exceeds numerical tolerance");
    }
}

void verify_gemma2(const char * path, const std::vector<float> & cpu_one, const std::vector<float> & cpu_two) {
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr};
    mp.devices = devices;
    mp.n_gpu_layers = 0;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(path, mp), llama_model_free);
    if (!model || llama_model_n_embd_inp(model.get()) != hidden || llama_model_n_embd_out(model.get()) != hidden) {
        throw std::runtime_error("Cannot load the Gemma2 reference");
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = cp.n_ubatch = cp.n_outputs_max = 8;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.embeddings = true;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.kv_unified = true;
    const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) {
        throw std::runtime_error("Cannot initialize the Gemma2 reference");
    }
    llama_pos positions[] = {0, 1};
    int32_t n_seq[] = {1, 1};
    llama_seq_id seq = 0;
    llama_seq_id * seqs[] = {&seq, &seq};
    int8_t outputs[] = {1, 1};
    for (int rows : {1, 2}) {
        auto input = input_for_rows(rows);
        for (float & value : input) {
            value *= 0.03125f; // cancel Gemma2's embedding scale for d_model=1024
        }
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        if (llama_decode(ctx.get(), {rows, nullptr, input.data(), positions, n_seq, seqs, outputs}) != 0) {
            throw std::runtime_error("Gemma2 reference decode failed");
        }
        const auto * ref = llama_get_embeddings(ctx.get());
        if (!ref || !std::all_of(ref, ref + rows * hidden, [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("Invalid Gemma2 reference output");
        }
        const auto & direct = rows == 1 ? cpu_one : cpu_two;
        const auto label = "Gemma2-vs-direct-CPU-rows" + std::to_string(rows);
        // The reference can pad a single row and use a different Q8 matmul path.
        compare({ref, ref + rows * hidden}, direct, label.c_str(), rows == 1 ? 0.05f : 0.001f, rows == 1 ? 0.01f : 0.0001f);
    }
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2 || argc > 4) {
        std::fprintf(stderr, "Usage: %s mog_head-q8_0.gguf [GGML-device-name] [raw-prefix|--stdio]\n", argv[0]);
        return 2;
    }
    const char * name = argc >= 3 ? argv[2] : "CPU";
    try {
        ggml_context * data = nullptr;
        gguf_context_ptr gguf(gguf_init_from_file(argv[1], {false, &data}));
        ggml_context_ptr checkpoint(data);
        if (!gguf || !checkpoint) {
            throw std::runtime_error(std::string("Could not read GGUF ") + argv[1]);
        }
        ggml_backend_load_all();
        ggml_backend_ptr cpu(ggml_backend_cpu_init());
        if (!cpu) {
            throw std::runtime_error("CPU backend initialization failed");
        }
        ggml_backend_cpu_set_n_threads(cpu.get(), 1);
        ggml_backend_ptr target;
        if (std::strcmp(name, "CPU") != 0) {
            target.reset(ggml_backend_init_by_name(name, nullptr));
            if (!target) {
                throw std::runtime_error(std::string("Could not initialize GGML device ") + name);
            }
        }
        if (argc == 4 && std::strcmp(argv[3], "--stdio") == 0) {
            run_stdio(target ? target.get() : cpu.get(), checkpoint.get());
            return 0;
        }
        const auto cpu_one = run_mog(cpu.get(), checkpoint.get(), 1);
        const auto cpu_two = run_mog(cpu.get(), checkpoint.get(), 2);
        compare(cpu_one, cpu_two, "CPU-row1-vs-first-of-row2", 0.05f, 0.01f);
        for (int rows : {1, 2}) {
            const auto & reference = rows == 1 ? cpu_one : cpu_two;
            auto actual = target ? run_mog(target.get(), checkpoint.get(), rows) : reference;
            if (argc == 4) {
                const std::string prefix = std::string(argv[3]) + "." + std::to_string(rows);
                write_raw(prefix + ".in.raw", input_for_rows(rows));
                write_raw(prefix + ".out.raw", actual);
            }
            if (target) {
                const std::string label = "CPU-vs-target-rows" + std::to_string(rows);
                compare(reference, actual, label.c_str(), 0.15f, 0.03f);
            }
        }
        verify_gemma2(argv[1], cpu_one, cpu_two);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "mog-layout: %s\n", error.what());
        return 1;
    }
}
