#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int n_embd = 1024;
constexpr int n_logits = 6 * 2050;
constexpr int n_vocab = n_logits + n_embd;
constexpr int n_seq = 2;

static bool has_metadata(const llama_model * model, const char * key, const char * expected) {
    char value[64] = {};
    const int len = llama_model_meta_val_str(model, key, value, sizeof(value));
    return len == (int) std::strlen(expected) && std::strcmp(value, expected) == 0;
}

static int parse_int(const char * value, int min, int max) {
    char * end = nullptr;
    const long n = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || n < min || n > max) {
        throw std::runtime_error(std::string("integer out of range: ") + value);
    }
    return (int) n;
}

static double percentile(const std::vector<double> & sorted, double p) {
    return sorted[(size_t) std::ceil(p * sorted.size()) - 1];
}

static void usage() {
    std::fprintf(stderr, "usage: tt-replay --model FILE --device CPU|HTP0 [--frames N] [--warmup N] "
                         "[--context-frames N] [--threads N] [--kv unified|separate] [--flash-attn on|off] [--dump FILE]\n");
}

static int run(int argc, char ** argv) {
    const char * model_path = nullptr;
    const char * device = nullptr;
    const char * dump_path = nullptr;
    int frames = 64;
    int warmup = 8;
    int context_frames = 256;
    int threads = 1;
    bool kv_unified = true;
    auto flash_attn = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            usage();
            return 0;
        }
        if (++i == argc) {
            throw std::runtime_error("missing value for " + arg);
        }
        const std::string value = argv[i];
        if (arg == "--model") {
            model_path = argv[i];
        } else if (arg == "--device") {
            device = argv[i];
        } else if (arg == "--dump") {
            dump_path = argv[i];
        } else if (arg == "--frames") {
            frames = parse_int(argv[i], 1, 4096);
        } else if (arg == "--warmup") {
            warmup = parse_int(argv[i], 0, 4096);
        } else if (arg == "--context-frames") {
            context_frames = parse_int(argv[i], 1, 4096);
        } else if (arg == "--threads") {
            threads = parse_int(argv[i], 1, 128);
        } else if (arg == "--kv" && (value == "unified" || value == "separate")) {
            kv_unified = value == "unified";
        } else if (arg == "--flash-attn" && (value == "on" || value == "off")) {
            flash_attn = value == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        } else {
            throw std::runtime_error("invalid option or value: " + arg + " " + value);
        }
    }
    if (!model_path || !device || (std::strcmp(device, "CPU") && std::strcmp(device, "HTP0"))) {
        usage();
        return 1;
    }
    if (std::max(frames, warmup) > context_frames) {
        throw std::runtime_error("context-frames must cover the replay and warmup");
    }

    ggml_backend_load_all();
    const bool cpu = std::strcmp(device, "CPU") == 0;
    ggml_backend_dev_t devices[] = {nullptr, nullptr};
    if (!cpu) {
        devices[0] = ggml_backend_dev_by_name(device);
        if (!devices[0] || std::strcmp(ggml_backend_dev_description(devices[0]), "Hexagon")) {
            throw std::runtime_error("requested HTP0 device is unavailable");
        }
    }

    auto model_params = llama_model_default_params();
    model_params.devices = devices;
    model_params.n_gpu_layers = cpu ? 0 : -1;
    model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
    model_params.progress_callback = [](float, void *) { return true; };
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path, model_params), llama_model_free);
    if (!model) {
        throw std::runtime_error("cannot load model");
    }
    if (!has_metadata(model.get(), "general.architecture", "llama") ||
        !has_metadata(model.get(), "general.name", "voxtream2-temp_former") ||
        llama_model_n_layer(model.get()) != 12 || llama_model_n_embd_inp(model.get()) != n_embd ||
        llama_model_n_head(model.get()) != 16 || llama_model_n_head_kv(model.get()) != 4 ||
        llama_vocab_n_tokens(llama_model_get_vocab(model.get())) != n_vocab) {
        throw std::runtime_error("unexpected VoXtream3 temporal GGUF metadata");
    }
    if (context_frames > llama_model_n_ctx_train(model.get())) {
        throw std::runtime_error("context-frames exceeds the GGUF training context");
    }

    auto params = llama_context_default_params();
    params.n_ctx = n_seq * context_frames;
    params.n_batch = n_seq;
    params.n_ubatch = n_seq;
    params.n_seq_max = n_seq;
    params.n_outputs_max = n_seq;
    params.n_threads = threads;
    params.n_threads_batch = threads;
    params.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
    params.flash_attn_type = flash_attn;
    params.type_k = GGML_TYPE_F16;
    params.type_v = GGML_TYPE_F16;
    params.kv_unified = kv_unified;
    params.no_perf = true;
    const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), params), llama_free);
    if (!ctx || llama_n_seq_max(ctx.get()) != n_seq || llama_n_batch(ctx.get()) < n_seq ||
        llama_n_ubatch(ctx.get()) < n_seq || llama_n_ctx_seq(ctx.get()) < (uint32_t) context_frames) {
        throw std::runtime_error("cannot create the requested causal replay context");
    }

    float embd[n_seq * n_embd];
    llama_pos pos[n_seq];
    int32_t n_seq_id[n_seq] = {1, 1};
    llama_seq_id seq_id[n_seq] = {0, 1};
    llama_seq_id * seq_rows[n_seq] = {&seq_id[0], &seq_id[1]};
    int8_t output[n_seq] = {1, 1};
    const llama_batch batch = {n_seq, nullptr, embd, pos, n_seq_id, seq_rows, output};

    std::vector<double> elapsed;
    elapsed.reserve(frames);
    std::vector<float> dumped;
    if (dump_path) {
        dumped.reserve((size_t) frames * n_seq * n_vocab);
    }
    uint64_t fingerprint = 14695981039346656037ull;
    int last_top[n_seq] = {};

    for (int frame = -warmup; frame < frames; ++frame) {
        if (frame == 0 && warmup > 0) {
            llama_memory_clear(llama_get_memory(ctx.get()), true);
        }
        const int position = frame < 0 ? frame + warmup : frame;
        for (int seq = 0; seq < n_seq; ++seq) {
            pos[seq] = position;
            uint32_t seed = 0x6d2b79f5u ^ ((uint32_t) position * n_seq + seq);
            for (int col = 0; col < n_embd; ++col) {
                seed = 1664525u * seed + 1013904223u;
                embd[seq * n_embd + col] = ((int) (seed >> 21) - 1024) * (1.0f / 2048.0f);
            }
        }

        const auto start = std::chrono::steady_clock::now();
        const int rc = llama_decode(ctx.get(), batch);
        if (rc != 0) {
            throw std::runtime_error("llama_decode failed at position " + std::to_string(position) + ": " + std::to_string(rc));
        }
        const float * rows[n_seq] = {llama_get_logits_ith(ctx.get(), 0), llama_get_logits_ith(ctx.get(), 1)};
        const auto end = std::chrono::steady_clock::now();
        if (!rows[0] || !rows[1]) {
            throw std::runtime_error("missing temporal replay output");
        }
        if (frame < 0) {
            continue;
        }

        elapsed.push_back(std::chrono::duration<double, std::micro>(end - start).count());
        for (int seq = 0; seq < n_seq; ++seq) {
            const float * row = rows[seq];
            for (int col = 0; col < n_vocab; ++col) {
                if (!std::isfinite(row[col])) {
                    throw std::runtime_error("non-finite temporal replay output");
                }
                uint32_t bits;
                std::memcpy(&bits, row + col, sizeof(bits));
                for (int shift = 0; shift < 32; shift += 8) {
                    fingerprint = (fingerprint ^ ((bits >> shift) & 0xffu)) * 1099511628211ull;
                }
            }
            if (dump_path) {
                dumped.insert(dumped.end(), row, row + n_vocab);
            }
            last_top[seq] = (int) (std::max_element(row, row + n_logits) - row);
        }
    }

    if (dump_path) {
        std::ofstream dump(dump_path, std::ios::binary);
        dump.write(reinterpret_cast<const char *>(dumped.data()), dumped.size() * sizeof(float));
        dump.close();
        if (!dump) {
            throw std::runtime_error("cannot write output dump");
        }
    }
    std::sort(elapsed.begin(), elapsed.end());
    std::printf("requested_device=%s requested_flash_attn=%s kv=%s threads=%d frames=%d warmup=%d context=%u context_per_seq=%u\n",
            device, llama_flash_attn_type_name(flash_attn), kv_unified ? "unified" : "separate", threads, frames, warmup,
            llama_n_ctx(ctx.get()), llama_n_ctx_seq(ctx.get()));
    std::printf("p50_us=%.3f p95_us=%.3f output_shape=%dx%dx%d fingerprint_fnv1a64=%016llx last_semantic_argmax=%d,%d\n",
            percentile(elapsed, 0.50), percentile(elapsed, 0.95), frames, n_seq, n_vocab,
            (unsigned long long) fingerprint, last_top[0], last_top[1]);
    return 0;
}

int main(int argc, char ** argv) {
    llama_backend_init();
    int rc = 1;
    try {
        rc = run(argc, argv);
    } catch (const std::exception & err) {
        std::fprintf(stderr, "tt-replay: %s\n", err.what());
    }
    llama_backend_free();
    return rc;
}
