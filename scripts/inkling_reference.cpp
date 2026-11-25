// Tokenizer and numerical reference for the local llama.cpp build.
#define NOMINMAX
#include <windows.h>

#include "llama.h"
#include "ggml.h"

#include <array>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <vector>
#include <charconv>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

#define EXPORT extern "C" __declspec(dllexport)

namespace {

std::string utf8(const wchar_t * value) {
    const int count = WideCharToMultiByte(CP_UTF8, 0, value, -1, nullptr, 0, nullptr, nullptr);
    if (!count) throw std::runtime_error("invalid Windows path");
    std::string result(count, '\0');
    WideCharToMultiByte(CP_UTF8, 0, value, -1, result.data(), count, nullptr, nullptr);
    result.pop_back();
    return result;
}

struct Module {
    HMODULE handle;
    Module(const wchar_t * folder, const wchar_t * file) {
        const auto path = std::wstring(folder) + L"\\" + file;
        handle = LoadLibraryExW(path.c_str(), nullptr,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!handle) throw std::runtime_error("could not load a llama.cpp DLL");
    }
    ~Module() { FreeLibrary(handle); }
    Module(const Module &) = delete;
    Module & operator=(const Module &) = delete;
    template<class T> T symbol(const char * name) {
        auto address = GetProcAddress(handle, name);
        if (!address) throw std::runtime_error(std::string("missing export ") + name);
        return reinterpret_cast<T>(address);
    }
};

struct State {
    Module base, ggml, llama;
    #define FUNCTION(name) decltype(&::name) name = llama.symbol<decltype(&::name)>(#name)
    FUNCTION(llama_backend_init);
    FUNCTION(llama_model_default_params);
    FUNCTION(llama_model_load_from_file);
    FUNCTION(llama_model_free);
    FUNCTION(llama_model_get_vocab);
    FUNCTION(llama_vocab_n_tokens);
    FUNCTION(llama_tokenize);
    FUNCTION(llama_token_to_piece);
    FUNCTION(llama_vocab_is_eog);
    FUNCTION(llama_context_default_params);
    FUNCTION(llama_init_from_model);
    FUNCTION(llama_free);
    FUNCTION(llama_batch_get_one);
    FUNCTION(llama_decode);
    FUNCTION(llama_get_logits_ith);
    #undef FUNCTION
    using TensorRead = void (*)(const ggml_tensor *, void *, size_t, size_t);
    TensorRead read_tensor = base.symbol<TensorRead>("ggml_backend_tensor_get");
    std::unique_ptr<llama_model, decltype(llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(llama_free)> context{nullptr, llama_free};
    const llama_vocab * vocab = nullptr;
    float * trace = nullptr;
    int layers_seen = 0;
    bool bad_trace = false;

    State(const wchar_t * folder, const char * path, int depth, bool capture)
        : base(folder, L"ggml-base.dll"), ggml(folder, L"ggml.dll"), llama(folder, L"llama.dll") {
        if (depth) {
            ggml.symbol<decltype(&ggml_backend_load_all_from_path)>("ggml_backend_load_all_from_path")(utf8(folder).c_str());
        }
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.vocab_only = depth == 0;
        mp.n_gpu_layers = depth ? 99 : 0;
        model.reset(llama_model_load_from_file(path, mp));
        if (!model) throw std::runtime_error("could not load the GGUF");
        vocab = llama_model_get_vocab(model.get());
        if (llama_vocab_n_tokens(vocab) != 200058) throw std::runtime_error("unexpected tokenizer size");
        if (depth) {
            auto cp = llama_context_default_params();
            cp.n_ctx = depth;
            cp.n_batch = 32;
            cp.n_ubatch = 32;
            cp.n_threads = cp.n_threads_batch = 8;
            cp.type_k = cp.type_v = GGML_TYPE_F16;
            cp.swa_full = false;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            if (capture) {
                cp.cb_eval = State::callback;
                cp.cb_eval_user_data = this;
            }
            context.reset(llama_init_from_model(model.get(), cp));
            if (!context) throw std::runtime_error("could not create the reference context");
        }
    }

    static bool callback(ggml_tensor * t, bool ask, void * opaque) {
        auto & s = *static_cast<State *>(opaque);
        constexpr std::string_view prefix = "l_out-";
        const std::string_view name(t->name);
        if (!s.trace || !name.starts_with(prefix)) return !ask;
        int slot = -1;
        const char * end = name.data() + name.size();
        const auto parsed = std::from_chars(name.data() + prefix.size(), end, slot);
        if (parsed.ec != std::errc() || parsed.ptr != end || slot < 0 || slot >= 48) return !ask;
        if (!ask) {
            if (t->type != GGML_TYPE_F32 || t->ne[0] != 2304 || t->ne[1] != 1 || t->nb[0] != sizeof(float)) {
                s.bad_trace = true;
            } else {
                s.read_tensor(t, s.trace + slot * 2304, 0, 2304 * sizeof(float));
                ++s.layers_seen;
            }
        }
        return true;
    }
};

} // namespace

EXPORT State * inkling_ref_open(const wchar_t * folder, const char * path, int depth, int trace) {
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    try {
        return new State(folder, path, depth, trace != 0);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "Inkling reference: %s\n", error.what());
        return nullptr;
    }
}

EXPORT void inkling_ref_close(State * s) {
    delete s;
}

EXPORT int inkling_ref_tokenize(State * s, const char * text, int bytes, llama_token * out, int count) {
    return s->llama_tokenize(s->vocab, text, bytes, out, count, false, true);
}

EXPORT int inkling_ref_piece(State * s, int token, char * out, int bytes) {
    return s->llama_token_to_piece(s->vocab, token, out, bytes, 0, true);
}

EXPORT int inkling_ref_is_eog(State * s, int token) {
    return s->llama_vocab_is_eog(s->vocab, token);
}

EXPORT const float * inkling_ref_step(State * s, llama_token token, float * trace) {
    if (!s || !s->context) return nullptr;
    s->trace = trace;
    s->layers_seen = 0;
    s->bad_trace = false;
    const int status = s->llama_decode(s->context.get(), s->llama_batch_get_one(&token, 1));
    s->trace = nullptr;
    if (status || s->bad_trace || (trace && s->layers_seen != 48)) return nullptr;
    return s->llama_get_logits_ith(s->context.get(), -1);
}

#ifdef INKLING_REF_CLI
namespace {
std::vector<int32_t> read_indices(const wchar_t * filename) {
    const std::filesystem::path path(filename);
    const auto bytes = std::filesystem::file_size(path);
    if (!bytes || bytes % sizeof(int32_t)) throw std::runtime_error("invalid index file");
    std::vector<int32_t> result(bytes / sizeof(int32_t));
    std::ifstream input(path, std::ios::binary);
    if (!input.read(reinterpret_cast<char *>(result.data()), bytes)) throw std::runtime_error("could not read indices");
    return result;
}
} // namespace

int wmain(int argc, wchar_t ** argv) {
    if (argc != 9) {
        std::fprintf(stderr, "usage: inkling-reference RUNTIME GGUF CONTEXT IDS SELECTED LOGITS TRACE WARMUP\n");
        return 1;
    }
    try {
        const int context = std::stoi(argv[3]);
        auto tokens = read_indices(argv[4]);
        const auto selected = read_indices(argv[5]);
        const int warmup = std::stoi(argv[8]);
        if (tokens.size() > size_t(context) || warmup < 0 || size_t(warmup) >= tokens.size() ||
                !std::is_sorted(selected.begin(), selected.end()) || selected.front() < 0 ||
                size_t(selected.back()) >= tokens.size() ||
                std::adjacent_find(selected.begin(), selected.end()) != selected.end()) {
            throw std::runtime_error("invalid context or comparison positions");
        }
        const bool trace = std::wstring_view(argv[7]) != L"-";
        const auto model = utf8(argv[2]);
        std::unique_ptr<State, decltype(&inkling_ref_close)> engine(
            inkling_ref_open(argv[1], model.c_str(), context, trace), inkling_ref_close);
        if (!engine) return 1;
        std::ofstream logits(std::filesystem::path(argv[6]), std::ios::binary);
        std::ofstream traced;
        if (trace) traced.open(std::filesystem::path(argv[7]), std::ios::binary);
        if (!logits || (trace && !traced)) throw std::runtime_error("could not create result files");
        std::vector<float> layers(trace ? 48 * 2304 : 0);
        size_t row = 0;
        using Clock = std::chrono::steady_clock;
        auto begin = Clock::now();
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (i == size_t(warmup)) begin = Clock::now();
            const bool take = row < selected.size() && i == size_t(selected[row]);
            const float * y = inkling_ref_step(engine.get(), tokens[i], trace && take ? layers.data() : nullptr);
            if (!y) throw std::runtime_error("llama.cpp reference decode failed");
            if (take) {
                logits.write(reinterpret_cast<const char *>(y), 200058 * sizeof(float));
                if (trace) {
                    traced.write(reinterpret_cast<const char *>(layers.data()), layers.size() * sizeof(float));
                }
                ++row;
            }
            if ((i + 1) % 256 == 0) std::fprintf(stderr, "vulkan: %zu/%zu tokens\n", i + 1, tokens.size());
        }
        if (!logits || (trace && !traced)) throw std::runtime_error("could not write results");
        std::printf("%.9f\n", std::chrono::duration<double>(Clock::now() - begin).count());
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "Inkling reference: %s\n", error.what());
        return 1;
    }
}
#endif
