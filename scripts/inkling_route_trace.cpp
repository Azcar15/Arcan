// Collect top-8 routes from the reference graph for each logical Inkling visit.
#define NOMINMAX
#include <windows.h>

#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

template<class Function>
Function symbol(HMODULE library, const char * name) {
    const auto fn = GetProcAddress(library, name);
    if (!fn) {
        throw std::runtime_error(std::string("missing export ") + name);
    }
    return reinterpret_cast<Function>(fn);
}

HMODULE load_module(const wchar_t * directory, const wchar_t * name) {
    const auto path = std::wstring(directory) + L"\\" + name;
    auto module = LoadLibraryExW(path.c_str(), nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!module) {
        throw std::runtime_error("could not load the reference library");
    }
    return module;
}

struct RouterTrace {
    using ReadTensor = void (*)(const ggml_tensor *, void *, size_t, size_t);
    ReadTensor read;
    std::vector<std::array<std::array<int32_t, 8>, 48>> rows;
    std::array<bool, 48> seen{};
    bool valid = true;

    static constexpr std::array<int, 4> activation_slots = {6, 20, 24, 36};
    static constexpr size_t width = 2304;
    std::array<std::array<std::array<float, width>, 2>, activation_slots.size()> activations{};
    std::array<std::array<bool, 2>, activation_slots.size()> activation_seen{};
    bool trace_activations = false;

    bool capture_activation(ggml_tensor * tensor, bool ask, std::string_view name) {
        const std::array<std::string_view, 2> prefixes = {"ffn_moe_logits-", "ffn_moe_out-"};
        for (size_t kind = 0; kind < prefixes.size(); ++kind) {
            const auto prefix = prefixes[kind];
            if (!name.starts_with(prefix)) {
                continue;
            }
            for (size_t index = 0; index < activation_slots.size(); ++index) {
                if (name.substr(prefix.size()) != std::to_string(activation_slots[index])) {
                    continue;
                }
                if (ask) {
                    return true;
                }
                const auto * source = kind == 0 ? tensor->src[1] : tensor;
                auto & row = activations[index][kind];
                auto & captured = activation_seen[index][kind];
                if (captured || !source || source->type != GGML_TYPE_F32 ||
                        source->ne[0] != width || source->ne[1] != 1 || source->nb[0] != sizeof(float)) {
                    valid = false;
                    return true;
                }
                read(source, row.data(), 0, row.size() * sizeof(float));
                captured = true;
                return true;
            }
        }
        return false;
    }

    void dump_activations(std::ostream & out) const {
        for (size_t index = 0; index < activation_slots.size(); ++index) {
            for (size_t kind = 0; kind < activation_seen[index].size(); ++kind) {
                if (!activation_seen[index][kind]) {
                    throw std::runtime_error("missing MoE activation at slot " + std::to_string(activation_slots[index]));
                }
                const auto & row = activations[index][kind];
                out.write(reinterpret_cast<const char *>(row.data()), row.size() * sizeof(float));
            }
        }
    }

    void reset(int tokens) {
        rows.clear();
        rows.resize(tokens);
        seen.fill(false);
        activation_seen = {};
        valid = true;
    }

    static bool read_route(ggml_tensor * tensor, bool ask, void * opaque) {
        auto & trace = *static_cast<RouterTrace *>(opaque);
        if (trace.rows.empty()) {
            return !ask;
        }
        constexpr std::string_view prefix = "ffn_moe_topk-";
        const std::string_view name(tensor->name);
        if (trace.trace_activations && trace.capture_activation(tensor, ask, name)) {
            return true;
        }
        if (!name.starts_with(prefix)) {
            return !ask;
        }
        const auto suffix = name.substr(prefix.size());
        int slot = -1;
        const auto parsed = std::from_chars(suffix.data(), suffix.data() + suffix.size(), slot);
        if (parsed.ec != std::errc() || parsed.ptr != suffix.data() + suffix.size() || slot < 0 || slot >= 48) {
            return !ask;
        }
        if (ask) {
            return true;
        }
        if (trace.seen[slot] || tensor->type != GGML_TYPE_I32 || tensor->ne[0] != 8 ||
                tensor->ne[1] != int64_t(trace.rows.size()) || tensor->nb[0] != sizeof(int32_t)) {
            trace.valid = false;
            return true;
        }
        for (size_t token = 0; token < trace.rows.size(); ++token) {
            auto & routes = trace.rows[token][slot];
            trace.read(tensor, routes.data(), tensor->nb[1] * token, routes.size() * sizeof(int32_t));
            trace.valid = trace.valid && std::all_of(routes.begin(), routes.end(), [](int32_t expert) {
                return expert >= 0 && expert < 128;
            });
        }
        trace.seen[slot] = true;
        return true;
    }

    void dump(std::ostream & out, int position, llama_token token) const {
        if (!valid || !std::all_of(seen.begin(), seen.end(), [](bool value) { return value; })) {
            throw std::runtime_error("expected 48 distinct top-8 tensors in a decode step, observed " +
                std::to_string(std::count(seen.begin(), seen.end(), true)));
        }
        const auto & slots = rows.front();
        out << "{\"position\":" << position << ",\"token\":" << token << ",\"routes\":[";
        for (size_t slot = 0; slot < slots.size(); ++slot) {
            out << (slot == 0 ? "[" : ",[");
            for (size_t pick = 0; pick < slots[slot].size(); ++pick) {
                out << (pick == 0 ? "" : ",") << slots[slot][pick];
            }
            out << ']';
        }
        out << "]}\n";
    }
};

int wmain(int argc, wchar_t ** argv) {
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    const wchar_t * activation_path = nullptr;
    if (argc >= 8 && std::wstring_view(argv[argc - 2]) == L"--moe-activations") {
        activation_path = argv[argc - 1];
        argc -= 2;
    }
    if (argc != 6 && argc != 7) {
        std::cerr << "usage: inkling-route-trace RUNTIME MODEL PROMPT_FILE STEPS TRACE_JSONL "
                     "[PREFILL_TOKENS] [--moe-activations TRACE_F32]\n";
        return 1;
    }
    try {
        auto llama = load_module(argv[1], L"llama.dll");
        auto ggml = load_module(argv[1], L"ggml.dll");
        auto base = load_module(argv[1], L"ggml-base.dll");
#define LLAMA(name) const auto name = symbol<decltype(&::name)>(llama, #name)
        LLAMA(llama_backend_init);
        LLAMA(llama_model_default_params);
        LLAMA(llama_context_default_params);
        LLAMA(llama_model_load_from_file);
        LLAMA(llama_model_free);
        LLAMA(llama_init_from_model);
        LLAMA(llama_free);
        LLAMA(llama_model_get_vocab);
        LLAMA(llama_tokenize);
        LLAMA(llama_vocab_n_tokens);
        LLAMA(llama_vocab_is_eog);
        LLAMA(llama_batch_get_one);
        LLAMA(llama_decode);
        LLAMA(llama_get_logits_ith);
        LLAMA(llama_state_get_size);
        LLAMA(llama_state_get_data);
        LLAMA(llama_state_set_data);
#undef LLAMA
        const auto load_backends = symbol<decltype(&ggml_backend_load_all_from_path)>(
            ggml, "ggml_backend_load_all_from_path");
        const std::filesystem::path runtime(argv[1]);
        const std::filesystem::path model_path(argv[2]);
        const int steps = std::stoi(argv[4]);
        if (steps < 1 || steps > 1024) {
            throw std::runtime_error("steps must be within 1..1024");
        }
        load_backends(runtime.string().c_str());
        llama_backend_init();
        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = 99;
        auto model = std::unique_ptr<llama_model, decltype(llama_model_free)>(
            llama_model_load_from_file(model_path.string().c_str(), model_params), llama_model_free);
        if (!model) {
            throw std::runtime_error("could not load the model");
        }
        auto * vocab = llama_model_get_vocab(model.get());
        std::ifstream prompt_file(std::filesystem::path(argv[3]), std::ios::binary);
        std::string prompt(std::istreambuf_iterator<char>(prompt_file), {});
        if (prompt.empty()) {
            throw std::runtime_error("could not read a nonempty prompt");
        }
        const int required = llama_tokenize(vocab, prompt.data(), int(prompt.size()), nullptr, 0, false, true);
        if (required >= 0 || required < -1000000) {
            throw std::runtime_error("unexpected tokenizer length");
        }
        std::vector<llama_token> tokens(-required);
        int count = llama_tokenize(vocab, prompt.data(), int(prompt.size()), tokens.data(), int(tokens.size()), false, true);
        if (count != int(tokens.size())) {
            throw std::runtime_error("tokenization failed");
        }
        if (argc == 7) {
            const int wanted = std::stoi(argv[6]);
            if (wanted < 1 || wanted > count) {
                throw std::runtime_error("PREFILL_TOKENS must be within the supplied prompt length");
            }
            const int tail = std::min(wanted, 128);
            tokens.erase(tokens.begin() + wanted - tail, tokens.end() - tail);
            count = wanted;
        }
        std::cerr << "trace prefill tokens: " << count << '\n';
        RouterTrace trace{symbol<RouterTrace::ReadTensor>(base, "ggml_backend_tensor_get")};
        trace.trace_activations = activation_path != nullptr;
        auto params = llama_context_default_params();
        params.n_ctx = std::max(2048, count + steps + 16);
        params.n_batch = 512;
        params.n_ubatch = 256;
        params.n_threads = 8;
        params.n_threads_batch = 8;
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        params.type_k = GGML_TYPE_Q4_0;
        params.type_v = GGML_TYPE_Q4_0;
        params.swa_full = false;
        params.cb_eval = nullptr;
        params.cb_eval_user_data = nullptr;
        auto context = std::unique_ptr<llama_context, decltype(llama_free)>(
            llama_init_from_model(model.get(), params), llama_free);
        if (!context) {
            throw std::runtime_error("could not create a context");
        }
        for (size_t start = 0; start < tokens.size(); start += params.n_batch) {
            const int width = int(std::min<size_t>(params.n_batch, tokens.size() - start));
            if (llama_decode(context.get(), llama_batch_get_one(tokens.data() + start, width))) {
                throw std::runtime_error("reference prefill failed");
            }
            if ((start + width) % 4096 == 0 || start + width == tokens.size()) {
                std::cerr << "prefilled " << start + width << '/' << tokens.size() << " tokens\n";
            }
        }
        const int vocab_size = llama_vocab_n_tokens(vocab);
        const auto pick_token = [&]() {
            const float * logits = llama_get_logits_ith(context.get(), -1);
            if (!logits) {
                throw std::runtime_error("reference decode has no logits");
            }
            return llama_token(std::max_element(logits, logits + vocab_size) - logits);
        };
        auto token = pick_token();
        std::vector<uint8_t> saved(llama_state_get_size(context.get()));
        if (saved.empty() || llama_state_get_data(context.get(), saved.data(), saved.size()) != saved.size()) {
            throw std::runtime_error("could not save the prefilled context");
        }
        context.reset();
        params.cb_eval = RouterTrace::read_route;
        params.cb_eval_user_data = &trace;
        context.reset(llama_init_from_model(model.get(), params));
        if (!context || llama_state_set_data(context.get(), saved.data(), saved.size()) != saved.size()) {
            throw std::runtime_error("could not restore the prefilled context for tracing");
        }
        std::vector<uint8_t>().swap(saved);
        std::ofstream out(std::filesystem::path(argv[5]), std::ios::binary);
        if (!out) {
            throw std::runtime_error("could not open the trace for writing");
        }
        std::ofstream activation_out;
        if (activation_path) {
            activation_out.open(std::filesystem::path(activation_path), std::ios::binary);
            if (!activation_out) {
                throw std::runtime_error("could not open the MoE activation trace for writing");
            }
        }
        for (int step = 0; step < steps; ++step) {
            if (step > 0) {
                token = pick_token();
            }
            if (llama_vocab_is_eog(vocab, token)) {
                break;
            }
            trace.reset(1);
            if (llama_decode(context.get(), llama_batch_get_one(&token, 1))) {
                throw std::runtime_error("reference decode failed");
            }
            trace.dump(out, count + step, token);
            if (activation_path) {
                trace.dump_activations(activation_out);
            }
        }
        if (!out || (activation_path && !activation_out)) {
            throw std::runtime_error("could not write the complete trace");
        }
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}




