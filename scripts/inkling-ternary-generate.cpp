#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <iostream>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

std::string unhex(const std::string & input) {
    if (input.size() % 2 != 0) throw std::runtime_error("invalid hex input");
    std::string text;
    for (size_t i = 0; i < input.size(); i += 2) {
        text.push_back(static_cast<char>(std::stoul(input.substr(i, 2), nullptr, 16)));
    }
    return text;
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> tokens(text.size() + 16);
    const auto count = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), false, true);
    if (count <= 0) throw std::runtime_error("tokenization failed");
    tokens.resize(count);
    return tokens;
}

void decode(llama_context * ctx, const std::vector<llama_token> & tokens, int start, int output_start) {
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx), llama_batch_ext_free);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
        if (idx < 0) throw std::runtime_error("batch add failed");
        const llama_pos position = start + static_cast<int>(i);
        if (!llama_batch_ext_set_pos(batch.get(), idx, &position) ||
            !llama_batch_ext_set_output_logits(batch.get(), idx, static_cast<int>(i) >= output_start)) {
            throw std::runtime_error("batch configuration failed");
        }
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        throw std::runtime_error("Metal decode failed");
    }
}

template<class T>
void array(const std::vector<T> & values) {
    std::cout << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << values[i];
    }
    std::cout << "]";
}

std::string detokenize(const llama_vocab * vocab, const std::vector<llama_token> & ids) {
    std::string text;
    for (const auto id : ids) {
        char buf[1024];
        const int size = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        if (size < 0) throw std::runtime_error("token piece exceeds buffer");
        text.append(buf, size);
    }
    return text;
}

std::string hex_encode(const std::string & text) {
    constexpr char chars[] = "0123456789abcdef";
    std::string encoded;
    encoded.reserve(text.size() * 2);
    for (const unsigned char octet : text) {
        encoded.push_back(chars[octet >> 4]);
        encoded.push_back(chars[octet & 15]);
    }
    return encoded;
}

size_t code_boundary(const std::string & text) {
    static const std::regex stop("\\n([ \\t]*```|def |class |if __name__|print\\(|assert |from |import )");
    std::smatch match;
    return std::regex_search(text, match, stop) ? match.position() : text.size();
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    ggml_backend_load_all();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 999;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], params), llama_model_free);
    if (!model) throw std::runtime_error("model failed to load");

    auto context = llama_context_default_params();
    context.n_ctx = 12288;
    context.n_batch = context.n_ubatch = 512;
    context.n_seq_max = 1;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), context), llama_free);
    if (!ctx) throw std::runtime_error("context failed");

    const auto * vocab = llama_model_get_vocab(model.get());
    const auto vocab_size = llama_vocab_n_tokens(vocab);
    const auto end_message = tokenize(vocab, "<|end_message|>");
    const auto end_sampling = tokenize(vocab, "<|content_model_end_sampling|>");
    if (end_message.size() != 1 || end_sampling.size() != 1) {
        throw std::runtime_error("expected single-token generation stops");
    }

    std::string mode, raw;
    int max_tokens;
    std::vector<llama_token> processed;
    while (std::cin >> mode >> max_tokens >> raw) {
        if ((mode != "code" && mode != "text") || max_tokens < 1 || max_tokens > 1024) {
            throw std::runtime_error("invalid generation request");
        }
        const auto prefix = tokenize(vocab, unhex(raw));
        if (prefix.size() + max_tokens > context.n_ctx) {
            std::cout << "{\"prompt_ids\":[],\"n_generated\":0,\"reason\":\"context\","
                         "\"completion_hex\":\"\"}" << std::endl;
            continue;
        }
        if (mode == "code" || prefix.size() <= processed.size() ||
            !std::equal(processed.begin(), processed.end(), prefix.begin())) {
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            processed.clear();
        }
        for (size_t offset = processed.size(); offset < prefix.size(); offset += context.n_batch) {
            const auto end = std::min(prefix.size(), offset + context.n_batch);
            const std::vector<llama_token> chunk(prefix.begin() + offset, prefix.begin() + end);
            decode(ctx.get(), chunk, static_cast<int>(offset), static_cast<int>(chunk.size()) - 1);
        }
        processed = prefix;

        std::string reason = "limit";
        std::vector<llama_token> generated;
        for (int i = 0; i < max_tokens; ++i) {
            const float * logits = llama_get_logits_ith(ctx.get(), -1);
            if (!logits) throw std::runtime_error("missing greedy logits");
            const auto next = static_cast<llama_token>(std::max_element(logits, logits + vocab_size) - logits);
            if (next == end_sampling.front() || (mode == "code" && next == end_message.front())) {
                reason = "eos";
                break;
            }
            generated.push_back(next);
            if (mode == "code" && generated.size() % 8 == 0) {
                const auto text = detokenize(vocab, generated);
                if (code_boundary(text) < text.size()) {
                    reason = "source_boundary";
                    break;
                }
            }
            if (i + 1 < max_tokens) {
                decode(ctx.get(), {next}, static_cast<int>(prefix.size()) + i, 0);
                processed.push_back(next);
            }
        }

        auto completion = detokenize(vocab, generated);
        if (mode == "code") completion.resize(code_boundary(completion));
        std::cout << "{\"prompt_ids\":";
        array(prefix);
        std::cout << ",\"n_generated\":" << generated.size() << ",\"reason\":\"" << reason
                  << "\",\"completion_hex\":\"" << hex_encode(completion) << "\"}" << std::endl;
    }
}
