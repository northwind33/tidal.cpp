#include "tidal/tidal.hpp"
#include "backend.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
void close(const tidal::Step & a, const tidal::Step & b, double tolerance) {
    require(a.position == b.position && a.logits.size() == b.logits.size(), "Speculative position/logit count differs");
    double square = 0, norm = 0;
    for (size_t i = 0; i < a.logits.size(); ++i) {
        square += std::pow(double(a.logits[i]) - b.logits[i], 2);
        norm += double(a.logits[i]) * a.logits[i];
    }
    if (std::sqrt(square / std::max(norm, 1e-20)) > tolerance)
        throw std::runtime_error("State after verification differs at position " + std::to_string(a.position));
    require(a.selections.size() == b.selections.size(), "Selection layer count differs");
    for (size_t i = 0; i < a.selections.size(); ++i)
        require(a.selections[i].tokens == b.selections[i].tokens, "Selection after verification differs");
}
std::string csv(const std::vector<int32_t> & ids) {
    std::string out;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) out += ',';
        out += std::to_string(ids[i]);
    }
    return out;
}
}

// Usage: tidal-drafter-test TARGET.gguf DRAFTER.gguf [auto|dspark|dspine|dflash2] [conf_threshold] [cuda|vulkan]
// Exercises DSpark, DSpine, and DFlash2 block-diffusion drafters on dummy models:
// placement reporting, speculative verification parity, prefill/decode path agreement,
// redraft idempotence, prompt-cache rollback truncation, and reset determinism.
int main(int argc, char ** argv) {
    try {
        if (argc < 3 || argc > 7)
            throw std::runtime_error("Usage: tidal-drafter-test TARGET.gguf DRAFTER.gguf [type] [conf] [cuda|vulkan] [strict_path=1|0]");
        const std::string target_path = argv[1];
        const std::string draft_path = argv[2];
        const auto draft_type = tidal::parse_drafter_type(argc > 3 ? argv[3] : "auto");
        float conf = 0.0f;
        if (argc > 4) {
            const std::string s = argv[4];
            const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), conf);
            if (ec != std::errc{} || end != s.data() + s.size())
                throw std::invalid_argument("Invalid confidence threshold");
        }
        const std::string backend = argc > 5 ? argv[5] : "cuda";
        const bool strict_path = argc > 6 ? std::string(argv[6]) != "0" : true;

        tidal::Options options = test_options(backend);
        options.max_draft_tokens = 7;
        options.draft_model = draft_path;
        options.draft_type = draft_type;
        options.draft_confidence_threshold = conf;

        tidal::Options plain = options;
        plain.max_draft_tokens = 0;
        plain.draft_model.clear();
        plain.draft_type = tidal::DrafterType::Auto;
        plain.draft_confidence_threshold = 0.0f;

        tidal::Engine reference(target_path, plain);
        tidal::Engine engine(target_path, options);
        require(engine.has_drafter(), "Engine must report has_drafter() == true");
        const auto info = engine.drafter_info();
        const auto & c = engine.config();
        require(info.enabled && !info.type.empty() && info.layers >= 1 && info.hidden == c.hidden &&
                info.block_size >= 2 && !info.target_layers.empty() &&
                info.parameters > 0 && info.weight_bytes > 0 && info.kv_bytes > 0,
                "DrafterInfo fields are invalid");

        // Verify placement reporting for draft weights and KV caches.
        uint64_t draft_weight_bytes = 0, draft_kv_bytes = 0;
        int draft_weight_tensors = 0, draft_kv_tensors = 0;
        for (const auto & p : engine.tensor_placements()) {
            if (p.component != "draft") continue;
            if (p.role == "weight") { ++draft_weight_tensors; draft_weight_bytes += p.bytes; }
            else if (p.role == "kv_cache") { ++draft_kv_tensors; draft_kv_bytes += p.bytes; }
        }
        require(draft_weight_tensors > 0 && draft_weight_bytes == info.weight_bytes,
                "Draft weight placements do not match DrafterInfo::weight_bytes");
        require(draft_kv_tensors == info.layers * 2 && draft_kv_bytes == info.kv_bytes,
                "Draft KV placements do not match DrafterInfo::kv_bytes");

        const int draft_k = std::min(options.max_draft_tokens, info.block_size - 1);
        std::vector<int32_t> prompt;
        for (int i = 0; i < 21; ++i) prompt.push_back((i * 13 + 5) % c.vocab);
        const int steps = std::min(24, c.context - int(prompt.size()) - 8);
        require(steps >= 10, "Context too small for drafter test");

        reference.prefill(prompt, false);
        std::vector<int32_t> expected;
        for (int i = 0; i < steps + 4; ++i) {
            expected.push_back(reference.sample());
            reference.decode(expected.back(), false);
        }

        engine.prefill(prompt, false);
        int32_t token = engine.sample();
        require(token == expected[0], "First sample differs from plain reference");
        const auto oracle_prompt = engine.draft(token, draft_k);

        size_t emitted = 1;
        int round = 0;
        while (int(emitted) < steps) {
            const int count = std::min(draft_k, 1 + (round % draft_k));
            const auto drafts = engine.draft(token, count);
            require(int(drafts.size()) <= count, "Drafter emitted more tokens than requested");
            if (conf == 0.0f) require(int(drafts.size()) == count, "Drafter returned fewer tokens than requested with conf=0");
            const auto out = engine.verify(token, drafts);
            require(!out.empty() && out.size() <= drafts.size() + 1, "Verification emitted invalid token count");
            for (auto t : out) {
                if (t != expected[emitted]) {
                    std::cerr << "round " << round << " emitted " << emitted << " got " << t << " expected " << expected[emitted] << '\n';
                    throw std::runtime_error("Speculative verification with block drafter changed greedy tokens");
                }
                ++emitted;
            }
            token = out.back();
            ++round;
        }
        const auto s = engine.statistics();
        require(s.speculative_verifications == uint64_t(round) && s.block_drafts >= uint64_t(round) &&
                s.mtp_drafts == 0 && s.speculative_accepted <= s.speculative_drafted,
                "Block drafter statistics mismatch");

        // Post-verification state must match plain replay.
        tidal::Engine replay(target_path, plain);
        replay.prefill(prompt, false);
        for (size_t i = 0; i + 1 < emitted; ++i) replay.decode(expected[i], false);
        close(replay.decode(token), engine.decode(token), batch_tolerance(options.backend));

        // Reset determinism: re-prefilling prompt must produce identical drafts.
        engine.reset();
        engine.prefill(prompt, false);
        require(engine.draft(expected[0], draft_k) == oracle_prompt, "Reset changed block-drafter outputs");

        // Path consistency: layer-major prefill, split hybrid prefill, and token-by-token decode
        // must produce identical drafts for the same sequence.
        std::vector<int32_t> sequence(prompt);
        sequence.insert(sequence.end(), expected.begin(), expected.begin() + 9);
        const int32_t next = expected[9];
        auto layer_options = options;
        layer_options.hybrid_batch_tokens = std::max(options.max_draft_tokens + 1, 8);
        // Ensure sequence.size() (30) > layer_options.hybrid_batch_tokens so prefill uses layer-major path.
        tidal::Engine whole(target_path, layer_options), mixed(target_path, options), stepped(target_path, options);
        whole.prefill(sequence, false);
        mixed.prefill({sequence.begin(), sequence.begin() + 25}, false);
        mixed.prefill({sequence.begin() + 25, sequence.end()}, false);
        stepped.prefill(prompt, false);
        for (size_t i = prompt.size(); i < sequence.size(); ++i) stepped.decode(sequence[i], false);
        const auto da = whole.draft(next, draft_k);
        const auto db = mixed.draft(next, draft_k);
        const auto dc = stepped.draft(next, draft_k);
        if (strict_path && (da != db || db != dc)) {
            std::cerr << "drafts whole=" << csv(da) << " mixed=" << csv(db) << " stepped=" << csv(dc) << '\n';
            throw std::runtime_error("Block-drafter outputs depend on prefill/decode execution path");
        }
        if (!strict_path && db != dc) {
            std::cerr << "drafts whole=" << csv(da) << " mixed=" << csv(db) << " stepped=" << csv(dc) << '\n';
            throw std::runtime_error("Block-drafter hybrid/decode outputs differ");
        }

        // Redrafting with a different anchor must not pollute the persistent drafter KV cache.
        stepped.draft((next + 1) % c.vocab, std::max(1, draft_k - 1));
        require(stepped.draft(next, draft_k) == dc, "Redrafting corrupted persistent drafter KV cache");

        // Prompt-cache rollback must truncate the drafter KV cache back to the checkpoint position.
        tidal::Engine cached(target_path, options);
        cached.prefill_cached(sequence, {}, false, {int(prompt.size())});
        cached.prefill_cached(prompt, {}, false);
        require(cached.draft(expected[0], draft_k) == oracle_prompt,
                "Prompt-cache checkpoint rollback did not restore drafter KV cache");

        std::cout << "DRAFTER_TYPE " << info.type << '\n';
        std::cout << "ORACLE_PROMPT_DRAFTS " << csv(oracle_prompt) << '\n';
        std::cout << "ORACLE_SEQ_DRAFTS " << csv(dc) << '\n';
        std::cout << "verified " << s.speculative_drafted << " drafts, accepted " << s.speculative_accepted
                  << " in " << round << " rounds (" << info.type << ")\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
