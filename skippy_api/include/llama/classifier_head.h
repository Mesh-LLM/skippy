// T4 (docs/TYPE_DESIGN.md): presence first, count second. The head is the
// cls.output tensor (llama-arch.cpp:536, loaded by bert, modern-bert,
// neo-bert, qwen3, qwen3vl, qwen35, lfm2); n_cls_out defaults to 1 whether
// or not it exists, so it is only ever read as the width of a head proven
// present here. A ModelFamily is never an input to this decision (P0-B).
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include "llama/model_inventory.h"
#include "skippy/narrow.h"

namespace skippy::llama {

class ClassifierHead {
public:
    [[nodiscard]] static std::optional<ClassifierHead>
    detect(std::span<const probe::TensorInfo> inventory_sorted_by_name) noexcept {
        if (const auto outputs = outputs_of(inventory_sorted_by_name, "cls.output.weight")) {
            return ClassifierHead{*outputs};
        }
        // jina-bert-v2 scores with cls.weight itself. The other families give
        // that name to a square layer in front of cls.output.
        if (outputs_of(inventory_sorted_by_name, "cls.weight") == 1U) return ClassifierHead{1U};
        return std::nullopt;
    }

    [[nodiscard]] constexpr std::uint32_t outputs() const noexcept { return outputs_; }

private:
    /// The width from the tensor itself; n_cls_out only confirms it. A tensor
    /// stored with one dimension has one output: GGUF may omit a trailing 1.
    [[nodiscard]] static std::optional<std::uint32_t>
    outputs_of(std::span<const probe::TensorInfo> inventory_sorted_by_name,
               std::string_view name) noexcept {
        const auto found =
            std::ranges::lower_bound(inventory_sorted_by_name, name, {}, &probe::TensorInfo::name);
        if (found == inventory_sorted_by_name.end() || found->name != name) return std::nullopt;
        if (found->dimension_count == 0) return std::nullopt;
        if (found->dimension_count == 1) return 1U;
        return narrow<std::uint32_t>(found->dimensions[1]);
    }

    constexpr explicit ClassifierHead(std::uint32_t outputs) noexcept : outputs_(outputs) {}
    std::uint32_t outputs_;
};

// Pins (docs/TYPE_DESIGN.md T4): presence is structural, never nominal.
static_assert(!std::is_constructible_v<skippy::llama::ClassifierHead, std::uint32_t>);
static_assert(!std::is_default_constructible_v<skippy::llama::ClassifierHead>);

} // namespace skippy::llama
