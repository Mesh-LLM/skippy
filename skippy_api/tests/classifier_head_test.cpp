#include "llama/classifier_head.h"

#include <cstdint>
#include <gtest/gtest.h>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using skippy::llama::ClassifierHead;
using skippy::probe::TensorInfo;

TensorInfo tensor(std::string name, std::initializer_list<std::int64_t> dimensions) {
    TensorInfo info;
    info.name = std::move(name);
    for (const std::int64_t extent : dimensions) {
        info.dimensions.at(info.dimension_count++) = extent;
    }
    return info;
}

std::optional<std::uint32_t> outputs(const std::vector<TensorInfo>& sorted_by_name) {
    const auto head = ClassifierHead::detect(sorted_by_name);
    return head.has_value() ? std::optional{head->outputs()} : std::nullopt;
}

TEST(ClassifierHead, ReadsTheWidthOfTheOutputTensor) {
    EXPECT_EQ(outputs({tensor("cls.output.weight", {1024, 1})}), 1U);
    EXPECT_EQ(outputs({tensor("cls.output.weight", {1024, 3})}), 3U);
}

TEST(ClassifierHead, AnOutputTensorWithOneDimensionHasOneOutput) {
    // bge-reranker-v2-m3 files exist with (1024, 1) and with (1024).
    EXPECT_EQ(outputs({tensor("cls.output.weight", {1024}), tensor("cls.weight", {1024, 1024})}),
              1U);
}

TEST(ClassifierHead, AClsTensorIsAHeadOnlyWithOneOutput) {
    // jina-reranker-v1-tiny-en has no cls.output.weight.
    EXPECT_EQ(outputs({tensor("cls.weight", {384})}), 1U);
    EXPECT_EQ(outputs({tensor("cls.weight", {384, 1})}), 1U);
    // A square cls.weight is a hidden layer, not a head.
    EXPECT_EQ(outputs({tensor("cls.weight", {384, 384})}), std::nullopt);
}

TEST(ClassifierHead, NoHeadWithoutAUsableTensor) {
    EXPECT_EQ(outputs({}), std::nullopt);
    EXPECT_EQ(outputs({tensor("cls.bias", {1}), tensor("cls.output.bias", {1})}), std::nullopt);
    EXPECT_EQ(outputs({tensor("cls.output.weight", {})}), std::nullopt);
}

} // namespace
