#include "llama/classifier_head.h"

#include <cstdint>
#include <gtest/gtest.h>
#include <initializer_list>
#include <optional>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>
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

RC_GTEST_PROP(ClassifierHead, TheOutputTensorDecidesBeforeTheClsTensor, ()) {
    const auto width = *rc::gen::inRange<std::int64_t>(1, 8192);
    const auto count = *rc::gen::inRange<std::int64_t>(1, 1024);
    // cls.weight could be a head by itself here.
    const TensorInfo cls = tensor("cls.weight", {width, 1});
    RC_ASSERT(outputs({tensor("cls.output.weight", {width, count}), cls}) ==
              static_cast<std::uint32_t>(count));
}

RC_GTEST_PROP(ClassifierHead, AnOmittedTrailingOneChangesNothing, ()) {
    const auto width = *rc::gen::inRange<std::int64_t>(1, 8192);
    const std::string name = *rc::gen::element<std::string>("cls.output.weight", "cls.weight");
    RC_ASSERT(outputs({tensor(name, {width})}) == 1U);
    RC_ASSERT(outputs({tensor(name, {width, 1})}) == 1U);
}

TEST(ClassifierHead, NoHeadWithoutAUsableTensor) {
    EXPECT_EQ(outputs({}), std::nullopt);
    EXPECT_EQ(outputs({tensor("cls.bias", {1}), tensor("cls.output.bias", {1})}), std::nullopt);
    EXPECT_EQ(outputs({tensor("cls.output.weight", {})}), std::nullopt);
}

} // namespace
