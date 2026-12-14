#include <catch2/catch_test_macros.hpp>
#include "TensorLib.hpp"

using namespace tensor;

TEST_CASE("add broadcasts {1} against {3,3,3}", "[binary][broadcast]") {
    auto a = TensorImpl({1}, 2.0);
    auto b = TensorImpl({3,3,3}, 1.0);
    auto out = add(a, b);
    REQUIRE(out.get_shape() == std::vector<size_t>{3, 3, 3});
    REQUIRE(out.get_total_size() == 27);
}

TEST_CASE("add broadcasts {4,1,3} against {1,2,3}", "[binary][broadcast]") {
    auto a = TensorImpl({4,1,3}, 1.0);
    auto b = TensorImpl({1,2,3}, 2.0);
    auto out = add(a, b);
    REQUIRE(out.get_shape() == std::vector<size_t>{4, 2, 3});
    REQUIRE(out.get_total_size() == 24);
}
