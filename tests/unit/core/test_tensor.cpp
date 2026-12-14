#include <catch2/catch_test_macros.hpp>
#include "core/Tensor.hpp"
#include <stdexcept>

using namespace tensor;

TEST_CASE("matmul is not implemented in 0.1.0", "[matmul]") {
    Tensor a({2, 2}, 1.0);
    Tensor b({2, 2}, 1.0);
    REQUIRE_THROWS_AS(a.matmul(b), std::logic_error);
}

#ifdef USE_CUDA
TEST_CASE("CUDA reductions are not implemented in 0.1.0", "[cuda][reduction]") {
    Tensor t({2, 3}, Device{DeviceType::CUDA, 0}, 1.0);
    REQUIRE_THROWS_AS(t.sum(), std::logic_error);
    REQUIRE_THROWS_AS(t.max({0}), std::logic_error);
}
#endif