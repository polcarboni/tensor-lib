#include "core/TensorImpl.hpp"
#include "core/TensorIterator.hpp"
#include "ops/MatMulOps.hpp"
#include <cstdint>
#include <cassert>
#include <cmath>

namespace {
    template <typename T>
    void matmul_naive(const MatMulPlan& p, const T* A, const T* B, T* C) {
        for (size_t n = 0; n < p.batch; ++n) {
            const T* a = A + n * p.a.batch_stride;
            const T* b = B + n * p.b.batch_stride;
            T*       c = C + n * p.c.batch_stride;

            for (size_t i = 0; i < p.M; ++i) {
                for (size_t j = 0; j < p.N; ++j) {
                    T sum = static_cast<T>(0);
                    for (size_t k = 0; k < p.K; ++k) {
                        sum += a[i * p.a.stride_row + k * p.a.stride_col] *
                               b[k * p.b.stride_row + j * p.b.stride_col];
                    }
                    c[i * p.c.stride_row + j * p.c.stride_col] = sum;
                }
            }
        }
    }
}


namespace tensor::ops {
    
    void MatMul::cpu(TensorIterator& iter)
    {
        const auto dtype = iter.get_common_dtype();
        const MatmulPlan& plan = iter.matmul_plan();

        DISPATCH_FLOAT_TYPES(dtype, "matmul_cpu", ([&] {
            const scalar_t* A = iter.input_ptr<scalar_t>(0);
            const scalar_t* B = iter.input_ptr<scalar_t>(1);
            scalar_t*       C = iter.output_ptr<scalar_t>(0);

            matmul_naive<scalar_t>(plan, A, B, C);
        }));
    }
    
} // namespace tensor::ops