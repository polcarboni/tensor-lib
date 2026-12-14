#include "core/TensorImpl.hpp"
#include "core/TensorIterator.hpp"
#include "ops/ReductionOps.hpp"
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <stdexcept>
#include <cassert>

namespace tensor::ops::kernel
{
    template <typename scalar_t, typename Op>
    __global__ void reduction_cuda_kernel_impl_x() 
    {
        // placeholder
    }

} // namespace tensor::ops::kernel

namespace tensor::ops
{
    void ReduceSum::cuda(TensorIterator& iter, cudaStream_t stream) {
        throw std::logic_error("sum: CUDA reduction not implemented in tensor-lib 0.1.0");
    }

    void ReduceMul::cuda(TensorIterator& iter, cudaStream_t stream) {
        throw std::logic_error("mul (reduction): CUDA reduction not implemented in tensor-lib 0.1.0");
    }

    void ReduceMax::cuda(TensorIterator& iter, cudaStream_t stream) {
        throw std::logic_error("max: CUDA reduction not implemented in tensor-lib 0.1.0");
    }

    void ReduceMin::cuda(TensorIterator& iter, cudaStream_t stream) {
        throw std::logic_error("min: CUDA reduction not implemented in tensor-lib 0.1.0");
    }
    
} // namespace tensor::ops