#include "core/TensorImpl.hpp"
#include "core/TensorIterator.hpp"
#include "ops/OpsRegistry.hpp"
#include <algorithm>
#include <optional>
#include <numeric>

namespace tensor
{

    
    //               ##   ##  ####### ########  #####  ########     #####  ########  #####  
    //               ### ###  ##         ##    ##   ## ##     ##   ##   ##    ##    ##   ## 
    //               ## # ##  ##         ##    ##   ## ##     ##   ##   ##    ##    ##   ## 
    //               ##   ##  ######     ##    ####### ##     ##   #######    ##    ####### 
    //               ##   ##  ##         ##    ##   ## ##     ##   ##   ##    ##    ##   ## 
    //               ##   ##  ##         ##    ##   ## ##     ##   ##   ##    ##    ##   ## 
    //               ##   ##  #######    ##    ##   ## ########    ##   ##    ##    ##   ## 


    // -------------------------------------------------------------------------------------------------------------  
    //                                                METADATA VALIDATION
    // -------------------------------------------------------------------------------------------------------------

    ScalarType TensorIterator::compute_common_dtype_()
    {
        if (inputs_.empty() && outputs_.empty()) {
            return ScalarType::Float32;
        }

        ScalarType promoted = ScalarType::Bool;
        
        for (auto* input : inputs_)
        {
            if(!input) continue;
            promoted = promote_types(promoted, input->get_dtype());
        }
        
        for (auto* output : outputs_)
        {
            if(!output) continue;
            promoted = promote_types(promoted, output->get_dtype());
        }
        
        return promoted;
    }


    Device TensorIterator::compute_common_device_()
    {
        Device common_dev{};
        bool device_initialized = false;
        
        for (auto* output: outputs_)
        {
            if(!output) continue;

            if(!device_initialized) {
                common_dev = output->get_device();
                device_initialized = true;
            } else {
                if (output->get_device() != common_dev) {
                    throw std::runtime_error("TensorIterator: Expected tensor to be on the same device");
                }
            }
        }

            for (auto* input : inputs_)
            {
                if (!input) continue;

                if(!device_initialized) {
                    common_dev = input->get_device();
                    device_initialized = true;
                }
                else {
                    if (input->get_device() != common_dev) {
                        throw std::runtime_error("TensorIterator: Expected tensor to be on the same device");
                    }
                }
            }

            return common_dev;
        }


    bool TensorIterator::check_contiguous_()
    {
        for (auto* output : outputs_) {
            if(output && !output->is_contiguous()) {
                return false;
            }
        }

        for (auto* input: inputs_) {
            if (input && !input->is_contiguous()) {
                    return false;
            }
        }
        return true;
    }    

    bool TensorIterator::compute_requires_grad_() {

        for (auto* output : outputs_) {
            if(output && output->requires_grad()) {
                return true;
            }
        }

        for (auto* input: inputs_) {
            if (input && input->requires_grad()) {
                if (common_dtype_ == ScalarType::Float32 || common_dtype_ == ScalarType::Float64)
                    return true;
            }
        }
        return false;
    }   


    template<typename Op>
    void TensorIterator::validate_inputs_metadata_()
    {
        if (inputs_.size() != Op::num_inputs()) {
            throw std::runtime_error("Wrong number of inputs: " + std::to_string(inputs_.size()) +
                                        ", expected: " + std::to_string(Op::num_inputs()));
        }

        common_device_        = compute_common_device_();
        common_dtype_         = compute_common_dtype_();
        common_requires_grad_ = compute_requires_grad_();
    }

    //USES: reduction_axes_ (user input), broadcasted_strides_, broadcasted_shapes_
    bool TensorIterator::compute_contiguous_along_reduced_axes_()
    {
        // No reduction axes
        if(!reduction_axes_.has_value() || reduction_axes_->empty()) {
            return false;
        }

        const auto& axes_mask = is_reduced_dim_.value();

        if (axes_mask.size() != ndim_) {
            return false;
        }

        // All operands
        for (size_t op = 0; op < broadcasted_strides_.size(); ++op)
        {
            const auto& strides = broadcasted_strides_[op];
            const auto& shape   = broadcasted_shapes_[op];

            if (strides.size() != ndim_) {
                return false;
            }

            for (size_t d = 0; d < ndim_; ++d) {
                if (!axes_mask[d]) continue;

                size_t expected_stride;
                if (d + 1 == ndim_) {
                    expected_stride = 1;
                } else {
                    expected_stride = strides[d + 1] * shape[d + 1];
                }

                if (strides[d] != expected_stride) {
                    return false;
                }
            }
        }

        return true;
    }

    
    std::optional<std::vector<bool>> TensorIterator::compute_is_reduced_dim_(std::optional<std::vector<size_t>>& reduction_axes, size_t ndim)
    {
        if(!reduction_axes || reduction_axes.value().empty()) {
            // Full reduction with no axes provided
            return std::vector<bool>(ndim, true);
        } else {
            // Check is reduction axes are correctly provided
            for (auto& ax : *reduction_axes) {
                if (ax >= ndim) {
                    throw std::runtime_error("Reduction: the provided dimensions are not correct");
                } 
            }
        }

        // 0: non-reduced, 1: reduced
        std::vector<bool> is_reduced(ndim, false);
        for (size_t ax : *reduction_axes) {
            is_reduced[ax] = true;
        }    

        return is_reduced;
    }
      
    int TensorIterator::count_num_reduced_axes_(TensorImpl* input)
    {
        if (!reduction_axes_.has_value()) {
            return static_cast<int>(input->get_shape().size());
        } else {
            return static_cast<int>(reduction_axes_->size());
        }
    }



    //                                ######   ##     ##    ###    ########  ########  ######  
    //                               ##    ##  ##     ##   ## ##   ##     ## ##       ##    ## 
    //                               ##        ##     ##  ##   ##  ##     ## ##       ##       
    //                                ######   ######### ##     ## ########  ######    ######  
    //                                     ##  ##     ## ######### ##        ##             ## 
    //                               ##    ##  ##     ## ##     ## ##        ##       ##    ## 
    //                                ######   ##     ## ##     ## ##        ########  ######


    // -------------------------------------------------------------------------------------------------------------  
    //                                                SHAPES BROADCASTING
    // ------------------------------------------------------------------------------------------------------------- 

    /**
     * Checks the correct use of inline operations by validating the shape computed by the broadcasting
     * again the provided output shape tensors.
     */
    void TensorIterator::validate_output_shapes_(std::vector<std::vector<size_t>>& output_shapes,
                                                 std::vector<std::vector<size_t>>& computed_shapes)
    {
        const size_t out_offset = inputs_.size();

        if (computed_shapes.size() - out_offset != output_shapes.size()) {
            throw std::runtime_error("TensorIterator: number of computed output shapes (" +
                                        std::to_string(computed_shapes.size()) +
                                        ") does not match number of outputs (" +
                                        std::to_string(output_shapes.size()) + ")");
        }
        

        for (size_t i = 0; i < output_shapes.size(); ++i) {

            const auto& output_shape   = output_shapes[i];
            const auto& computed_shape = computed_shapes[out_offset + i];

            if (output_shape.size() != computed_shape.size()) {
                throw std::runtime_error("TensorIterator: output[" + std::to_string(i) +
                                         "] dimensionality mismatch: existing rank=" +
                                         std::to_string(output_shape.size()) +
                                         ", computed rank=" + std::to_string(computed_shape.size()));
            }

            for (size_t dim = 0; dim < computed_shape.size(); ++dim) {
                if(output_shape[dim] != computed_shape[dim]) {
                    throw std::runtime_error("TensorIterator: output[" + std::to_string(i) +
                                             "] shape mismatch at dim " + std::to_string(dim) +
                                             ": existing=" + std::to_string(output_shape[dim]) +
                                             ", computed=" + std::to_string(computed_shape[dim]));
                }
            }
        }
    }


    template <typename Op>
    std::vector<std::vector<size_t>> TensorIterator::broadcast_shapes_()
    {
        std::vector<std::vector<size_t>> computed_shapes;

        if constexpr      (Op::iter_kind() == IterationKind::ELEMENT_WISE)  computed_shapes = broadcast_shapes_elementwise_<Op>();
        else if constexpr (Op::iter_kind() == IterationKind::REDUCTION)     computed_shapes = broadcast_shapes_reduction_<Op>();
        else if constexpr (Op::iter_kind() == IterationKind::MATMUL)        computed_shapes = broadcast_shapes_matmul_<Op>();
        else if constexpr (Op::iter_kind() == IterationKind::COPY)          check_shapes_copy_<Op>();

        
        // =================================== OUTPUT SHAPES VALIDATION ===================================
        // TODO: also check the inplace_ data member? remove the data member?

        if constexpr (Op::iter_kind() != IterationKind::COPY) {
            if (!outputs_.empty()) {
                validate_output_shapes_(output_shapes_, computed_shapes);
            }
        }

        return computed_shapes;
    }

    template <typename Op>
    std::vector<std::vector<size_t>> TensorIterator::broadcast_shapes_elementwise_()
    {
        std::vector<std::vector<size_t>> computed_shapes;
        is_broadcasted_ = false;
        
        // ============================ FORWARD BROADCASTING ============================

        if (Op::get_direction() == Direction::FORWARD) {

            // ------------------------ SCALAR OPERATIONS ------------------------
            // WRONG: DOES NOT HAVE THE INPUTS
            if (scalar_) {
                is_broadcasted_ = true;
                computed_shapes[0] = inputs_[0]->get_shape();
                return computed_shapes;
            }

            // Check if input tensors are empty (throw if an input operand is empty)
            for (const auto& input : inputs_) {
                const auto& shape = input->get_shape();
                for (auto dim : shape) {
                    if (dim == 0) {
                        throw std::runtime_error("broadcast_shapes_elementwise: provided empty tensor");
                    }
                }
            }

            // Populate input shapes
            for (const auto& input : inputs_) {
                computed_shapes.push_back(input->get_shape());
            }

            // ---------------------- fast path 1: single operand ----------------------
            
            if (inputs_.size() == 1) {
                computed_shapes.push_back(inputs_[0]->get_shape());
                return computed_shapes;
                
            }
            
            // ---------------------- fast path 2: same shapes ----------------------

            const auto& first_shape = inputs_[0]->get_shape();

            // Check all inputs shapes against the first one
            for (size_t i = 1; i < inputs_.size(); ++i) {
                if (inputs_[i]->get_shape() != first_shape) {
                    is_broadcasted_ = true;
                    break;
                }
            }
            
            if (!is_broadcasted_) {
                computed_shapes.push_back(first_shape);
                return computed_shapes;
            }
                        
            // ------------------------- broadcasting logic -------------------------
            
            size_t max_rank = 0;
            
            for (auto& input : inputs_) {
                max_rank = std::max(max_rank, input->get_shape().size());
            }
            // Initialize the output shape with 1s
            std::vector<size_t> output_shape(max_rank, 1);
            
            // Iterate over inputs dimensions to update output_shape
            for (auto& input : inputs_) {
                
                auto input_shape  = input->get_shape();
                auto input_rank   = input_shape.size(); 
                size_t pad_offset = max_rank - input_rank;
                
                // Compare/accumulate input dimensions with broadcasting rules
                for (size_t i = 0; i < input_rank; ++i) {
                    size_t input_dim = input_shape[i];
                    size_t& output_dim = output_shape[i + pad_offset];
                    
                    if (input_dim == 1) {
                        continue;
                    } else if (output_dim == 1) {
                        output_dim = input_dim;
                    } else if (output_dim != input_dim) {
                        throw std::runtime_error("Incompatible shapes for broadcasting");
                    }
                }
            }

            computed_shapes.push_back(output_shape);
        }

        // ============================ BACKWARD BROADCASTING ============================

        else if (Op::get_direction() == Direction::BACKWARD) {
            throw std::runtime_error("backward elementwise shape broadcasting not implemented");
        }

        return computed_shapes;
    }  



    template <typename Op>
    std::vector<std::vector<size_t>> TensorIterator::broadcast_shapes_reduction_()
    {   

        /**
         * USED DATA MEMBERS: outputs_, inputs_, reduction_axes_, keepdims_
         * 
         * Compute and returns a vector of shapes, with one shape for each operation output.
         * 
         * Forward:
         * Single input  Single output only, throws if multiple I/O are provided. (Might be changed).
         * 
         * Compute full redcution when the reduction axes are not provided.
         */

        std::vector<std::vector<size_t>> computed_shapes;
       
        // ============================ FORWARD BROADCASTING ============================

        if (Op::get_direction() == Direction::FORWARD) {

            if(inputs_.size() != 1) {
                throw std::runtime_error("TensorIterator: reduction operations must have 1 input");
            }

            auto input       = inputs_[0];
            auto input_shape = input->get_shape();
            auto input_rank  = input_shape.size();

            computed_shapes.push_back(input_shape);

            // TODO: This condition is too redundant and should depend only on one of these (not wrong tho)
            if (!reduction_axes_ || (*reduction_axes_).empty() || num_reduced_axes_ == input_rank) {
                computed_shapes.push_back(std::vector<size_t>{1});
                return computed_shapes;
            }

            // auto& r_axes = *reduction_axes_;

            // // Full reduction (no axes provided), scalar output.
            // if (r_axes.empty()) {
            //     computed_shapes[0] = std::vector<size_t>{1};
            //     return computed_shapes;
            // }

            std::vector<size_t> output_shape;

            // Fill the output_shape vector according to reduction axes and keepdim
            for (size_t i = 0; i < input_rank; ++i) {
                if (is_reduced_dim_.value()[i]) {
                    if(keepdims_) {
                        output_shape.push_back(1);
                    }
                } else {
                    output_shape.push_back(input_shape[i]);
                }
            }

            computed_shapes.push_back(output_shape);
        }

        // ============================ BACKWARD BROADCASTING ============================
        
        else if (Op::get_direction() == Direction::BACKWARD) {
            throw std::runtime_error("Backward reduction: shape broadcasting not implemented");
        }

        return computed_shapes;
    }
    
    template <typename Op>
    std::vector<std::vector<size_t>> TensorIterator::broadcast_shapes_matmul_()
    {
        std::vector<std::vector<size_t>> computed_shapes;

        // ============================ FORWARD BROADCASTING ============================

        if (Op::get_direction() == Direction::FORWARD) {

            if (inputs_.size() != 2) {
                throw std::runtime_error("TensorIterator: Matmul must have 2 operands");
            }

            auto lhs_shape = inputs_[0]->get_shape();
            auto rhs_shape = inputs_[1]->get_shape();
            auto lhs_rank  = lhs_shape.size();
            auto rhs_rank  = rhs_shape.size();

            if (lhs_rank > 3 || rhs_rank > 3) {
                throw std::runtime_error("Matmul: inputs must be at most 3D");
            }

            if (lhs_rank == 3 && rhs_rank == 3 && lhs_shape[0] != rhs_shape[0] && lhs_shape[0] != 1 && rhs_shape[0] != 1) {
                throw std::runtime_error("Matmul: batch dimensions are incompatible");
            }

            // Output matrix shape
            size_t lhs_rows = lhs_shape[lhs_rank - 2];
            size_t lhs_cols = lhs_shape[lhs_rank - 1];
            size_t rhs_rows = rhs_shape[rhs_rank - 2];
            size_t rhs_cols = rhs_shape[rhs_rank - 1];

            if (lhs_cols != rhs_rows) {
                throw std::runtime_error("Matmul: inner dimensions do not match (" +
                                         std::to_string(lhs_cols) + " vs " +
                                         std::to_string(rhs_rows) + ")");
            }

            std::vector<size_t> output_shape;

            // Output batch size
            if (lhs_rank == 3 || rhs_rank == 3) {
                size_t lhs_batch = (lhs_rank == 3) ? lhs_shape[0] : 1;
                size_t rhs_batch = (rhs_rank == 3) ? rhs_shape[0] : 1;
                
                auto batch = std::max(lhs_batch, rhs_batch);
                output_shape.push_back(batch);
            }

            output_shape.push_back(lhs_rows);
            output_shape.push_back(rhs_cols);

            computed_shapes[0] = output_shape;
        }


        // ============================ BACKWARD BROADCASTING ============================

        else if (Op::get_direction() == Direction::BACKWARD) {
            throw std::runtime_error("Backward Matmul: shape broadcasting not implemented");
        }

        return computed_shapes;
    }
    
    template <typename Op>
    void TensorIterator::check_shapes_copy_()
    {

        // ============================ FORWARD BROADCASTING ============================

        if (Op::get_direction() == Direction::FORWARD) {

            if (inputs_.size() != 1) {
                throw std::runtime_error("TensorIterator: Copy operation must have 1 input");
            }

            auto input = inputs_[0];
            auto input_size = input->get_total_size();

            for (auto& output : outputs_) {
                if(output->get_total_size() != input_size) {
                    throw std::runtime_error("Copy operations: mismatch in input and output sizes");
                }
            
            }
        }

        // ============================ BACKWARD BROADCASTING ============================

        else if (Op::get_direction() == Direction::BACKWARD) {
            throw std::runtime_error("Backward Copy: shape broadcasting not implemented");
        }
    }







    //                                ######   ########  ########   ##  ########  ########  ######  
    //                               ##    ##     ##     ##     ##  ##  ##     ## ##       ##    ## 
    //                               ##           ##     ##     ##  ##  ##     ## ##       ##       
    //                                ######      ##     ########   ##  ##     ## ######    ######  
    //                                     ##     ##     ##   ##    ##  ##     ## ##             ## 
    //                               ##    ##     ##     ##    ##   ##  ##     ## ##       ##    ## 
    //                                ######      ##     ##     ##  ##  ########  ########  ######

    // -------------------------------------------------------------------------------------------------------------  
    //                                                  STRIDES BROADCASTING
    // -------------------------------------------------------------------------------------------------------------

    template <typename Op>
    std::vector<std::vector<size_t>> TensorIterator::compute_broadcast_strides_()
    {
        std::vector<std::vector<size_t>> computed_strides;

        if      constexpr (Op::iter_kind() == IterationKind::ELEMENT_WISE) computed_strides = compute_strides_elementwise_<Op>();
        else if constexpr (Op::iter_kind() == IterationKind::REDUCTION)    computed_strides = compute_strides_reduction_<Op>();
        else if constexpr (Op::iter_kind() == IterationKind::MATMUL)       computed_strides = compute_strides_matmul_<Op>();
        else if constexpr (Op::iter_kind() == IterationKind::COPY)         computed_strides = compute_strides_copy_<Op>();


        // =================================== OUTPUT STRIDES VALIDATION ===================================
        
        if (!outputs_.empty()) {
            const size_t offset = inputs_.size();

            for (size_t i = 0; i < outputs_.size(); ++i) {
                if (outputs_[i] == nullptr) continue;

                const size_t stride_idx = offset + i;
                if (stride_idx >= computed_strides.size()) continue;

                const std::vector<size_t>& computed_stride = computed_strides[stride_idx];
                const std::vector<size_t>& output_strides =  outputs_[i]->get_strides();

                // Hard check: computed strides size must match the output shape size for
                // non-reduction ops, or the input shape size for reduction ops (since
                // reductions collapse dimensions, output rank differs from input rank).
                if (Op::iter_kind() != IterationKind::REDUCTION) {
                    if (computed_stride.size() != output_strides.size()) {
                        throw std::runtime_error("TensorIterator: output[" + std::to_string(i) +
                                                "] stride rank (" + std::to_string(computed_stride.size()) +
                                                ") does not match shape rank (" +
                                                std::to_string(output_strides.size()) + ")");
                    }
                    
                    // Soft check: control if computed strides are different from original output strides
                    // TODO: change the name of the variable (computed_stride is the computed stride for the output) 
                    // but is too confusing
                    for (size_t dim = 0; dim < computed_stride.size(); ++dim) {
                        if (output_strides[dim] != computed_stride[dim]) {
                            std::cerr << "[TensorIterator] warning: output[" << i
                                        << "] stride mismatch at dim " << dim
                                        << ": existing=" << output_strides[dim]
                                        << ", computed=" << computed_stride[dim]
                                        << " — substituting computed strides\n";
                            break;   
                        }
                    }
                    outputs_[i]->set_strides(computed_stride);
                } else {
                    // SKIP FOR NOW REQUIRE SOME CHANGES
                }
                
            }
        }

        return computed_strides;
    }

    /**
     * Strides can be however changed due to the broadcasting logic.
     * TODO: provide fast path for operations that do not require it: filling, same size pointwise, other ...
     * 
     * Not sure how the forward and backward should be different. Maybe for this case
     * (element wise operations) can be the same, but not for the other ones.
     */
    template <typename Op>
    std::vector<std::vector<size_t>> TensorIterator::compute_strides_elementwise_()
    {
        /**
         * TODOFIX: this currently does not use the input tensors strides data member.
         *          these should be directly forwarded to the output if there is no
         *          broadcasting involved (same shapes). 
         * 
         *          Not 100% sure. Does this function manage noncontiguous? 
         */

        std::vector<std::vector<size_t>> all_strides;
        all_strides.reserve(inputs_.size() + outputs_.size());

        // ============================ FORWARD BROADCASTING ============================

        if constexpr (Op::get_direction() == Direction::FORWARD) {
            
            // ---------------------- SCALAR OPERATIONS ------------------------
            if (scalar_) {
                for (const auto& input : inputs_) {
                    if (input->get_shape().empty()) {
                        all_strides.push_back({0});
                    } else {
                        all_strides.push_back(input->get_strides());
                    }
                }

                for (size_t i = 0; i < outputs_.size(); ++i) {
                    if (outputs_[i]->get_shape().empty()) {
                        all_strides.push_back({0});
                    } else {
                        all_strides.push_back(outputs_[i]->get_strides());
                    }
                }
                return all_strides;
            }

            const std::vector<size_t>& target_shape = output_shapes_[0];
            size_t max_rank = target_shape.size();


            // ---------------------- input strides ------------------------
            
            for (const auto& input : inputs_) {

                const std::vector<size_t>& actual_shape = input->get_shape();
                const std::vector<size_t>& actual_strides = input->get_strides();

                size_t input_rank = actual_shape.size();
                size_t pad_offset = max_rank - input_rank;
                
                std::vector<size_t> broadcasted_strides(max_rank, 0);
                
                for (size_t i = 0; i < input_rank; ++i) {
                    if (actual_shape[i] != 1) {
                        broadcasted_strides[i + pad_offset] = actual_strides[i];
                    } else {
                        broadcasted_strides[i + pad_offset] = 0;
                    }
                }

                all_strides.push_back(std::move(broadcasted_strides));
            }
            

            // ---------------------- output strides ------------------------
            
            for (size_t i = 0; i < outputs_.size(); ++i) {
                std::vector<size_t> out_strides(max_rank);
                size_t current_stride = 1;

                for (int d = static_cast<int>(max_rank) - 1; d >= 0; --d) {
                    out_strides[d] = current_stride;
                    current_stride *= target_shape[d];
                }
                
                all_strides.push_back(std::move(out_strides));
            }
        }

        // ============================ BACKWARD BROADCASTING ============================

        else if constexpr (Op::get_direction() == Direction::BACKWARD) {
            throw std::runtime_error("TensorIterator: backward elementwise not implemented");
        }

        return all_strides;
    }


    /**
     * I am not sure how strides should behave for reduction operations. Both inputs and outputs have strides.
     * I assume that for a strided dimension the value is going to be 0.
     * 
     * Currently only supports single input and single output.
     * 
     * Input strides are forwarded 
     * Output strides are defined by copying the actual output stride value for unreduced dims
     * and 0 for reduced dims (The size is the same as the input).
     * 
     * NOTE: output iteration strides are different from the actual output tensors strides.
     */
    template <typename Op>
    std::vector<std::vector<size_t>> TensorIterator::compute_strides_reduction_()
    {
        std::vector<std::vector<size_t>> result;

        if (Op::get_direction() == Direction::FORWARD) {
            
            // Identification of input reduced axis 
            auto input = inputs_[0]; 
            auto input_strides = input->get_strides(); 
            auto ndim = input_strides.size(); 

            result.push_back(input_strides);

            auto output = outputs_[0]; 
            const auto& output_strides = output->get_strides(); 
            
            // Output iterator strides definition
            std::vector<size_t> output_iter_strides;
            size_t output_axis_idx = 0;

            // output iterator strides population
            // reduced dimensions -> 0, non-reduced dimensions -> output_stride
            for (size_t i = 0; i < ndim; ++i) {
                if (is_reduced_dim_.has_value() && (*is_reduced_dim_)[i]) {
                    output_iter_strides.push_back(0);
                    if (keepdims_) {
                        output_axis_idx++;
                    }
                } else {
                    output_iter_strides.push_back(output_strides[output_axis_idx]);
                    output_axis_idx++;
                }
            }

            result.push_back(std::move(output_iter_strides));
        }

        else if (Op::get_direction() == Direction::BACKWARD) {
            throw std::runtime_error("TensorIterator: compute_strides_reduction_() backward not implemented");
        }

        return result;
    }
    
    template <typename Op>
    std::vector<std::vector<size_t>> TensorIterator::compute_strides_matmul_()
    {
        if (Op::get_direction() == Direction::FORWARD) {
            throw std::runtime_error("TensorIterator: compute_strides_matmul_() not implemented");
        }
        else if (Op::get_direction() == Direction::BACKWARD) {
            throw std::runtime_error("TensorIterator: compute_strides_matmul_() backward not implemented");
        }
    }
    
    template <typename Op>
    std::vector<std::vector<size_t>> TensorIterator::compute_strides_copy_()
    {
        if (Op::get_direction() == Direction::FORWARD) {
            throw std::runtime_error("TensorIterator: compute_strides_copy_() not implemented");
        }
        else if (Op::get_direction() == Direction::BACKWARD) {
            throw std::runtime_error("TensorIterator: compute_strides_copy_() backward not implemented");
        }
    }


    // -------------------------------------------------------------------------------------------------------------  
    //                                                  TYPES MATERIALIZATION
    // ------------------------------------------------------------------------------------------------------------- 
    
    void TensorIterator::materialize_inputs_()
    {
        for (size_t i = 0; i < inputs_.size(); ++i) {
            if (!inputs_[i] || inputs_[i]->get_dtype() == common_dtype_) continue;
            // This will produce a nested iterator call
            materialized_inputs_.push_back(std::make_unique<TensorImpl>(inputs_[i]->to_dtype(common_dtype_)));
            inputs_[i] = materialized_inputs_.back().get();
        }
    }






    //          ######    #######     ###    ##       ########  ######   ######  #### ##    ##  ######   
    //         ##    ##  ##     ##   ## ##   ##       ##       ##    ## ##    ##  ##  ###   ## ##    ##  
    //         ##        ##     ##  ##   ##  ##       ##       ##       ##        ##  ####  ## ##        
    //         ##        ##     ## ##     ## ##       ######    ######  ##        ##  ## ## ## ##   ####  
    //         ##        ##     ## ######### ##       ##             ## ##        ##  ##  #### ##    ##  
    //         ##    ##  ##     ## ##     ## ##       ##       ##    ## ##    ##  ##  ##   ### ##    ##  
    //          ######    #######  ##     ## ######## ########  ######   ######  #### ##    ##  ######
    

    // -------------------------------------------------------------------------------------------------------------  
    //                                                  DIMENSIONS COALESCING
    // ------------------------------------------------------------------------------------------------------------- 

    /**
     * If the merge decision depends on the nature of the operation (and the amount of inputs/outputs) the 
     * operation template provides data member with the number of inputs/outputs (for correctly selecting elements
     * of the shapes vector).
     * 
     * It probably does not.
     * 
     * TODO: must remove the explicit params or making this variadic
     */

    template <typename Op>
    std::vector<bool> TensorIterator::compute_merge_decision_(std::vector<std::vector<size_t>>& shapes,
                                                              std::vector<std::vector<size_t>>& strides)
    {
        std::vector<bool> merge_decision;
        
        if      constexpr (Op::iter_kind() == IterationKind::ELEMENT_WISE) merge_decision = compute_merge_decision_elementwise_<Op>(shapes, strides);
        else if constexpr (Op::iter_kind() == IterationKind::REDUCTION)    merge_decision = compute_merge_decision_reduction_<Op>(shapes, strides);
        else if constexpr (Op::iter_kind() == IterationKind::MATMUL)       merge_decision = compute_merge_decision_matmul_<Op>(shapes, strides);
        else if constexpr (Op::iter_kind() == IterationKind::COPY)         merge_decision = compute_merge_decision_copy_<Op>(shapes, strides);
        
        return merge_decision;
    }

    template <typename Op>
    std::vector<bool> TensorIterator::compute_merge_decision_elementwise_(std::vector<std::vector<size_t>>& shapes,
                                                                          std::vector<std::vector<size_t>>& strides)
    {
        // shapes = [inputs..., outputs...]: the iteration space is the output shape.
        const size_t out_idx = inputs_.size();

        // Rank 0/1: no dimensions that can be merged.
        if (shapes.size() <= out_idx || shapes[out_idx].size() <= 1) {
            throw std::runtime_error("TensorIterator: Rank 0/1 operator have no dimensions to coalesce.");
        }

        const auto& common_shape = shapes[out_idx];
        size_t num_dims = common_shape.size();
        size_t num_tensors = strides.size();

        std::vector<bool> merge_decisions;
        merge_decisions.reserve(num_dims - 1);

        bool merge_possible = false;

        for (size_t d = 0; d < num_dims - 1; ++d) {
            bool can_merge = true;
            
            // Check the contiguity condition for operands
            for (size_t t = 0; t < num_tensors; ++t) {
                const auto& t_strides = strides[t];
                
                // RULE: Shape[2,5], Strides [5,1] ->  5 == 5 * 1; true;
                if (t_strides[d] != common_shape[d + 1] * t_strides[d + 1]) {
                    can_merge = false;
                    break;
                }
            }

            if (can_merge) {
                merge_possible = true;
            }
            merge_decisions.push_back(can_merge);
        }

        if (!merge_possible) {
            throw std::runtime_error("TensorIterator: No dimensions are mergeable, coalesicng optimization unavailable");
        }

        return merge_decisions;
    }

    template <typename Op>
    std::vector<bool> TensorIterator::compute_merge_decision_reduction_(std::vector<std::vector<size_t>>& shapes,
                                                                        std::vector<std::vector<size_t>>& strides)
    {

        // Rank 0/1: no dimensions that can be merged.
        if (shapes.empty() || shapes[0].size() <= 1) {
            throw std::runtime_error("TensorIterator: Rank 0/1 operator have no dimensions to coalesce.");
        }

        const auto& common_shape = shapes[0];
        size_t rank              = common_shape.size();
        
        auto input_strides  = strides[0];
        auto output_strides = strides[1];
        
        // merge rule definition
        std::vector<bool> merge_decisions;
        merge_decisions.reserve(rank - 1);
        
        bool merge_possible = false;

        for (size_t d = 0; d < rank - 1; ++d) {
            bool can_merge = true;
            bool cur_reduced  = (*is_reduced_dim_)[d];
            bool next_reduced = (*is_reduced_dim_)[d + 1];

            // Non-reduced dims cannot be merged with reduced dims
            if (cur_reduced != next_reduced) {
                can_merge = false;
            }

            // Input/output contiguity checks: must be both contiguous
            if (can_merge) {
                if (input_strides[d] != common_shape[d + 1] * input_strides[d + 1]) {
                    can_merge = false;
                }

                if (output_strides[d] != common_shape[d + 1] * output_strides[d + 1]) {
                    can_merge = false;
                }
            }
            merge_decisions.push_back(can_merge);
            if(can_merge) merge_possible = true;
        }
        
        if (!merge_possible) {
            throw std::runtime_error("TensorIterator: No dimensions are mergeable, coalescing optimization unavailable");
        }

        return merge_decisions;
    }

    template <typename Op>
    std::vector<bool> TensorIterator::compute_merge_decision_matmul_(std::vector<std::vector<size_t>>& shapes,
                                                                     std::vector<std::vector<size_t>>& strides)
    {
        return {}; // placeholder
    }

    template <typename Op>
    std::vector<bool> TensorIterator::compute_merge_decision_copy_(std::vector<std::vector<size_t>>& shapes,
                                                                   std::vector<std::vector<size_t>>& strides)
    {
        return {}; // placeholder
    }



    
    std::vector<size_t> TensorIterator::apply_merge_to_shape_(std::vector<size_t>& shape,
                                                              std::vector<bool>& merge_decision)
    {
        if (shape.empty()) return {};

        std::vector<size_t> new_shape;
        size_t current_dim_size = shape[0];

        for (size_t i = 0; i < merge_decision.size(); ++i) {
            if (merge_decision[i]) {
                current_dim_size *= shape[i + 1];
            } else {
                new_shape.push_back(current_dim_size);
                current_dim_size = shape[i + 1];
            }
        }
        new_shape.push_back(current_dim_size);

        return new_shape;
    }

    std::vector<std::vector<size_t>> TensorIterator::apply_merge_to_strides_(std::vector<std::vector<size_t>>& strides,
                                                                             std::vector<bool>& merge_decision)
    {
        if (strides.empty()) return {};

        size_t num_tensors = strides.size();
        std::vector<std::vector<size_t>> new_strides;
        new_strides.reserve(num_tensors);

        for (size_t t = 0; t < num_tensors; ++t) {
            const auto& t_strides = strides[t];
            std::vector<size_t> new_t_strides;

            for (size_t i = 0; i < merge_decision.size(); ++i) {
                if (!merge_decision[i]) {
                    new_t_strides.push_back(t_strides[i]);
                }
            }
            new_t_strides.push_back(t_strides.back());

            new_strides.push_back(std::move(new_t_strides));
        }

        return new_strides;
    }


    template <typename Op>
    bool TensorIterator::coalesce_dimensions_(std::vector<std::vector<size_t>>& shapes,
                                              std::vector<std::vector<size_t>>& strides)
    {
        try
        {
            std::vector<bool> merge_decision = compute_merge_decision_<Op>(shapes, strides);

            // Element-wise: the iteration space is the output shape (after the inputs).
            // Other kinds keep using the first shape.
            const size_t space_idx = (Op::iter_kind() == IterationKind::ELEMENT_WISE) ? inputs_.size() : 0;
            auto new_common_shape  = apply_merge_to_shape_  (shapes[space_idx], merge_decision);
            auto new_strides       = apply_merge_to_strides_(strides,           merge_decision);
            
            strides = std::move(new_strides);
            
            // Assign the same shape to all operators if coalescing is correctly executable.
            for (auto& shape : shapes) {
                shape = new_common_shape;
            }
            
            return true;
        } catch (...)
        {
            // Coalescing is not possible
            return false;
        }
    }









    //      ########  ##    ##  ########  ########  ########  ########    ###     ######   ########  ######  
    //         ##     ###   ##     ##     ##        ##     ## ##         ## ##   ##    ##  ##       ##    ## 
    //         ##     ####  ##     ##     ##        ##     ## ##        ##   ##  ##        ##       ##       
    //         ##     ## ## ##     ##     ######    ########  ######   ##     ## ##        ######    ######  
    //         ##     ##  ####     ##     ##        ##   ##   ##       ######### ##        ##             ## 
    //         ##     ##   ###     ##     ##        ##    ##  ##       ##     ## ##    ##  ##       ##    ## 
    //      ########  ##    ##     ##     ########  ##     ## ##       ##     ##  ######   ########  ######
    



    // =============================================================================================================  
    // =============================================================================================================  
    //                                                PUBLIC INTERFACES
    // =============================================================================================================
    // =============================================================================================================

    // -------------------------------------------------------------------------------------------------------------  
    //                                                      GETTERS
    // ------------------------------------------------------------------------------------------------------------- 
    
    std::vector<TensorImpl*> TensorIterator::get_outputs() { return outputs_; }
    
    bool TensorIterator::get_inplace()              { return inplace_; }
    ScalarType TensorIterator::get_common_dtype()   { return common_dtype_; }
    Device TensorIterator::get_common_device()      { return common_device_; }
    bool TensorIterator::get_common_is_contiguous() { return common_is_contiguous_; }
    bool TensorIterator::get_common_requires_grad() { return common_requires_grad_; }
    bool TensorIterator::get_scalar()               { return scalar_; }
    bool TensorIterator::get_keepdims() const       { return keepdims_; }
    bool TensorIterator::get_is_broadcasted() const { return is_broadcasted_; }

    bool TensorIterator::get_contiguous_along_reduced_axes() const { return contiguous_along_reduced_axes_; }
    int  TensorIterator::get_num_reduced_axes() const              { return num_reduced_axes_; }
    std::optional<std::vector<bool>> TensorIterator::get_is_reduced_dim() const { return is_reduced_dim_; }
    std::optional<std::vector<size_t>> TensorIterator::get_reduction_axes() const { return reduction_axes_; }

    ScalarType TensorIterator::get_input_dtype() const { return inputs_[0]->get_dtype(); }


    void TensorIterator::set_inplace(bool val) { inplace_ = val; }
    void TensorIterator::set_reduction_axes(std::optional<std::vector<size_t>> axes) { reduction_axes_ = std::move(axes); }
    void TensorIterator::set_keepdims(bool keepdims) { keepdims_ = keepdims; }
    void TensorIterator::set_scalar(bool scalar)     { scalar_ = scalar; }


    // -------------------------------------------------------------------------------------------------------------  
    //                                                KERNEL INTERFACES
    // -------------------------------------------------------------------------------------------------------------

    void* TensorIterator::input_data(int idx)
    {
        if (idx < 0 || static_cast<size_t>(idx) >= inputs_.size())
            throw std::out_of_range("input_data: out_of range");
        return inputs_[idx]->data_ptr();
    }

    const void* TensorIterator::input_data(int idx) const
    {
        return nullptr; // placeholder
    }
    
    void* TensorIterator::output_data(int idx)
    {
        if (idx < 0 || idx >= static_cast<int>(outputs_.size()))
        throw std::out_of_range("output_data: index out of range");
        return outputs_[idx]->data_ptr();
    }

    const void* TensorIterator::output_data(int idx) const
    {
        return nullptr; // placeholder
    }
    

    // ---------------------------- GRAD ----------------------------
    
    void* TensorIterator::output_grad_data(int idx)
    {
        return nullptr; // placeholder
    }
    
    const void* TensorIterator::output_grad_data(int idx) const
    {
        return nullptr; // placeholder
    }
    
    // ---------------------------- TEMPLATED POINTERS ----------------------------


    template <typename T>
    T* TensorIterator::input_ptr(int idx)
    {
        return static_cast<T*>(input_data(idx));
    }

    template <typename T>
    T* TensorIterator::output_ptr(int idx)
    {
        return static_cast<T*>(output_data(idx));
    }

    /**
     * TODO: add missing interfaces for:
     *  - get_ndim(): number of dimensions of the operators (can be coalesced)
     *  - get_shapes(): shapes of the operands
     *  - get_strides(): strides of the operands
     * 
     *  Needed with the pointer to the data storage for the implementation of the operations.
     */


    size_t TensorIterator::get_ndim()  const { return ndim_; }
    size_t TensorIterator::get_numel() const { return numel_; }
    const std::vector<size_t>& TensorIterator::get_shape() const { return shape_; }

    const std::vector<size_t>& TensorIterator::get_strides(int arg_idx) const
    {
        return broadcasted_strides_[arg_idx];
    }


    size_t TensorIterator::get_stride(int arg_idx, int dim_idx) const
    {
        return broadcasted_strides_[arg_idx][dim_idx];
    }


    template <typename Op>
    size_t TensorIterator::compute_numel_(const std::vector<std::vector<size_t>>& broadcasted_strides) {
        
        /**
         * TODO: missing logic for the backward version.
         * TODO: fix unconsistent approach (use of strides and shapes). Requires fixing shapes first. 
         */

        auto shape_numel = [](const std::vector<size_t>& shape) -> size_t {
            return std::accumulate(shape.begin(), shape.end(), size_t(1), std::multiplies<size_t>{});
        };

        if constexpr (Op::iter_kind() == IterationKind::ELEMENT_WISE) {

            // The number of elements is based on the shape of the output:
            // each element of the output is computed by an operation (an element).
            // broadcasted_shapes_ = [inputs..., outputs...]

            return shape_numel(broadcasted_shapes_[inputs_.size()]);
        }

        else if constexpr (Op::iter_kind() == IterationKind::COPY) {
            return shape_numel(broadcasted_shapes_[0]);
        }

        else if constexpr (Op::iter_kind() == IterationKind::REDUCTION) {
            return shape_numel(inputs_[0]->get_shape());
        }
        
        else if constexpr (Op::iter_kind() == IterationKind::MATMUL) {
            
            // The numel should be the size of the output. With each element consuming
            // a row of lhs and a col of rhs.
            
            throw std::runtime_error("compute_numel_: not implemented for MATMUL");
        }

        return 0;
    }


    template <typename Op>
    size_t TensorIterator::compute_ndim_(const std::vector<std::vector<size_t>>& broadcasted_strides) {
        
        if constexpr (Op::iter_kind() == IterationKind::ELEMENT_WISE ||
                      Op::iter_kind() == IterationKind::COPY         ||
                      Op::iter_kind() == IterationKind::REDUCTION) {
            
            if (broadcasted_strides.empty()) {
                return 0;
            }
            
            // Broadcasted strides have all the same rank
            return broadcasted_strides[0].size();
        }
        
        else if constexpr (Op::iter_kind() == IterationKind::MATMUL) {  
            throw std::runtime_error("compute_ndim_: not implemented for MATMUL");
        }
    }
        
    template <typename Op>
    std::vector<size_t> TensorIterator::compute_shape_() {
        
        if constexpr(Op::iter_kind() == IterationKind::ELEMENT_WISE ||
                     Op::iter_kind() == IterationKind::COPY) {
            
            if (broadcasted_shapes_.empty()) {
                static const std::vector<size_t> empty_shape{};
                return empty_shape;
            }

            return broadcasted_shapes_[0];
        }

        if constexpr(Op::iter_kind() == IterationKind::REDUCTION) {
            return inputs_[0]->get_shape();
        }

        if constexpr(Op::iter_kind() == IterationKind::MATMUL) {
            throw std::runtime_error("Compute_shape_ non implemented for matmul");
        }


    }


    const std::vector<std::vector<size_t>>& TensorIterator::get_shapes() const {
        return broadcasted_shapes_;
    }
    
    // -------------------------------------------------------------------------------------------------------------  
    //                                                DISPATCHER INTERFACES
    // ------------------------------------------------------------------------------------------------------------- 

    void TensorIterator::add_input(TensorImpl* tensor)
    {
        inputs_.push_back(tensor);
    }
    
    void TensorIterator::add_output(TensorImpl* tensor)
    {
        outputs_.push_back(tensor);
        output_shapes_.push_back(tensor->get_shape());
    } 


    // ===================================================================================
    //                                 ITERATOR BUILD FUNCTION
    // ===================================================================================

    template <typename Op>
    void TensorIterator::build(const ScalarType cast_type)
    {
        validate_inputs_metadata_<Op>();

        // Calls tensorImpl.to_dtype() for all input tensors with type different than common_dtype_
        // and changes the inputs_ vector inplace.
        materialize_inputs_();
        

        if (Op::get_direction() == Direction::FORWARD)
        {
            if (outputs_.size() > 1) {
                throw std::runtime_error("Forward operation expects at most 1 output");
            }
            
            shape_ = compute_shape_<Op>();

            if (Op::iter_kind() == IterationKind::REDUCTION) {
                is_reduced_dim_   = compute_is_reduced_dim_(reduction_axes_, inputs_[0]->get_strides().size()); 
                num_reduced_axes_ = count_num_reduced_axes_(inputs_[0]);             
            }


            // UNARY CASTING OPERATION: uses the provided cast_type argument
            // TODO: add check also on the operation template (if std::is_base_of_v<CastOp, Op>)
            if (cast_type != ScalarType::EMPTY) {

                if (inputs_.size() > 1) {
                    throw std::runtime_error("build(): casting operations only support 1 input");
                }

                if(inputs_[0]->get_shape().empty()) {
                    throw std::runtime_error("Cannot cast an empty tensor");
                }
                common_dtype_ = cast_type;
            }

            broadcasted_shapes_ = broadcast_shapes_<Op>();
            output_shapes_ = {broadcasted_shapes_.begin() + inputs_.size(), broadcasted_shapes_.end()};

            // Create the synthesized output for operations that support lazy initialization
            if (outputs_.empty()) {
                outputs_.resize(1, nullptr);
            }

            if (!outputs_[0]) {
                nullary_output_ = std::make_unique<TensorImpl>(output_shapes_[0], common_dtype_, common_device_, common_requires_grad_);
                outputs_[0] = nullary_output_.get();
            }

            if(common_requires_grad_) {
                // Initialize grads: outputs_[0]->init_autograd_meta()
                // Store input shapes in output_tensor->autograd_meta_->grad_fn_->input_shapes_;
                //      required for backward pass
            }
        }
        
        // BACKWARD NOT IMPLEMENTED YET
        else if (Op::get_direction() == Direction::BACKWARD) {
            if (inputs_.size() != Op::num_outputs()) {
                throw std::runtime_error("Backward ERROR ....");}
            if (outputs_.size() != Op::num_inputs()) {
                throw std::runtime_error("Expected a grad tensor per forward input.");}
            for (size_t i = 0; i < Op::num_inputs(); i++) {
                if (!outputs_[i]) { throw std::runtime_error("Backward pass expects preallocatd tensors ..."); } 
                if (!outputs_[i]->requires_grad()) {throw std::runtime_error("Backward: tensor has no requires_grad_ ...");}}
        }


        common_is_contiguous_ = check_contiguous_();
        broadcasted_strides_  = compute_broadcast_strides_<Op>();
                
        if (Op::iter_kind() == IterationKind::REDUCTION) {
            contiguous_along_reduced_axes_ = compute_contiguous_along_reduced_axes_();
        }
        
        // TODO: wrong API. The reduction requires another arg. CHANGE THIS
        coalesce_dimensions_<Op>(broadcasted_shapes_, broadcasted_strides_);

        // Element-wise: the iteration space is the (possibly merged) output shape.
        // shape_ was computed above, before broadcasted_shapes_ existed.
        if constexpr (Op::iter_kind() == IterationKind::ELEMENT_WISE) {
            shape_ = broadcasted_shapes_[inputs_.size()];
        }

        numel_ = compute_numel_<Op>(broadcasted_strides_);
        ndim_  = compute_ndim_<Op>(broadcasted_strides_);
    }


    /* Explicit instantiations */

    #define INSTANTIATE_T(T)                            \
        template T* TensorIterator::input_ptr<T>(int);  \
        template T* TensorIterator::output_ptr<T>(int);

    INSTANTIATE_T(float)
    INSTANTIATE_T(double)
    INSTANTIATE_T(int32_t)
    INSTANTIATE_T(int64_t)
    INSTANTIATE_T(bool)

    #define INSTANTIATE_OP(Op)                                                      \
        template void TensorIterator::build<::tensor::ops::Op>(                     \
            const ScalarType                                                        \
        );                                                                          \
        template std::vector<bool>                                                  \
        TensorIterator::compute_merge_decision_<::tensor::ops::Op>(                 \
            std::vector<std::vector<size_t>>& shape,                                \
            std::vector<std::vector<size_t>>& strides                               \
        );                                                                          \
        template std::vector<bool>                                                  \
        TensorIterator::compute_merge_decision_elementwise_<::tensor::ops::Op>(     \
            std::vector<std::vector<size_t>>& shapes,                               \
            std::vector<std::vector<size_t>>& strides                               \
        );                                                                          \
        template std::vector<bool>                                                  \
        TensorIterator::compute_merge_decision_reduction_<::tensor::ops::Op>(       \
            std::vector<std::vector<size_t>>& shapes,                               \
            std::vector<std::vector<size_t>>& strides                               \
        );                                                                          \
        template std::vector<bool>                                                  \
        TensorIterator::compute_merge_decision_matmul_<::tensor::ops::Op>(          \
            std::vector<std::vector<size_t>>& shapes,                               \
            std::vector<std::vector<size_t>>& strides                               \
        );                                                                          \
        template std::vector<bool>                                                  \
        TensorIterator::compute_merge_decision_copy_<::tensor::ops::Op>(            \
            std::vector<std::vector<size_t>>& shapes,                               \
            std::vector<std::vector<size_t>>& strides                               \
        );                                                                          \
        template bool                                                               \
        TensorIterator::coalesce_dimensions_<::tensor::ops::Op>(                    \
            std::vector<std::vector<size_t>>& shapes,                               \
            std::vector<std::vector<size_t>>& strides                               \
        );                                                                          \
        template size_t                                                             \
        TensorIterator::compute_ndim_<::tensor::ops::Op>(                           \
            const std::vector<std::vector<size_t>>& broadcasted_strides             \
        );                                                                          \
        template size_t                                                             \
        TensorIterator::compute_numel_<::tensor::ops::Op>(                          \
            const std::vector<std::vector<size_t>>& broadcasted_strides             \
        );                                                                          \
        template std::vector<size_t>                                                \
        TensorIterator::compute_shape_<::tensor::ops::Op>();
    
    FOR_EACH_OP(INSTANTIATE_OP)

    #undef INSTANTIATE_T
    #undef INSTANTIATE_OP

} //namespace tensor