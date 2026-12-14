#include "core/Types.hpp"
#include "core/TensorImpl.hpp"
#include "core/Dispatchers.hpp"
#include "ops/OpsRegistry.hpp"
#include <cassert>
#include <cstddef>
#include <optional>
#include <random>

namespace tensor {

    // -------------------------------------------------------------------------------------------------------------  
    //                                              HELPER FUNCTIONS
    // -------------------------------------------------------------------------------------------------------------

    void TensorImpl::refresh_metadata()
    {
        // The function computes the values of: total_size_ and strides_ based on shape_ 
        if (shape_.empty()) {
            total_size_ = (storage_ == nullptr) ? 0 : 1;
            strides_.clear();
            contiguous_ = true;
            return;
        }
        
        // Compute total_size_
        total_size_ = 1;
        for (size_t dim : shape_)
            total_size_ *= dim;
        
        // Compute strides_
        if (strides_.empty()) {
            strides_.resize(shape_.size());
            strides_.back() = 1;
            for (int i = static_cast<int>(shape_.size()) - 2; i >= 0; --i) {
                strides_[i] = strides_[i + 1] * shape_[i + 1];
            }
        } else {
            if (strides_.size() != shape_.size())
                throw std::runtime_error("TensorImpl::refresh_metadata: strides and shape size mismatch");
        }

        contiguous_ = is_contiguous();
    }


    size_t TensorImpl::get_physical_offset(const std::vector<size_t>& indices) const
    {
        assert(indices.size() == shape_.size());

        size_t physical_offset = offset_;
        
        for (size_t i = 0; i < indices.size(); ++i) {
            physical_offset += indices[i] * strides_[i];
        }

        return physical_offset;
    }


    // -------------------------------------------------------------------------------------------------------------  
    //                                                  ACCESSORS
    // -------------------------------------------------------------------------------------------------------------        

    // -------------------------------------------- GETTERS ------------------------------------------------------

    std::vector<size_t>& TensorImpl::get_shape()   { return shape_; }
    std::vector<size_t>& TensorImpl::get_strides() { return strides_; }
    ScalarType TensorImpl::get_dtype()             { return dtype_; }
    size_t TensorImpl::get_total_size()            { return total_size_; }
    Device TensorImpl::get_device()                { return device_; }
    bool TensorImpl::requires_grad()               { return requires_grad_; }
    bool TensorImpl::get_contiguous()              { return contiguous_; }
    

    // -------------------------------------------- SETTERS ------------------------------------------------------

    void TensorImpl::set_shape(const std::vector<size_t>& shape)     { shape_ = shape; }
    void TensorImpl::set_strides(const std::vector<size_t>& strides) { strides_ = strides; }
    void TensorImpl::set_dtype(ScalarType dtype)                     { dtype_ = dtype; }
    void TensorImpl::set_total_size(size_t total_size)               { total_size_ = total_size; }
    void TensorImpl::set_device(const Device& device)                { device_ = device; }
    void TensorImpl::set_requires_grad(bool requires_grad)           { requires_grad_ = requires_grad; }
    void TensorImpl::set_contiguous(bool contiguous)                 { contiguous_ = contiguous; }




    // -------------------------------------------------------------------------------------------------------------  
    //                                                  CONSTRUCTORS
    // -------------------------------------------------------------------------------------------------------------
    
    // -------------------------------------- DEFAULT CONSTRUCTORS ----------------------------------------- 

    TensorImpl::TensorImpl() = default;
    TensorImpl::~TensorImpl() = default;

    TensorImpl::TensorImpl(const TensorImpl& other)
        : storage_(other.storage_), dtype_(other.dtype_), device_(other.device_), offset_(other.offset_),
            shape_(other.shape_), strides_(other.strides_), total_size_(other.total_size_),
            contiguous_(other.contiguous_), requires_grad_(other.requires_grad_) 
    {
        if (other.autograd_meta_)
            // Placeholder (empty autograd meta), should call the AutogradMeta copy constructor instead.
            autograd_meta_ = std::make_unique<grad::AutogradMeta>();
    }

    TensorImpl& TensorImpl::operator=(const TensorImpl& other)
    {
        if (this != &other) {
            TensorImpl temp(other);
            std::swap(*this, temp);
        }
        return *this;
    }

    TensorImpl::TensorImpl(TensorImpl&& other) noexcept = default;
    TensorImpl& TensorImpl::operator=(TensorImpl&& other) noexcept = default;


    // ------------------------------------ INITIALIZED CONSTRUCTORS -------------------------------------

    TensorImpl::TensorImpl(const std::vector<size_t>& shape,
                           ScalarType dtype,
                           Device device,
                           bool requires_grad,
                           void* src)
        : shape_(std::move(shape)), dtype_(dtype), device_(std::move(device)), requires_grad_(requires_grad)
    {
        refresh_metadata();

        if(total_size_ > 0) {
            storage_ = std::make_shared<Storage>(total_size_ * element_size(dtype_), device_);
        } else {
            storage_ = nullptr;
        }

        if (requires_grad_) {
            autograd_meta_ = std::make_unique<grad::AutogradMeta>();
        }

        if (src) {
            throw std::runtime_error("REFACTORED: TO BE IMPLEMENTED");
        }
    }
    
    TensorImpl::TensorImpl(const std::vector<size_t>& shape,
                double fill_value,
                ScalarType dtype,
                Device device,
                bool requires_grad)
        : TensorImpl(shape, dtype, device, requires_grad)
    {
        fill_const(fill_value);
    }
    
    
    // -------------------------------------------------------------------------------------------------------------  
    //                                              INDEXERS/ACCESSORS
    // -------------------------------------------------------------------------------------------------------------

    // -------------------------------------- DATA ACCESSORS HELPERS ----------------------------------------

    template <typename T>
    T* TensorImpl::data_ptr()
    {
        if (!storage_) return nullptr;
        return reinterpret_cast<T*>(static_cast<char*>(storage_->data()) + (offset_ * element_size(dtype_)));
    }

    void* TensorImpl::data_ptr() {
        if (!storage_) return nullptr;
        return static_cast<char*>(storage_->data()) + (offset_ * element_size(dtype_));
    }

    const void* TensorImpl::data_ptr() const
    {
        if (!storage_) return nullptr;
        return static_cast<const char*>(storage_->data()) + (offset_ * element_size(dtype_));
    }

    template <typename T>
    const T* TensorImpl::data_ptr() const
    {
        return static_cast<const T*>(data_ptr());
    }


    // -------------------------------------------- INDEXERS ----------------------------------------------

    // TODO: provide const version
    template <typename T>
    T& TensorImpl::operator()(const std::initializer_list<size_t>& indices)
    {
        if (get_scalar_type<T>() != get_dtype())
            throw std::runtime_error("operator(): type mismatch.");
        if (indices.size() != shape_.size())
            throw std::runtime_error("operator(): Index dimension mismatch");

        size_t idx = get_physical_offset(indices);
        return data_ptr<T>()[idx];
    }

    template <typename T>
    T& TensorImpl::operator()(const std::vector<size_t>& indices)
    {
        if (get_scalar_type<T>() != get_dtype())
            throw std::runtime_error("operator(): type mismatch.");
        if (indices.size() != shape_.size())
            throw std::runtime_error("operator(): Index dimension mismatch");

        size_t idx = get_physical_offset(indices);
        return data_ptr<T>()[idx];
    }

    // TODO: consider moving this to header (inline) to avoid the multiple explicit insantiations.
    template <typename T, typename... Indices>
    T& TensorImpl::operator()(Indices... indices)
    {
        if (get_scalar_type<T>() != get_dtype())
            throw std::runtime_error("operator(): Type mismatch");

        std::initializer_list<size_t> idx_list = {static_cast<size_t>(indices)...};
        if (idx_list.size() != shape_.size())
            throw std::runtime_error("operator(): Index dimension mismatch");

        size_t idx = get_physical_offset(idx_list);
        return data_ptr<T>()[idx];
    }

    TensorImpl TensorImpl::operator[](size_t index)
    {
        if (shape_.empty()) {
            throw std::runtime_error("operator[]: cannot index a 0-dim tensor.");
        }

        if (index >= shape_[0]) {
            throw std::out_of_range("Index out of range for dimension 0.");
        }

        // INCOMPLETE
        throw std::runtime_error("NOT IMPLEMENTED");
        return TensorImpl();  // placeholder return
    }

    // -------------------------------------------------------------------------------------------------------------  
    //                                          FILLING OPERATIONS
    // -------------------------------------------------------------------------------------------------------------

    void TensorImpl::fill_const(double value)
    {
        ops::dispatch_unary_inplace<ops::FillConst>(*this, value);
    }

    void TensorImpl::fill_arange(double start, double step)
    {
        ops::dispatch_unary_inplace<ops::FillArange>(*this, start, step);
    }

    void TensorImpl::fill_linspace(double start, double end)
    {
        ops::dispatch_unary_inplace<ops::FillLinspace>(*this, start, end);
    }

    void TensorImpl::fill_rand(double low, double high, uint64_t seed)
    {
        ops::dispatch_unary_inplace<ops::FillRandomUniform>(*this, low, high, seed);
    }
    
    void TensorImpl::fill_rand_normal(double mean, double stddev, uint64_t seed)
    {
        ops::dispatch_unary_inplace<ops::FillRandomNormal>(*this, mean, stddev, seed);
    }

    void TensorImpl::fill_eye() {

        if (get_shape().size() != 2) {
            throw std::runtime_error("fill_eye(): can be used only on 2D tensors");
        }

        if (shape_[0] != shape_[1]) {
            throw std::runtime_error("fill_eye(): tried to fill a non-squared 2D tensor");
        }

        ops::dispatch_unary_inplace<ops::FillEye>(*this, shape_[0]);
    }


    // -------------------------------------------------------------------------------------------------------------  
    //                                          UNARY OPERATIONS
    // -------------------------------------------------------------------------------------------------------------

    // --------------------------------------- GEOMETRIC OPERATIONS ----------------------------------------

    /* Checks if the strides represent a contiguous representation of data */
    bool TensorImpl::is_contiguous() const
    {
        // An empty tensor is considered as contiguous
        if (shape_.empty())
            return true;
        
        if (shape_.size() != strides_.size())
            return false;
        
        // Computes the strides backwards
        size_t expected_stride = 1;
        for (size_t i = shape_.size(); i-- > 0;) {
            
            // Tensor with a shape = 0 is empty -> contiguous
            if (shape_[i] == 0)
                return true;
            
            if (strides_[i] != expected_stride)
                return false;
            
            expected_stride *= shape_[i];
        }
        return true;
    }


    TensorImpl TensorImpl::contiguous() const
    {
        if (this->is_contiguous()) {
            return TensorImpl(*this);
        }

        return ops::dispatch_unary<ops::ContiguousOp>(const_cast<TensorImpl&>(*this));
    }

    void TensorImpl::contiguous_inplace()
    {
        if (this->is_contiguous()) {
            return;
        }

        // Does not use the inplace to avoid race condition when rearranging the data
        TensorImpl result = ops::dispatch_unary<ops::ContiguousOp>(const_cast<TensorImpl&>(*this));
        *this = std::move(result);
    }

    TensorImpl TensorImpl::view(const std::vector<size_t>& new_shape) const
    {
        /**
         * TODO: add support for shape inferring. Currently only support the use of explicit shapes.
         * TODO: add check for same shape (just copy the original)
         */

        if (!is_contiguous()) {
            throw std::runtime_error("view() called on a non-contiguous tensor. Call contiguous() first.");
        }

        size_t new_total = 1;
        for (size_t dim : new_shape) new_total *= dim;
        if (new_total != total_size_) {
            throw std::runtime_error("view(): shape is incompatible with the number of elements");
        }

        auto result = TensorImpl(*this);
        result.shape_ = new_shape;
        result.strides_ = {};
        result.refresh_metadata();

        result.autograd_meta_ = nullptr;
        
        // Autograd still not implemented
        // if (requires_grad_) {
        //     // std::make_unique<grad::AutogradMeta>();
        // }

        return result;
    }
    
    TensorImpl TensorImpl::reshape(const std::vector<size_t>& new_shape) const
    {
        if (this->is_contiguous()) {
            TensorImpl view = *this;
            view.shape_ = new_shape;
            view.strides_.clear();
            view.refresh_metadata();
            return view;
        }
        return this->contiguous().reshape(new_shape);
    }

    void TensorImpl::reshape_inplace(const std::vector<size_t>& new_shape)
    {
        if (!this->is_contiguous()) {
            contiguous_inplace();
        } 
        shape_ = new_shape;
        refresh_metadata();
    }

    TensorImpl TensorImpl::to_dtype(ScalarType target_dtype) const
    {
        if (this->dtype_ == target_dtype) {
            return TensorImpl(*this);
        }

        TensorImpl result = ops::dispatch_unary_casting<ops::UnaryCastOp>(const_cast<TensorImpl&>(*this), target_dtype);
        return TensorImpl(std::move(result));
    }


    // ------------------------------------------ UNARY OPERATIONS ------------------------------------------

    TensorImpl TensorImpl::neg() const {
        return ops::dispatch_unary<ops::UnaryNeg>(const_cast<TensorImpl&>(*this));
    }

    TensorImpl TensorImpl::abs() const {
        return ops::dispatch_unary<ops::UnaryAbs>(const_cast<TensorImpl&>(*this));
    }

    TensorImpl TensorImpl::exp() const {
        return ops::dispatch_unary<ops::UnaryExp>(const_cast<TensorImpl&>(*this));
    }

    TensorImpl TensorImpl::log() const {
        return ops::dispatch_unary<ops::UnaryLog>(const_cast<TensorImpl&>(*this));
    }


    TensorImpl TensorImpl::sigmoid() const {
        return ops::dispatch_unary<ops::UnarySigmoid>(const_cast<TensorImpl&>(*this));
    }

    TensorImpl TensorImpl::tanh() const {
        return ops::dispatch_unary<ops::UnaryTanh>(const_cast<TensorImpl&>(*this));
    }

    TensorImpl TensorImpl::relu() const {
        return ops::dispatch_unary<ops::UnaryRelu>(const_cast<TensorImpl&>(*this));
    }

    
    void TensorImpl::neg_inplace() {
        ops::dispatch_unary_inplace<ops::UnaryNeg>(*this);
    }

    void TensorImpl::abs_inplace() {
        ops::dispatch_unary_inplace<ops::UnaryAbs>(*this);
    }

    void TensorImpl::exp_inplace() {
        ops::dispatch_unary_inplace<ops::UnaryExp>(*this);
    }

    void TensorImpl::log_inplace() {
        ops::dispatch_unary_inplace<ops::UnaryLog>(*this);
    }

    void TensorImpl::sigmoid_inplace() {
        ops::dispatch_unary_inplace<ops::UnarySigmoid>(*this);
    }

    void TensorImpl::tanh_inplace() {
        ops::dispatch_unary_inplace<ops::UnaryTanh>(*this);
    }

    void TensorImpl::relu_inplace() {
        ops::dispatch_unary_inplace<ops::UnaryRelu>(*this);
    }


    // ------------------------------------------------------------------------------------------------------
    //                                           BINARY OPERATIONS
    // ------------------------------------------------------------------------------------------------------

    TensorImpl TensorImpl::add(const TensorImpl& other) const {
        return ops::dispatch_binary<ops::BinaryAdd>(
            const_cast<TensorImpl&>(*this),
            const_cast<TensorImpl&>(other)
        );
    }

    TensorImpl TensorImpl::sub(const TensorImpl& other) const {
        return ops::dispatch_binary<ops::BinarySub>(
            const_cast<TensorImpl&>(*this),
            const_cast<TensorImpl&>(other)
        );
    }

    TensorImpl TensorImpl::exp(const TensorImpl& other) const {
        return ops::dispatch_binary<ops::BinaryExp>(
            const_cast<TensorImpl&>(*this),
            const_cast<TensorImpl&>(other)
        );
    }

    TensorImpl TensorImpl::mul(const TensorImpl& other) const {
        return ops::dispatch_binary<ops::BinaryMul>(
            const_cast<TensorImpl&>(*this),
            const_cast<TensorImpl&>(other)
        );
    }

    TensorImpl TensorImpl::div(const TensorImpl& other) const {
        return ops::dispatch_binary<ops::BinaryDiv>(
            const_cast<TensorImpl&>(*this),
            const_cast<TensorImpl&>(other)
        );
    }

    void TensorImpl::add_inplace(const TensorImpl& other) {
        ops::dispatch_binary_inplace<ops::BinaryAdd>(*this, const_cast<TensorImpl&>(other));
    }

    void TensorImpl::sub_inplace(const TensorImpl& other) {
        ops::dispatch_binary_inplace<ops::BinarySub>(*this, const_cast<TensorImpl&>(other));
    }

    void TensorImpl::exp_inplace(const TensorImpl& other) {
        ops::dispatch_binary_inplace<ops::BinaryExp>(*this, const_cast<TensorImpl&>(other));
    }

    void TensorImpl::mul_inplace(const TensorImpl& other) {
        ops::dispatch_binary_inplace<ops::BinaryMul>(*this, const_cast<TensorImpl&>(other));
    }

    void TensorImpl::div_inplace(const TensorImpl& other) {
        ops::dispatch_binary_inplace<ops::BinaryDiv>(*this, const_cast<TensorImpl&>(other));
    }


    // ------------------------------------------------------------------------------------------------------
    //                                           REDUCTION OPERATIONS
    // ------------------------------------------------------------------------------------------------------

    TensorImpl TensorImpl::sum(const std::vector<size_t>& axes, bool keepdims) const {
        return ops::dispatch_reduction<ops::ReduceSum>(const_cast<TensorImpl&>(*this), axes, keepdims);
    }

    TensorImpl TensorImpl::mul(const std::vector<size_t>& axes, bool keepdims) const {
        return ops::dispatch_reduction<ops::ReduceMul>(const_cast<TensorImpl&>(*this), axes, keepdims);
    }  

    TensorImpl TensorImpl::max(const std::vector<size_t>& axes, bool keepdims) const {
        return ops::dispatch_reduction<ops::ReduceMax>(const_cast<TensorImpl&>(*this), axes, keepdims);
    }

    TensorImpl TensorImpl::min(const std::vector<size_t>& axes, bool keepdims) const {
        return ops::dispatch_reduction<ops::ReduceMin>(const_cast<TensorImpl&>(*this), axes, keepdims);
    }


    // ------------------------------------------------------------------------------------------------------
    //                                           REDUCTION OPERATIONS
    // ------------------------------------------------------------------------------------------------------

    TensorImpl TensorImpl::matmul(const TensorImpl& other) const {
        (void)other;
        throw std::logic_error("matmul: not implemented in tensor-lib 0.1.0");
        
        // return ops::dispatch_matmul<ops::MatMul>(
        //     const_cast<TensorImpl&>(*this),
        //     const_cast<TensorImpl&>(other));
    }

    // =============================================================================================================  
    //                                                  STATIC OPERATIONS
    // =============================================================================================================

    // -------------------------------------------- BINARY OPERATIONS --------------------------------------------

    TensorImpl add(TensorImpl& lhs, TensorImpl& rhs) {
        return ops::dispatch_binary<ops::BinaryAdd>(lhs, rhs);
    }
    
    
    // -------------------------------------------- REDUCTION OPERATIONS --------------------------------------------

    TensorImpl sum(TensorImpl& tensor) {
        std::vector<size_t> axes = {};
        bool keepdims = false;
        return ops::dispatch_reduction<ops::ReduceSum>(tensor, axes, keepdims);
    }

    TensorImpl sum(TensorImpl& tensor, const std::vector<size_t>& axes, bool keepdims) {
        return ops::dispatch_reduction<ops::ReduceSum>(tensor, axes, keepdims);
    }


    /* Explicit instantiations */

    #define INSTANTIATE(T)                                 \
        template T* TensorImpl::data_ptr<T>();             \
        template const T* TensorImpl::data_ptr<T>() const; \
        
    #define INSTANTIATE_OP(T)                                                        \
        template T& TensorImpl::operator()<T>(const std::initializer_list<size_t>&); \
        template T& TensorImpl::operator()<T>(const std::vector<size_t>&);           \
        template T& TensorImpl::operator()<T, size_t>(size_t);                       \
        template T& TensorImpl::operator()<T, size_t, size_t>(size_t, size_t);       \
        template T& TensorImpl::operator()<T, size_t, size_t, size_t>(size_t, size_t, size_t); \
        template T& TensorImpl::operator()<T, size_t, size_t, size_t, size_t>(size_t, size_t, size_t, size_t);

    
    INSTANTIATE(float)
    INSTANTIATE(double)
    INSTANTIATE(int32_t)
    INSTANTIATE(int64_t)
    INSTANTIATE(bool)

    INSTANTIATE_OP(float)
    INSTANTIATE_OP(double)
    INSTANTIATE_OP(int32_t)
    INSTANTIATE_OP(int64_t)
    INSTANTIATE_OP(bool)

    #undef INSTANTIATE
    #undef INSTANTIATE_OP

} // namespace tensor
