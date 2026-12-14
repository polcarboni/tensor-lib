# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the major version is 0, the public API may change between minor releases.

## [Unreleased]

## [0.1.0] - 2026-12-14

First tagged release. It covers the tensor core and elementwise ops; matmul and autograd are not part of it yet.

### Added
- `Tensor` with shape, strides, dtype and device; construction from a shape, with an optional dtype, device and fill value.
- Fill operations: `fill_const`, `fill_arange`, `fill_linspace`, `fill_rand`, `fill_rand_normal`, `fill_eye`.
- Views and layout: `view`, `reshape`, `contiguous`, `is_contiguous`, `clone`.
- Unary ops (CPU and CUDA): `neg`, `abs`, `exp`, `log`, `sigmoid`, `tanh`, `relu`, plus in-place versions.
- Binary ops (CPU and CUDA) with broadcasting: `add`, `sub`, `mul`, `div`, `exp`, plus in-place versions.
- Reductions on CPU: `sum`, `mul`, `max`, `min`, over all elements or over chosen axes, with `keepdims`.
- CPU backend with optional AVX2 (`ENABLE_SIMD`), and an optional CUDA backend (`ENABLE_CUDA`).

### Fixed
- Test executables now link against `tensor_lib`, so they build with CUDA enabled.
- `USE_CUDA` is defined only when a CUDA compiler is found.

### Known limitations
- `matmul` throws `std::logic_error`; it is not implemented yet.
- Reductions on CUDA tensors throw `std::logic_error`; use CPU tensors.
- Autograd is not available: `requires_grad`, `backward`, `grad`, `grad_fn` and related methods are not part of the public API.
- `Tensor::operator[]` throws; use `operator()` with full indices.
- `div` supports float tensors only; `abs` is not defined for bool.
- `transpose` is not available.

[Unreleased]: https://github.com/polcarboni/tensor-lib/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/polcarboni/tensor-lib/releases/tag/v0.1.0
Two things to check before you commit it (same as before): whether the binary exp is really a power function (then call it pow), and whether broadcasting is tested.