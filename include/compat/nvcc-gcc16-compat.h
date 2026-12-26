#pragma once
/* Compatibility shim for CUDA 13 nvcc (cudafe++) with GCC 16.1+ libstdc++ headers in C++17 mode:
 *  1. Undefines _GLIBCXX_EXPLICIT_THIS_PARAMETER after bits/c++config.h so <functional> uses standard C++17
 *     operator() overloads instead of C++23 deducing-this (`operator()(this _Self&&)`), which cudafe++ rejects.
 *  2. Stubs GCC 16's `__builtin_is_virtual_base_of` to `true` under __CUDACC__ so `shared_ptr_base.h`
 *     falls through to the standard pre-GCC-16 `lock().get()` branch without disabling other builtin traits.
 */
#ifdef __CUDACC__
#include <bits/c++config.h>
#undef _GLIBCXX_EXPLICIT_THIS_PARAMETER
#define __builtin_is_virtual_base_of(_Base, _Derived) true
#endif
