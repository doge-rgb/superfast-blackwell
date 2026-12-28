#pragma once
#include "sf_kernels.cuh"

namespace sf::kernels {

// Each output is [kDfLayers, rows, kDfKvHeads * kDfHeadDim]. False means
// unsupported shape or absent packed weights, with no work enqueued.
bool launch_df_kv_projection5(const DFlash2Weights& df, const float* x,
                              float* k, float* v, int rows,
                              const GemmWeightCache* cache, void* workspace, cudaStream_t stream);

// If accepted is non-null, use slots[accepted[row]] and positions[accepted[row]].
// Otherwise commit contiguous rows to one slot, starting at pos0.
void launch_df_kv_commit5(const DFlash2Weights& df, AttnStatePool* pool, int slot, int pos0, int rows,
                          const float* k, const float* v, cudaStream_t stream,
                          const int32_t* accepted = nullptr, const int32_t* slots = nullptr,
                          const int32_t* positions = nullptr);

} // namespace sf::kernels
