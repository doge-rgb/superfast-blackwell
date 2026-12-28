#pragma once
#include "sf_engine.hpp"
#include "sf_gpu.hpp"
#include "sf_pack.hpp"
namespace sf::vision {
// Output spans are consumed immediately by the chunked target prefill.
struct Span { int start; std::vector<float> rows; };
bool encode(const BasaltPack&, const std::vector<VisionFrame>&, cudaStream_t,
            std::vector<Span>&, std::string&);
}
