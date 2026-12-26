# Makefile — superfast-blackwell (Zero-Framework Bare-Metal C++20 / CUDA sm_121a Engine)
# Target Hardware: NVIDIA RTX Spark N1X (Grace-Blackwell sm_121a, ARM64, 120 GiB Unified Memory)

# Share toolkit discovery with the benchmark scripts. A system-wide CUDA
# installation or the CUDA toolkit from Python packages both work.
ifndef CUDA_HOME
CUDA_HOME   := $(shell NVCC="$(NVCC)" bash -c 'source scripts/env_cuda.sh && printf "%s" "$$CUDA_HOME"')
endif
NVCC        ?= $(CUDA_HOME)/bin/nvcc
CXX         ?= g++
ifndef CUOBJDUMP
CUOBJDUMP   := $(shell CUDA_HOME="$(CUDA_HOME)" bash -c 'source scripts/env_cuda.sh && printf "%s" "$$CUOBJDUMP"')
endif
COMPAT_HDR  ?= include/compat/nvcc-gcc16-compat.h

BUILD_DIR   ?= build
BIN_DIR     ?= bin

# Host C++20 compiler flags (zero external framework dependencies!)
CXXFLAGS    := -std=c++20 -O3 -mcpu=native -Wall -Wextra -Wno-unused-parameter -pthread \
               -Iinclude -I$(CUDA_HOME)/include

# Blackwell sm_121a native CUDA 13 + GCC 16.1 + glibc 2.42 verified flags
# Note: -gencode arch=compute_121a,code=sm_121a is REQUIRED for native mxf4nvf4 / mxf8f6f4 Tensor Core MMA!
NVCC_FLAGS  := -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a \
               -allow-unsupported-compiler -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_XOPEN_SOURCE=700 \
               -Iinclude/compat -Iinclude -include $(COMPAT_HDR) \
               --cudart static -Xcompiler=-pthread,-O3,-Wall,-Wno-unused-parameter

# Static cudart + system pthread/dl/m ONLY (passes zero-framework ldd audit!)
LDFLAGS     := -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib -lcudart_static -ldl -lrt -lpthread -lm
LDFLAGS_DRV := $(LDFLAGS) -lcuda

# Auto-discovered module sources
PACK_CPP      := $(wildcard src/pack/*.cpp)
PACK_CU       := $(wildcard src/pack/*.cu)
GEMM_CU       := $(wildcard kernels/gemm/*.cu)
GEMM_CPP      := $(wildcard kernels/gemm/*.cpp)
ATTN_CU       := $(wildcard kernels/attn/*.cu)
ATTN_CPP      := $(wildcard kernels/attn/*.cpp)
ENGINE_CPP    := $(wildcard src/engine/*.cpp)
ENGINE_CU     := $(wildcard src/engine/*.cu)

PACK_OBJS     := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(PACK_CPP)) $(patsubst %.cu,$(BUILD_DIR)/%.cu.o,$(PACK_CU))
GEMM_OBJS     := $(patsubst %.cu,$(BUILD_DIR)/%.cu.o,$(GEMM_CU)) $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(GEMM_CPP))
ATTN_OBJS     := $(patsubst %.cu,$(BUILD_DIR)/%.cu.o,$(ATTN_CU)) $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(ATTN_CPP))
ENGINE_OBJS   := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(ENGINE_CPP)) $(patsubst %.cu,$(BUILD_DIR)/%.cu.o,$(ENGINE_CU))

CORE_OBJS     := $(PACK_OBJS) $(GEMM_OBJS) $(ATTN_OBJS) $(ENGINE_OBJS)

.PHONY: all clean dirs pack gemm attn engine server bench \
        test_pack test_tokenizer test_gemm_gpu test_attn_gpu test_engine_spec_unit test_engine roofline_probe

all: $(BIN_DIR)/superfast $(BIN_DIR)/superfast-bench

dirs:
	@mkdir -p $(BUILD_DIR) $(BIN_DIR)

# Generic compilation rules
$(BUILD_DIR)/%.o: %.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -MMD -MP -MT $@ -MF $@.d -c $< -o $@

$(BUILD_DIR)/%.cu.o: %.cu
	@mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -MD -MF $@.d -c $< -o $@

# Component object build targets (let individual authors test compilation in isolation!)
pack: $(PACK_OBJS)
gemm: $(GEMM_OBJS)
attn: $(ATTN_OBJS)
engine: $(ENGINE_OBJS)

# ---------------------------------------------------------------------------
# Unit & Component Verification Binaries
# ---------------------------------------------------------------------------

# 1. Pack & Zero-Copy / UMA GPU Visibility Test
TEST_PACK_CU  := $(wildcard tests/test_pack*.cu)
TEST_PACK_CPP := $(wildcard tests/test_pack*.cpp)
TEST_PACK_OBJS := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(TEST_PACK_CPP)) $(patsubst %.cu,$(BUILD_DIR)/%.cu.o,$(TEST_PACK_CU))

test_pack: $(BIN_DIR)/test_pack
$(BIN_DIR)/test_pack: $(PACK_OBJS) $(TEST_PACK_OBJS) | dirs
	$(CXX) -O3 -pthread $(PACK_OBJS) $(TEST_PACK_OBJS) $(LDFLAGS) -o $@

# 2. Pure C++20 Tokenizer & Chat Protocol Test
test_tokenizer: $(BIN_DIR)/test_tokenizer
$(BIN_DIR)/test_tokenizer: $(BUILD_DIR)/src/frontend/tokenizer.o $(BUILD_DIR)/tests/test_tokenizer.o | dirs
	$(CXX) -O3 -pthread $^ -o $@

# 3. Blackwell sm_121a GEMM / MoE / PLE / LM-Head Kernel Test
TEST_GEMM_CU  := $(wildcard tests/test_gemm*.cu)
TEST_GEMM_CPP := $(wildcard tests/test_gemm*.cpp)
TEST_GEMM_OBJS := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(TEST_GEMM_CPP)) $(patsubst %.cu,$(BUILD_DIR)/%.cu.o,$(TEST_GEMM_CU))

test_gemm_gpu: $(BIN_DIR)/test_gemm_gpu
$(BIN_DIR)/test_gemm_gpu: $(PACK_OBJS) $(GEMM_OBJS) $(TEST_GEMM_OBJS) | dirs
	$(CXX) -O3 -pthread $^ $(LDFLAGS_DRV) -o $@

# 4. Blackwell sm_121a Hybrid GDN + QSA + DFlash2 Attention Test
TEST_ATTN_CU  := $(wildcard tests/test_attn*.cu)
TEST_ATTN_CPP := $(wildcard tests/test_attn*.cpp)
TEST_ATTN_OBJS := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(TEST_ATTN_CPP)) $(patsubst %.cu,$(BUILD_DIR)/%.cu.o,$(TEST_ATTN_CU))

test_attn_gpu: $(BIN_DIR)/test_attn_gpu
$(BIN_DIR)/test_attn_gpu: $(PACK_OBJS) $(ATTN_OBJS) $(TEST_ATTN_OBJS) | dirs
	$(CXX) -O3 -pthread $^ $(LDFLAGS_DRV) -o $@

# 5a. Engine Speculative Tree & Coupled Gumbel-Max Unit Test
test_engine_spec_unit: $(BIN_DIR)/test_engine_spec_unit
$(BIN_DIR)/test_engine_spec_unit: $(BUILD_DIR)/src/engine/gumbel_sampler.cu.o $(BUILD_DIR)/tests/test_engine_spec_unit.cu.o | dirs
	$(CXX) -O3 -pthread $^ $(LDFLAGS) -o $@

# 5b. End-to-End Engine & Speculative Tree Parity Test
TEST_ENG_CU   := $(filter-out tests/test_engine_spec_unit.cu,$(wildcard tests/test_engine*.cu))
TEST_ENG_CPP  := $(wildcard tests/test_engine*.cpp)
TEST_ENG_OBJS := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(TEST_ENG_CPP)) $(patsubst %.cu,$(BUILD_DIR)/%.cu.o,$(TEST_ENG_CU))

test_engine: $(BIN_DIR)/test_engine
$(BIN_DIR)/test_engine: $(CORE_OBJS) $(TEST_ENG_OBJS) | dirs
	$(CXX) -O3 -pthread $^ $(LDFLAGS_DRV) -o $@

# 6. Hardware Roofline Microbenchmark
roofline_probe: $(BIN_DIR)/roofline_probe
$(BIN_DIR)/roofline_probe: bench/roofline_probe.cu | dirs
	$(NVCC) $(NVCC_FLAGS) $< -lcuda -o $@

# ---------------------------------------------------------------------------
# Production Server & Bare-Metal Benchmark Binaries
# ---------------------------------------------------------------------------
FRONTEND_TOK_OBJ := $(BUILD_DIR)/src/frontend/tokenizer.o
FRONTEND_SRV_OBJ := $(BUILD_DIR)/src/frontend/server.o
FRONTEND_MAIN_OBJ := $(BUILD_DIR)/src/frontend/main.o
FRONTEND_BENCH_OBJ := $(BUILD_DIR)/src/frontend/bench_main.o

server: $(BIN_DIR)/superfast
$(BIN_DIR)/superfast: $(CORE_OBJS) $(FRONTEND_TOK_OBJ) $(FRONTEND_SRV_OBJ) $(FRONTEND_MAIN_OBJ) | dirs
	$(CXX) -O3 -pthread $^ $(LDFLAGS_DRV) -o $@

bench: $(BIN_DIR)/superfast-bench
$(BIN_DIR)/superfast-bench: $(CORE_OBJS) $(FRONTEND_TOK_OBJ) $(FRONTEND_BENCH_OBJ) | dirs
	$(CXX) -O3 -pthread $^ $(LDFLAGS_DRV) -o $@

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)

-include $(shell find $(BUILD_DIR) -name '*.d' 2>/dev/null)

# Optional kernel tracing. Disable graphs only in this benchmark executable.
.PHONY: profile test_tokenizer_http
profile: $(BIN_DIR)/superfast-profile
$(BUILD_DIR)/profile_main.o: src/frontend/bench_main.cpp | dirs
	$(CXX) $(CXXFLAGS) -DSF_PROFILE -MMD -MP -c $< -o $@
$(BIN_DIR)/superfast-profile: $(CORE_OBJS) $(FRONTEND_TOK_OBJ) $(BUILD_DIR)/profile_main.o $(BUILD_DIR)/bench/profile.o | dirs
	$(CXX) -O3 -pthread $^ -Wl,--wrap=__cudaLaunchKernel,--wrap=cudaStreamSynchronize $(LDFLAGS_DRV) -o $@

# Route only the diagnostic's draft call through a paired full-vocabulary check.
# Use the graph-free fixture runner, keeping both timing binaries unchanged.
.PHONY: draft-recall
draft-recall: $(BIN_DIR)/superfast-profile-recall
$(BUILD_DIR)/recall_engine.cu.o: src/engine/engine_kernels.cu | dirs
	$(NVCC) $(NVCC_FLAGS) -Dlaunch_lm_head_topk_logprobs=measure_draft_recall -MD -MF $@.d -c $< -o $@
$(BIN_DIR)/superfast-profile-recall: $(filter-out $(BUILD_DIR)/src/engine/engine_kernels.cu.o,$(CORE_OBJS)) \
        $(BUILD_DIR)/recall_engine.cu.o $(BUILD_DIR)/bench/draft_recall.cu.o $(FRONTEND_TOK_OBJ) $(BUILD_DIR)/profile_main.o | dirs
	$(CXX) -O3 -pthread $^ $(LDFLAGS_DRV) -o $@

test_tokenizer_http: $(BIN_DIR)/test_tokenizer_http
$(BIN_DIR)/test_tokenizer_http: $(FRONTEND_TOK_OBJ) $(FRONTEND_SRV_OBJ) $(BUILD_DIR)/tests/test_tokenizer_http.o | dirs
	$(CXX) -O3 -pthread $^ -o $@

.PHONY: audit check
audit: all
	BUILD_DIR="$(BUILD_DIR)" BIN_DIR="$(BIN_DIR)" CUDA_HOME="$(CUDA_HOME)" CUOBJDUMP="$(CUOBJDUMP)" ./scripts/audit_binaries.sh

# Make may compile tests in parallel. Model and synthetic runs must be serial.
check: test_pack test_tokenizer test_tokenizer_http test_gemm_gpu test_attn_gpu test_engine_spec_unit test_engine
	@set -e; for t in test_pack test_tokenizer test_tokenizer_http test_gemm_gpu test_attn_gpu test_engine_spec_unit test_engine; do \
		./scripts/gpu_guard.sh check; \
		PYTHONDONTWRITEBYTECODE=1 "$(BIN_DIR)/$$t"; \
	done
