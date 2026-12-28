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

BACKEND ?= direct
ifeq ($(BACKEND),direct)
BUILD_DIR ?= build/direct
BIN_DIR ?= bin
else ifeq ($(BACKEND),cuda)
BUILD_DIR ?= build/cuda-ref
BIN_DIR ?= bin/cuda-ref
else
$(error BACKEND must be direct or cuda)
endif
.DELETE_ON_ERROR:
# Keep compiler temporaries under this checkout.
export TMPDIR := $(abspath $(BUILD_DIR)/tmp)

# Host C++20 compiler flags (zero external framework dependencies!)
CXXFLAGS    := -std=c++20 -O3 -mcpu=native -Wall -Wextra -Wno-unused-parameter -pthread \
               -Iinclude

# Blackwell sm_121a native CUDA 13 + GCC 16.1 + glibc 2.42 verified flags
# Note: -gencode arch=compute_121a,code=sm_121a is REQUIRED for native mxf4nvf4 / mxf8f6f4 Tensor Core MMA!
NVCC_FLAGS  := -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a \
               -allow-unsupported-compiler -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_XOPEN_SOURCE=700 \
               -Iinclude/compat -Iinclude -include $(COMPAT_HDR) \
               -Xcompiler=-pthread,-O3,-Wall,-Wno-unused-parameter

ifeq ($(BACKEND),cuda)
CXXFLAGS += -I$(CUDA_HOME)/include
NVCC_FLAGS += --cudart static
LDFLAGS     := -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib -lcudart_static -ldl -lrt -lpthread -lm
LDFLAGS_DRV := $(LDFLAGS) -lcuda
else
CXXFLAGS += -DSF_DIRECT=1
LDFLAGS = -Wl,-Map,$@.map
LDFLAGS_DRV = $(LDFLAGS)
endif

# Auto-discovered module sources
PACK_CPP      := $(wildcard src/pack/*.cpp)
PACK_CU       := $(wildcard src/pack/*.cu)
GEMM_CU       := $(wildcard kernels/gemm/*.cu)
GEMM_CPP      := $(wildcard kernels/gemm/*.cpp)
ATTN_CU       := $(wildcard kernels/attn/*.cu)
ATTN_CPP      := $(wildcard kernels/attn/*.cpp)
ENGINE_CPP    := $(wildcard src/engine/*.cpp) $(filter-out src/vision/preprocess.cpp,$(wildcard src/vision/*.cpp))
ENGINE_CU     := $(wildcard src/engine/*.cu)

PACK_OBJS     := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(PACK_CPP)) $(patsubst %.cu,$(BUILD_DIR)/%.cu.o,$(PACK_CU))
GEMM_OBJS     := $(patsubst %.cu,$(BUILD_DIR)/%.cu.o,$(GEMM_CU)) $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(GEMM_CPP))
ATTN_OBJS     := $(patsubst %.cu,$(BUILD_DIR)/%.cu.o,$(ATTN_CU)) $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(ATTN_CPP))
ENGINE_OBJS   := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(ENGINE_CPP)) $(patsubst %.cu,$(BUILD_DIR)/%.cu.o,$(ENGINE_CU))

PREPROCESS_OBJ := $(BUILD_DIR)/src/vision/preprocess.o
CORE_OBJS     := $(PREPROCESS_OBJ) $(PACK_OBJS) $(GEMM_OBJS) $(ATTN_OBJS) $(ENGINE_OBJS)

.PHONY: all clean dirs pack gemm attn engine server bench \
        test_pack test_tokenizer test_gemm_gpu test_attn_gpu test_engine_spec_unit test_engine roofline_probe

all: $(BIN_DIR)/superfast $(BIN_DIR)/superfast-bench

dirs:
	@mkdir -p $(BUILD_DIR) $(BIN_DIR)

$(BUILD_DIR)/tmp:
	@mkdir -p $@

# Generic compilation rules
$(BUILD_DIR)/%.o: %.cpp | $(BUILD_DIR)/tmp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -MMD -MP -MT $@ -MF $@.d -c $< -o $@

ifeq ($(BACKEND),cuda)
$(BUILD_DIR)/%.cu.o: %.cu | $(BUILD_DIR)/tmp
	@mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -MD -MF $@.d -c $< -o $@

else
# Device-only compilation emits no host stubs. Tests append their own
# kernels to the production image, preserving all production indices.
DIRECT_SRCS := $(ATTN_CU) $(GEMM_CU) $(ENGINE_CU) src/direct/copy.cu
DIRECT_TEST_SRCS := tests/test_attn_gpu.cu tests/test_pack_gpu.cu
DIRECT_CUBINS := $(patsubst %.cu,$(BUILD_DIR)/device/%.cubin,$(DIRECT_SRCS))
TEST_CUBINS := $(patsubst %.cu,$(BUILD_DIR)/device/%.cubin,$(DIRECT_TEST_SRCS))
DIRECT_OBJS := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(wildcard src/direct/*.cpp))
GEN := $(BUILD_DIR)/generated
TGEN := $(BUILD_DIR)/test_generated
IMAGE_OBJS := $(GEN)/catalog.o $(GEN)/image.o
TEST_IMAGE_OBJS := $(TGEN)/catalog.o $(TGEN)/image.o
CORE_OBJS += $(DIRECT_OBJS) $(IMAGE_OBJS)
TEST_RUNTIME := $(DIRECT_OBJS) $(TEST_IMAGE_OBJS)

.PHONY: check-direct
check-direct: $(BIN_DIR)/test_direct
	./scripts/gpu_guard.sh check
	$(BIN_DIR)/test_direct

$(BIN_DIR)/test_direct: $(BUILD_DIR)/tests/direct_queue.o $(DIRECT_OBJS) $(IMAGE_OBJS) | dirs
	$(CXX) -O3 -pthread $^ $(LDFLAGS) -o $@

$(BUILD_DIR)/device/%.cubin: %.cu | $(BUILD_DIR)/tmp
	@mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) --cudart none --cubin -MD -MT $@ -MF $@.d $< -o $@

$(GEN)/direct_generated.hpp $(GEN)/catalog.cpp $(GEN)/image.S $(GEN)/image.bin $(GEN)/image.json &: $(DIRECT_CUBINS) scripts/direct_image.py
	python3 -B scripts/direct_image.py $(GEN) $(DIRECT_CUBINS)
$(TGEN)/direct_generated.hpp $(TGEN)/catalog.cpp $(TGEN)/image.S $(TGEN)/image.bin $(TGEN)/image.json &: $(DIRECT_CUBINS) $(TEST_CUBINS) scripts/direct_image.py
	python3 -B scripts/direct_image.py $(TGEN) $(DIRECT_CUBINS) $(TEST_CUBINS)

$(GEN)/image.o $(TGEN)/image.o: %/image.o: %/image.S %/image.bin | $(BUILD_DIR)/tmp
	$(CXX) -c $< -o $@
$(GEN)/catalog.o $(TGEN)/catalog.o: %/catalog.o: %/catalog.cpp | $(BUILD_DIR)/tmp
	$(CXX) $(CXXFLAGS) -MMD -MP -MT $@ -MF $@.d -c $< -o $@

# CPU types and generated packing code replace the CUDA headers on host.
$(BUILD_DIR)/tests/%.cu.o: tests/%.cu scripts/direct_host.py kernels/gemm/sf_q6_prefill.cuh $(TGEN)/direct_generated.hpp | $(BUILD_DIR)/tmp
	@mkdir -p $(@D)
	python3 -B scripts/direct_host.py $< >$@.cpp
	$(CXX) $(CXXFLAGS) -I$(TGEN) -I$(dir $<) -MMD -MP -MT $@ -MF $@.d -c $@.cpp -o $@
$(BUILD_DIR)/%.cu.o: %.cu scripts/direct_host.py kernels/gemm/sf_q6_prefill.cuh $(GEN)/direct_generated.hpp | $(BUILD_DIR)/tmp
	@mkdir -p $(@D)
	python3 -B scripts/direct_host.py $< >$@.cpp
	$(CXX) $(CXXFLAGS) -I$(GEN) -I$(dir $<) -MMD -MP -MT $@ -MF $@.d -c $@.cpp -o $@
endif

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
$(BIN_DIR)/test_pack: $(PACK_OBJS) $(TEST_PACK_OBJS) $(TEST_RUNTIME) | dirs
	$(CXX) -O3 -pthread $^ $(LDFLAGS) -o $@

# 2. Pure C++20 Tokenizer & Chat Protocol Test
test_tokenizer: $(BIN_DIR)/test_tokenizer
$(BIN_DIR)/test_tokenizer: $(BUILD_DIR)/src/frontend/tokenizer.o $(BUILD_DIR)/tests/test_tokenizer.o | dirs
	$(CXX) -O3 -pthread $^ -o $@

# 3. Blackwell sm_121a GEMM / MoE / PLE / LM-Head Kernel Test
TEST_GEMM_CU  := $(wildcard tests/test_gemm*.cu)
TEST_GEMM_CPP := $(wildcard tests/test_gemm*.cpp)
TEST_GEMM_OBJS := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(TEST_GEMM_CPP)) $(patsubst %.cu,$(BUILD_DIR)/%.cu.o,$(TEST_GEMM_CU))

test_gemm_gpu: $(BIN_DIR)/test_gemm_gpu
$(BIN_DIR)/test_gemm_gpu: $(PACK_OBJS) $(GEMM_OBJS) $(TEST_GEMM_OBJS) $(TEST_RUNTIME) | dirs
	$(CXX) -O3 -pthread $^ $(LDFLAGS_DRV) -o $@

# 4. Blackwell sm_121a Hybrid GDN + QSA + DFlash2 Attention Test
TEST_ATTN_CU  := $(wildcard tests/test_attn*.cu)
TEST_ATTN_CPP := $(wildcard tests/test_attn*.cpp)
TEST_ATTN_OBJS := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(TEST_ATTN_CPP)) $(patsubst %.cu,$(BUILD_DIR)/%.cu.o,$(TEST_ATTN_CU))

test_attn_gpu: $(BIN_DIR)/test_attn_gpu
$(BIN_DIR)/test_attn_gpu: $(PACK_OBJS) $(ATTN_OBJS) $(GEMM_OBJS) $(TEST_ATTN_OBJS) $(TEST_RUNTIME) | dirs
	$(CXX) -O3 -pthread $^ $(LDFLAGS_DRV) -o $@

# 5a. Engine Speculative Tree & Coupled Gumbel-Max Unit Test
test_engine_spec_unit: $(BIN_DIR)/test_engine_spec_unit
$(BIN_DIR)/test_engine_spec_unit: $(BUILD_DIR)/src/engine/gumbel_sampler.cu.o $(BUILD_DIR)/tests/test_engine_spec_unit.cu.o $(TEST_RUNTIME) | dirs
	$(CXX) -O3 -pthread $^ $(LDFLAGS) -o $@

# 5b. End-to-End Engine & Speculative Tree Parity Test
TEST_ENG_CU   := $(filter-out tests/test_engine_spec_unit.cu,$(wildcard tests/test_engine*.cu))
TEST_ENG_CPP  := $(wildcard tests/test_engine*.cpp)
TEST_ENG_OBJS := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(TEST_ENG_CPP)) $(patsubst %.cu,$(BUILD_DIR)/%.cu.o,$(TEST_ENG_CU))

test_engine: $(BIN_DIR)/test_engine
$(BIN_DIR)/test_engine: $(BUILD_DIR)/src/frontend/tokenizer.o $(filter-out $(IMAGE_OBJS) $(DIRECT_OBJS),$(CORE_OBJS)) $(TEST_ENG_OBJS) $(TEST_RUNTIME) | dirs
	$(CXX) -O3 -pthread $^ $(LDFLAGS_DRV) -o $@

# 6. Hardware Roofline Microbenchmark
roofline_probe: $(BIN_DIR)/roofline_probe
$(BIN_DIR)/roofline_probe: bench/roofline_probe.cu | dirs $(BUILD_DIR)/tmp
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
	$(CXX) -O3 -pthread $^ $(LDFLAGS_DRV) -lz -o $@

bench: $(BIN_DIR)/superfast-bench
$(BIN_DIR)/superfast-bench: $(CORE_OBJS) $(FRONTEND_TOK_OBJ) $(FRONTEND_BENCH_OBJ) | dirs
	$(CXX) -O3 -pthread $^ $(LDFLAGS_DRV) -o $@

# Only remove outputs of this backend, leaving sibling build directories intact.
clean:
	python3 -B -c 'from pathlib import Path; from shutil import rmtree; import sys; p=Path(sys.argv[1]); p.exists() and rmtree(p)' build/$(if $(filter direct,$(BACKEND)),direct,cuda-ref)
	python3 -B -c 'from pathlib import Path; import sys; [Path(f).unlink(missing_ok=True) for f in sys.argv[1:]]' $(foreach f,superfast superfast-bench $(if $(filter cuda,$(BACKEND)),superfast-profile superfast-profile-recall) roofline_probe test_direct test_pack test_tokenizer test_tokenizer_http test_gemm_gpu test_attn_gpu test_engine_spec_unit test_engine,$(BIN_DIR)/$(f) $(BIN_DIR)/$(f).map)

-include $(shell find $(BUILD_DIR) -name '*.d' 2>/dev/null)

# Optional kernel tracing. Disable graphs only in this benchmark executable.
.PHONY: profile draft-recall test_tokenizer_http
ifeq ($(BACKEND),direct)
profile draft-recall:
	$(MAKE) BACKEND=cuda $@
else
profile: $(BIN_DIR)/superfast-profile
$(BUILD_DIR)/profile_main.o: src/frontend/bench_main.cpp | dirs $(BUILD_DIR)/tmp
	$(CXX) $(CXXFLAGS) -DSF_PROFILE -MMD -MP -c $< -o $@
$(BIN_DIR)/superfast-profile: $(CORE_OBJS) $(FRONTEND_TOK_OBJ) $(BUILD_DIR)/profile_main.o $(BUILD_DIR)/bench/profile.o | dirs
	$(CXX) -O3 -pthread $^ -Wl,--wrap=__cudaLaunchKernel,--wrap=cudaStreamSynchronize $(LDFLAGS_DRV) -o $@

# Route only the diagnostic's draft call through a paired full-vocabulary check.
# Use the graph-free fixture runner, keeping both timing binaries unchanged.
draft-recall: $(BIN_DIR)/superfast-profile-recall
$(BUILD_DIR)/recall_engine.cu.o: src/engine/engine_kernels.cu | dirs $(BUILD_DIR)/tmp
	$(NVCC) $(NVCC_FLAGS) -Dlaunch_lm_head_topk_logprobs=measure_draft_recall -MD -MF $@.d -c $< -o $@
$(BIN_DIR)/superfast-profile-recall: $(filter-out $(BUILD_DIR)/src/engine/engine_kernels.cu.o,$(CORE_OBJS)) \
        $(BUILD_DIR)/recall_engine.cu.o $(BUILD_DIR)/bench/draft_recall.cu.o $(FRONTEND_TOK_OBJ) $(BUILD_DIR)/profile_main.o | dirs
	$(CXX) -O3 -pthread $^ $(LDFLAGS_DRV) -o $@

endif

test_tokenizer_http: $(BIN_DIR)/test_tokenizer_http
$(BIN_DIR)/test_tokenizer_http: $(FRONTEND_TOK_OBJ) $(FRONTEND_SRV_OBJ) $(PREPROCESS_OBJ) $(BUILD_DIR)/tests/test_tokenizer_http.o | dirs
	$(CXX) -O3 -pthread $^ -lz -o $@

.PHONY: audit check
audit: all
	BACKEND="$(BACKEND)" BUILD_DIR="$(BUILD_DIR)" BIN_DIR="$(BIN_DIR)" CUDA_HOME="$(CUDA_HOME)" CUOBJDUMP="$(CUOBJDUMP)" ./scripts/audit_binaries.sh

# Make may compile tests in parallel. Model and synthetic runs must be serial.
check: all test_pack test_tokenizer test_tokenizer_http test_gemm_gpu test_attn_gpu test_engine_spec_unit test_engine
	@set -e; for t in test_pack test_tokenizer test_tokenizer_http test_gemm_gpu test_attn_gpu test_engine_spec_unit test_engine; do \
		./scripts/gpu_guard.sh check; \
		PYTHONDONTWRITEBYTECODE=1 "$(BIN_DIR)/$$t"; \
	done
ifeq ($(BACKEND),direct)
	$(MAKE) check-live

.PHONY: check-live
check-live: all
	./scripts/gpu_guard.sh check
	bash -c 'source scripts/env_cuda.sh && python3 -B tests/round5_live.py'
	bash -c 'source scripts/env_cuda.sh && python3 -B tests/round6_mock.py bin/superfast --tokenizer "$$SF_MODEL"'
	./scripts/gpu_guard.sh check
	bash -c 'source scripts/env_cuda.sh && python3 -B tests/round6_live.py'
endif
