/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2006 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 1999-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2001-2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2002-2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2003-2022 NVIDIA CORPORATION & AFFILIATES
 * SPDX-FileCopyrightText: Copyright (c) 2004-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2006-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2007-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2009-2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2013 NVidia Corporation
 * SPDX-FileCopyrightText: Copyright (c) 2013-2025 NVidia Corporation
 * SPDX-FileCopyrightText: Copyright (c) 2014-2019 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2014-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2015-2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2015-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2017 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2020-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */
#pragma once
// Native LP64 ioctl layouts and method numbers for NVIDIA OpenRM 620.85.02.
// Extracted from NVIDIA/open-gpu-kernel-modules (tag 620.85.02), files
// nvos.h, nvtypes.h, nvgputypes.h, nvCpuUuid.h, nvstatus.h, nv-ioctl.h,
// nv_escape.h, nv-ioctl-numbers.h, nv-unix-nvos-params-wrappers.h,
// uvm_{types,ioctl,linux_ioctl}.h, alloc_channel.h, cl{0080,2080,c361,c96f}.h,
// ctrl{0080gpu,2080mc,2080gpu,2080gr,a06c,a06fgpfifo,c36f}.h. Compute methods and
// QMD fields from NVIDIA/open-gpu-doc classes/compute/clcec0{,qmd}.h.
// 64-bit pointers and integers have natural eight-byte alignment in this ABI.
#include <cstddef>

using NvU8 = unsigned char;
using NvV16 = unsigned short;
using NvU32 = unsigned int;
using NvV32 = unsigned int;
using NvS32 = int;
using NvU64 = unsigned long long;
using NvHandle = NvU32;
using NvBool = NvU8;
using NvP64 = void*;
using NV_STATUS = NvU32;
static_assert(sizeof(NvU32) == 4 && alignof(NvP64) == 8 && alignof(NvU64) == 8);

struct NvUuid {
    NvU8 uuid[16];
};
using NvProcessorUuid = NvUuid;
typedef volatile struct NvNotificationRec {
    struct {
        NvU32 nanoseconds[2];
    } timeStamp;
    NvV32 info32;
    NvV16 info16;
    NvV16 status;
} NvNotification;
struct NVOS64_PARAMETERS {
    NvHandle hRoot;
    NvHandle hObjectParent;
    NvHandle hObjectNew;
    NvV32 hClass;
    NvP64 pAllocParms;
    NvP64 pRightsRequested;
    NvU32 paramsSize;
    NvU32 flags;
    NvV32 status;
};
struct NVOS54_PARAMETERS {
    NvHandle hClient;
    NvHandle hObject;
    NvV32 cmd;
    NvU32 flags;
    NvP64 params;
    NvU32 paramsSize;
    NvV32 status;
};
struct NVOS00_PARAMETERS {
    NvHandle hRoot;
    NvHandle hObjectParent;
    NvHandle hObjectOld;
    NvV32 status;
};
struct NVOS33_PARAMETERS {
    NvHandle hClient;
    NvHandle hDevice;
    NvHandle hMemory;
    NvU64 offset;
    NvU64 length;
    NvP64 pLinearAddress;
    NvU32 status;
    NvU32 flags;
};
struct NVOS34_PARAMETERS {
    NvHandle hClient;
    NvHandle hDevice;
    NvHandle hMemory;
    NvP64 pLinearAddress;
    NvU32 status;
    NvU32 flags;
};
struct NVOS02_PARAMETERS {
    NvHandle hRoot;
    NvHandle hObjectParent;
    NvHandle hObjectNew;
    NvV32 hClass;
    NvV32 flags;
    NvP64 pMemory;
    NvU64 limit;
    NvV32 status;
};
struct nv_ioctl_nvos02_parameters_with_fd {
    NVOS02_PARAMETERS params;
    int fd;
};
struct nv_ioctl_nvos33_parameters_with_fd {
    NVOS33_PARAMETERS params;
    int fd;
};
struct nv_ioctl_register_fd_t {
    int ctl_fd;
};
struct NV0080_ALLOC_PARAMETERS {
    NvU32 deviceId;
    NvHandle hClientShare;
    NvHandle hTargetClient;
    NvHandle hTargetDevice;
    NvV32 flags;
    NvU64 vaSpaceSize;
    NvU64 vaStartInternal;
    NvU64 vaLimitInternal;
    NvV32 vaMode;
};
struct NV2080_ALLOC_PARAMETERS {
    NvU32 subDeviceId;
};
struct NV0080_CTRL_GPU_GET_CLASSLIST_V2_PARAMS {
    NvU32 numClasses;
    NvU32 classList[200];
};
struct NV2080_CTRL_MC_GET_ARCH_INFO_PARAMS {
    NvU32 architecture;
    NvU32 implementation;
    NvU32 revision;
    NvU8 subRevision;
};
struct NV2080_CTRL_GPU_GET_GID_INFO_PARAMS {
    NvU32 index;
    NvU32 flags;
    NvU32 length;
    NvU8 data[256];
};
struct NV_VASPACE_ALLOCATION_PARAMETERS {
    NvU32 index;
    NvV32 flags;
    NvU64 vaSize;
    NvU64 vaStartInternal;
    NvU64 vaLimitInternal;
    NvU32 bigPageSize;
    NvU64 vaBase;
    NvU32 pasid;
};
struct NV_MEMORY_ALLOCATION_PARAMS {
    NvU32 owner;
    NvU32 type;
    NvU32 flags;
    NvU32 width;
    NvU32 height;
    NvS32 pitch;
    NvU32 attr;
    NvU32 attr2;
    NvU32 format;
    NvU32 comprCovg;
    NvU32 zcullCovg;
    NvU64 rangeLo;
    NvU64 rangeHi;
    NvU64 size;
    NvU64 alignment;
    NvU64 offset;
    NvU64 limit;
    NvP64 address;
    NvU32 ctagOffset;
    NvHandle hVASpace;
    NvU32 internalflags;
    NvU32 tag;
    NvS32 numaNode;
};
struct NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS {
    NvHandle hObjectError;
    NvHandle hObjectEccError;
    NvHandle hVASpace;
    NvU32 engineType;
    NvBool bIsCallingContextVgpuPlugin;
    NvU32 reserved;
    NvHandle reserved2;
    NvU32 internalFlags;
};
struct NV_CTXSHARE_ALLOCATION_PARAMETERS {
    NvHandle hVASpace;
    NvU32 flags;
    NvU32 subctxId;
    NvHandle reserved;
};
struct NV_MEMORY_DESC_PARAMS {
    NvU64 base;
    NvU64 size;
    NvU32 addressSpace;
    NvU32 cacheAttrib;
};
struct NV_CHANNEL_ALLOC_PARAMS {
    NvHandle hObjectError;
    NvHandle hObjectBuffer;
    NvU64 gpFifoOffset;
    NvU32 gpFifoEntries;
    NvU32 flags;
    NvHandle hContextShare;
    NvHandle hVASpace;
    NvHandle hHandleVASpace;
    NvHandle hUserdMemory[8];
    NvU64 userdOffset[8];
    NvU32 engineType;
    NvU32 cid;
    NvU32 subDeviceId;
    NvHandle hObjectEccError;
    NV_MEMORY_DESC_PARAMS instanceMem;
    NV_MEMORY_DESC_PARAMS userdMem;
    NV_MEMORY_DESC_PARAMS ramfcMem;
    NV_MEMORY_DESC_PARAMS mthdbufMem;
    NvHandle hPhysChannelGroup;
    NvU32 internalFlags;
    NV_MEMORY_DESC_PARAMS errorNotifierMem;
    NV_MEMORY_DESC_PARAMS eccErrorNotifierMem;
    NvU32 ProcessID;
    NvU32 SubProcessID;
    NvU32 encryptIv[3U];
    NvU32 decryptIv[3U];
    NvU32 hmacNonce[8U];
    NvU32 tpcConfigID;
};
using NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS = NV_CHANNEL_ALLOC_PARAMS;
struct NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS {
    NvU32 workSubmitToken;
};
struct NV2080_CTRL_GR_GET_CTX_BUFFER_SIZE_PARAMS {
    NvHandle hChannel;
    NvU64 totalBufferSize;
};
struct NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS {
    NvBool bEnable;
    NvBool bSkipSubmit;
    NvBool bSkipEnable;
};
using NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS = NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS;
struct UVM_INITIALIZE_PARAMS {
    NvU64 flags;
    NV_STATUS rmStatus;
};
struct UVM_MM_INITIALIZE_PARAMS {
    NvS32 uvmFd;
    NV_STATUS rmStatus;
};
struct UVM_REGISTER_GPU_PARAMS {
    NvProcessorUuid gpu_uuid;
    NvBool numaEnabled;
    NvS32 numaNodeId;
    NvS32 rmCtrlFd;
    NvHandle hClient;
    NvHandle hSmcPartRef;
    NV_STATUS rmStatus;
};
struct UVM_REGISTER_GPU_VASPACE_PARAMS {
    NvProcessorUuid gpuUuid;
    NvS32 rmCtrlFd;
    NvHandle hClient;
    NvHandle hVaSpace;
    NV_STATUS rmStatus;
};
struct UVM_REGISTER_CHANNEL_PARAMS {
    NvProcessorUuid gpuUuid;
    NvS32 rmCtrlFd;
    NvHandle hClient;
    NvHandle hChannel;
    NvU64 base;
    NvU64 length;
    NV_STATUS rmStatus;
};
struct UVM_CREATE_EXTERNAL_RANGE_PARAMS {
    NvU64 base;
    NvU64 length;
    NV_STATUS rmStatus;
};
struct UvmGpuMappingAttributes {
    NvProcessorUuid gpuUuid;
    NvU32 gpuMappingType;
    NvU32 gpuCachingType;
    NvU32 gpuFormatType;
    NvU32 gpuElementBits;
    NvU32 gpuCompressionType;
};
struct UVM_MAP_EXTERNAL_ALLOCATION_PARAMS {
    NvU64 base;
    NvU64 length;
    NvU64 offset;
    UvmGpuMappingAttributes perGpuAttributes[256];
    NvU64 gpuAttributesCount;
    NvS32 rmCtrlFd;
    NvU32 hClient;
    NvU32 hMemory;
    NV_STATUS rmStatus;
};
struct UVM_UNMAP_EXTERNAL_PARAMS {
    NvU64 base;
    NvU64 length;
    NvProcessorUuid gpuUuid;
    NV_STATUS rmStatus;
};
struct UVM_FREE_PARAMS {
    NvU64 base;
    NV_STATUS rmStatus;
};
struct UVM_UNREGISTER_CHANNEL_PARAMS {
    NvHandle hClient;
    NvHandle hChannel;
    NV_STATUS rmStatus;
};
struct UVM_UNREGISTER_GPU_VASPACE_PARAMS {
    NvProcessorUuid gpuUuid;
    NV_STATUS rmStatus;
};
struct UVM_UNREGISTER_GPU_PARAMS {
    NvProcessorUuid gpu_uuid;
    NV_STATUS rmStatus;
};
struct Nvc96fControl_struct {
    NvU32 Ignored00[0x23];
    NvU32 GPPut;
    NvU32 Ignored01[0x5c];
};
static_assert(offsetof(Nvc96fControl_struct, GPPut) == 0x8c);

static_assert(sizeof(NvUuid) == 16);
static_assert(sizeof(NvNotification) == 16);
static_assert(sizeof(NVOS64_PARAMETERS) == 48);
static_assert(sizeof(NVOS54_PARAMETERS) == 32);
static_assert(sizeof(NVOS00_PARAMETERS) == 16);
static_assert(sizeof(NVOS33_PARAMETERS) == 48);
static_assert(sizeof(NVOS34_PARAMETERS) == 32);
static_assert(sizeof(NVOS02_PARAMETERS) == 48);
static_assert(sizeof(nv_ioctl_nvos02_parameters_with_fd) == 56);
static_assert(sizeof(nv_ioctl_nvos33_parameters_with_fd) == 56);
static_assert(sizeof(nv_ioctl_register_fd_t) == 4);
static_assert(sizeof(NV0080_ALLOC_PARAMETERS) == 56);
static_assert(sizeof(NV2080_ALLOC_PARAMETERS) == 4);
static_assert(sizeof(NV0080_CTRL_GPU_GET_CLASSLIST_V2_PARAMS) == 804);
static_assert(sizeof(NV2080_CTRL_MC_GET_ARCH_INFO_PARAMS) == 16);
static_assert(sizeof(NV2080_CTRL_GPU_GET_GID_INFO_PARAMS) == 268);
static_assert(sizeof(NV_VASPACE_ALLOCATION_PARAMETERS) == 56);
static_assert(sizeof(NV_MEMORY_ALLOCATION_PARAMS) == 128);
static_assert(sizeof(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS) == 32);
static_assert(sizeof(NV_CTXSHARE_ALLOCATION_PARAMETERS) == 16);
static_assert(sizeof(NV_MEMORY_DESC_PARAMS) == 24);
static_assert(sizeof(NV_CHANNEL_ALLOC_PARAMS) == 376);
static_assert(sizeof(NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS) == 4);
static_assert(sizeof(NV2080_CTRL_GR_GET_CTX_BUFFER_SIZE_PARAMS) == 16);
static_assert(sizeof(NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS) == 3);
static_assert(sizeof(UVM_INITIALIZE_PARAMS) == 16);
static_assert(sizeof(UVM_MM_INITIALIZE_PARAMS) == 8);
static_assert(sizeof(UVM_REGISTER_GPU_PARAMS) == 40);
static_assert(sizeof(UVM_REGISTER_GPU_VASPACE_PARAMS) == 32);
static_assert(sizeof(UVM_REGISTER_CHANNEL_PARAMS) == 56);
static_assert(sizeof(UVM_CREATE_EXTERNAL_RANGE_PARAMS) == 24);
static_assert(sizeof(UvmGpuMappingAttributes) == 36);
static_assert(sizeof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS) == 9264);
static_assert(sizeof(UVM_UNMAP_EXTERNAL_PARAMS) == 40);
static_assert(sizeof(UVM_FREE_PARAMS) == 16);
static_assert(sizeof(UVM_UNREGISTER_CHANNEL_PARAMS) == 12);
static_assert(sizeof(UVM_UNREGISTER_GPU_VASPACE_PARAMS) == 20);
static_assert(sizeof(UVM_UNREGISTER_GPU_PARAMS) == 20);
inline constexpr unsigned NV_ESC_RM_ALLOC_MEMORY = 0x27;
inline constexpr unsigned NV_ESC_RM_ALLOC = 0x2b;
inline constexpr unsigned NV_ESC_RM_FREE = 0x29;
inline constexpr unsigned NV_ESC_REGISTER_FD = 0xc9;
inline constexpr unsigned NV_ESC_RM_CONTROL = 0x2a;
inline constexpr unsigned NV_ESC_RM_MAP_MEMORY = 0x4e;
inline constexpr unsigned NV_ESC_RM_UNMAP_MEMORY = 0x4f;
inline constexpr unsigned NV01_ROOT_CLIENT = 0x41;
inline constexpr unsigned NVOS32_TYPE_NOTIFIER = 0xd;
inline constexpr unsigned NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2 = 0x800292;
inline constexpr unsigned NV2080_CTRL_CMD_MC_GET_ARCH_INFO = 0x20801701;
inline constexpr unsigned NV2080_CTRL_CMD_GPU_GET_GID_INFO = 0x2080014a;
inline constexpr unsigned NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN = 0xc36f0108;
inline constexpr unsigned NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_SIZE = 0x20801218;
inline constexpr unsigned NVA06C_CTRL_CMD_GPFIFO_SCHEDULE = 0xa06c0101;
inline constexpr unsigned NVC361_NOTIFY_CHANNEL_PENDING = 0x90;
inline constexpr unsigned NVC96F_SEM_ADDR_LO = 0x5c;
inline constexpr unsigned BLACKWELL_CHANNEL_GPFIFO_A = 0xc96f;
inline constexpr unsigned BLACKWELL_COMPUTE_B = 0xcec0;
inline constexpr unsigned NVCEC0_SET_OBJECT = 0x0;
inline constexpr unsigned NVCEC0_SET_SHADER_SHARED_MEMORY_WINDOW_A = 0x2a0;
inline constexpr unsigned NVCEC0_SET_SHADER_LOCAL_MEMORY_WINDOW_A = 0x7b0;
inline constexpr unsigned NVCEC0_SET_SPA_VERSION = 0x310;
inline constexpr unsigned NVCEC0_SET_QMD_VERSION = 0x288;
inline constexpr unsigned NVCEC0_INVALIDATE_SHADER_CACHES_NO_WFI = 0x1698;
inline constexpr unsigned NVCEC0_SET_CWD_REF_COUNTER = 0x248;
inline constexpr unsigned NVCEC0_SEND_PCAS_A = 0x2b4;
inline constexpr unsigned NVCEC0_SEND_SIGNALING_PCAS2_B = 0x2c0;
inline constexpr unsigned NVCEC0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_PREFETCH_SCHEDULE = 0x9;
inline constexpr unsigned UVM_INITIALIZE = 0x30000001;
inline constexpr unsigned UVM_MM_INITIALIZE = 0x4b;
inline constexpr unsigned UVM_REGISTER_GPU = 0x25;
inline constexpr unsigned UVM_REGISTER_GPU_VASPACE = 0x19;
inline constexpr unsigned UVM_REGISTER_CHANNEL = 0x1b;
inline constexpr unsigned UVM_CREATE_EXTERNAL_RANGE = 0x49;
inline constexpr unsigned UVM_MAP_EXTERNAL_ALLOCATION = 0x21;
inline constexpr unsigned UVM_UNMAP_EXTERNAL = 0x42;
inline constexpr unsigned UVM_FREE = 0x22;
inline constexpr unsigned UVM_UNREGISTER_CHANNEL = 0x1c;
inline constexpr unsigned UVM_UNREGISTER_GPU_VASPACE = 0x1a;
inline constexpr unsigned UVM_UNREGISTER_GPU = 0x26;

// LSB0 bit ranges. The consumer supplies MW to select the upper/lower index.
#define NVCEC0_QMDV05_00_DEPENDENCE_COUNTER                        MW(143:128)
#define NVCEC0_QMDV05_00_QMD_GROUP_ID                              MW(149:144)
#define NVCEC0_QMDV05_00_QMD_TYPE                                  MW(153:151)
#define NVCEC0_QMDV05_00_REQUIRE_SCHEDULING_PCAS                   MW(158:158)
#define NVCEC0_QMDV05_00_RELEASE_ENABLE(i)                         MW((288+(i)*16):(288+(i)*16))
#define NVCEC0_QMDV05_00_RELEASE_STRUCTURE_SIZE(i)                 MW((290+(i)*16):(289+(i)*16))
#define NVCEC0_QMDV05_00_RELEASE_MEMBAR_TYPE(i)                    MW((291+(i)*16):(291+(i)*16))
#define NVCEC0_QMDV05_00_RELEASE_PAYLOAD64B(i)                     MW((300+(i)*16):(300+(i)*16))
#define NVCEC0_QMDV05_00_DEPENDENT_QMD0_ENABLE                     MW(336:336)
#define NVCEC0_QMDV05_00_DEPENDENT_QMD0_ACTION                     MW(339:337)
#define NVCEC0_QMDV05_00_DEPENDENT_QMD0_PREFETCH                   MW(340:340)
#define NVCEC0_QMDV05_00_SELF_COPY_ON_COMPLETION                   MW(341:341)
#define NVCEC0_QMDV05_00_DEPENDENT_QMD1_ENABLE                     MW(344:344)
#define NVCEC0_QMDV05_00_DEPENDENT_QMD1_ACTION                     MW(347:345)
#define NVCEC0_QMDV05_00_DEPENDENT_QMD1_PREFETCH                   MW(348:348)
#define NVCEC0_QMDV05_00_CWD_MEMBAR_TASK_CHASING_ENABLE            MW(350:350)
#define NVCEC0_QMDV05_00_DEPENDENT_QMD0_POINTER                    MW(415:384)
#define NVCEC0_QMDV05_00_DEPENDENT_QMD1_POINTER                    MW(447:416)
#define NVCEC0_QMDV05_00_SASS_VERSION                              MW(455:448)
#define NVCEC0_QMDV05_00_API_VISIBLE_CALL_LIMIT                    MW(456:456)
#define NVCEC0_QMDV05_00_SAMPLER_INDEX                             MW(457:457)
#define NVCEC0_QMDV05_00_QMD_MAJOR_VERSION                         MW(471:468)
#define NVCEC0_QMDV05_00_INVALIDATE_TEXTURE_HEADER_CACHE           MW(472:472)
#define NVCEC0_QMDV05_00_INVALIDATE_TEXTURE_SAMPLER_CACHE          MW(473:473)
#define NVCEC0_QMDV05_00_INVALIDATE_TEXTURE_DATA_CACHE             MW(474:474)
#define NVCEC0_QMDV05_00_INVALIDATE_SHADER_DATA_CACHE              MW(475:475)
#define NVCEC0_QMDV05_00_INVALIDATE_SHADER_CONSTANT_CACHE          MW(477:477)
#define NVCEC0_QMDV05_00_LATCH_ACQUIRE_INVALIDATE_SHADER_DATA_CACHE MW(478:478)
#define NVCEC0_QMDV05_00_LATCH_ACQUIRE_INVALIDATE_TEXTURE_DATA_CACHE MW(479:479)
#define NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_ADDR_LOWER             MW(511:480)
#define NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_ADDR_UPPER             MW(536:512)
#define NVCEC0_QMDV05_00_CWD_MEMBAR_TYPE                           MW(625:624)
#define NVCEC0_QMDV05_00_FREE_CTA_SLOTS_EMPTY_SM                   MW(635:628)
#define NVCEC0_QMDV05_00_ENABLE_PROGRAM_PRE_EXIT                   MW(639:639)
#define NVCEC0_QMDV05_00_ARRIVE_AT_LATCH_ID                        MW(671:640)
#define NVCEC0_QMDV05_00_WAIT_ON_LATCH_ID                          MW(703:672)
#define NVCEC0_QMDV05_00_ARRIVE_AT_LATCH_VALID                     MW(730:730)
#define NVCEC0_QMDV05_00_WAIT_ON_LATCH_VALID                       MW(731:731)
#define NVCEC0_QMDV05_00_PROGRAM_ADDRESS_LOWER_SHIFTED4            MW(1055:1024)
#define NVCEC0_QMDV05_00_PROGRAM_ADDRESS_UPPER_SHIFTED4            MW(1076:1056)
#define NVCEC0_QMDV05_00_PROGRAM_PREFETCH_SIZE                     MW(1085:1077)
#define NVCEC0_QMDV05_00_PROGRAM_PREFETCH_TYPE                     MW(1087:1086)
#define NVCEC0_QMDV05_00_CTA_THREAD_DIMENSION0                     MW(1103:1088)
#define NVCEC0_QMDV05_00_CTA_THREAD_DIMENSION1                     MW(1119:1104)
#define NVCEC0_QMDV05_00_CTA_THREAD_DIMENSION2                     MW(1127:1120)
#define NVCEC0_QMDV05_00_REGISTER_COUNT                            MW(1136:1128)
#define NVCEC0_QMDV05_00_BARRIER_COUNT                             MW(1141:1137)
#define NVCEC0_QMDV05_00_SHARED_MEMORY_SIZE_SHIFTED7               MW(1162:1152)
#define NVCEC0_QMDV05_00_MIN_SM_CONFIG_SHARED_MEM_SIZE             MW(1168:1163)
#define NVCEC0_QMDV05_00_MAX_SM_CONFIG_SHARED_MEM_SIZE             MW(1174:1169)
#define NVCEC0_QMDV05_00_TARGET_SM_CONFIG_SHARED_MEM_SIZE          MW(1180:1175)
#define NVCEC0_QMDV05_00_SHADER_LOCAL_MEMORY_HIGH_SIZE_SHIFTED4    MW(1215:1200)
#define NVCEC0_QMDV05_00_GRID_WIDTH                                MW(1279:1248)
#define NVCEC0_QMDV05_00_GRID_HEIGHT                               MW(1295:1280)
#define NVCEC0_QMDV05_00_GRID_DEPTH                                MW(1327:1312)
#define NVCEC0_QMDV05_00_CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6(i)    MW((1375+(i)*64):(1344+(i)*64))
#define NVCEC0_QMDV05_00_CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6(i)    MW((1394+(i)*64):(1376+(i)*64))
#define NVCEC0_QMDV05_00_CONSTANT_BUFFER_SIZE_SHIFTED4(i)          MW((1407+(i)*64):(1395+(i)*64))
#define NVCEC0_QMDV05_00_CONSTANT_BUFFER_VALID(i)                  MW((1856+(i)*4):(1856+(i)*4))
#define NVCEC0_QMDV05_00_CONSTANT_BUFFER_PREFETCH(i)               MW((1858+(i)*4):(1857+(i)*4))
#define NVCEC0_QMDV05_00_CONSTANT_BUFFER_INVALIDATE(i)             MW((1859+(i)*4):(1859+(i)*4))
#define NVCEC0_QMDV05_00_PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED       MW(1919:1888)
#define NVCEC0_QMDV05_00_PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED       MW(1936:1920)
#define NVCEC0_QMDV05_00_DEPENDENT_QMD_ENABLE(i)                   MW((336+(i)*8):(336+(i)*8))
#define NVCEC0_QMDV05_00_DEPENDENT_QMD_ACTION(i)                   MW((339+(i)*8):(337+(i)*8))
#define NVCEC0_QMDV05_00_DEPENDENT_QMD_PREFETCH(i)                 MW((340+(i)*8):(340+(i)*8))
#define NVCEC0_QMDV05_00_DEPENDENT_QMD_POINTER(i)                  MW((415+(i)*32):(384+(i)*32))
