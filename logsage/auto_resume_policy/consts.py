# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

SIZE = 4000
SIZE_TRACE = 1000
BATCH_WIDTH = 1000
BATCH_LLM_CALLS = 50
NUMBER_LAST_LINES = -1

DOMAIN_SIZE = 8  # Hopper, 4 Blackwell
ISOLATION_COUNT = 2

# llm_model = "nvdev/meta/llama-3.1-70b-instruct"
llm_model = "nvdev/meta/llama-3.3-70b-instruct"
# llm_model = "nvdev/nvidia/llama-3.3-nemotron-super-49b-v1.5"

ERROR_WORDS = [
    "nccl error",
    "not compatible",
    "what():",
    "nvonly",
    "broken pipe",
    "connection reset",
    "connection closed",
    "ibv_modify_qp",
    "error:",
    "error(",
    "exception(",
    "nccl warn",
    "net/ib",
    "net/ofi",
    "exception:",
    "nccl watchdog",
    "slurmstepd",
    "[f",
    "[e",
    "cuda failure",
    "segmentation fault",
    "connect:",
    "userbuffers.cu",
    "pushrecv",
]

HARDWARE_WORDS = [
    "uncorrectable ECC error encountered",
    "CUDA error: unknown error",
    "GPU is lost"  # ,"Got completion from peer",
    "CUDA error: unspecified launch failure",
    "ibv_modify_qp failed with error No data available",
    "ibv_modify_qp failed with error Invalid argument",
    "ibv_open_device failed",
    "Error: Invalid receiver queue pair number",
    "NET/IB : Unable to open device",
    "Failed to initialize rdma protocol",
    "CUDA error: device-side assert triggered",
    "NET/IB : Got async event : local catastrophic error",
    "NVML: Failed to get usage(999): Unknown Error",
]

NOT_HARDWARE_WORDS = [
    "Watchdog caught collective operation timeout: WorkNCCL",
    "last enqueued NCCL work",
    "srun: error:",
    "slurmstepd: error:",
    "DUE TO NODE FAILURE, SEE SLURMCTLD",
]

BENIGN_WORDS = [
    'raise SignalException(f"Process',
    "The autoscaler failed with the following error",
    "srun: error:",
    "Accept failed Resource temporarily unavailable",
    "Could not receive type from localRank",
    "imaginaire/utils/callback",
    "Ocean not installed",
    "avoid data inconsistency, we are taking the entire process down",
    "Failed to save config to",
    "Due to the asynchronous nature of CUDA kernels, subsequent GPU operations might run on corrupted/incomplete data",
    "Failed to execute operation Close from rank",
    "Accept failed Success",
    "srun returned status",
    "Accept failed Invalid argument",
    "Error encountered progressing operation",
    "frame #",
    "NCCL INFO",
    "srun: Job step aborted",
    "[exiting program after",
    "Got async event : client reregistration",
    "Got async event : port active",
    "NVML: Failed to get Compute running procs",
    "error: Prolog hung on node",
    "Exited with exit code",
    "sbcast: error",
]

# MINIMUM_ERRORS_BEGINNING = 10
# MINIMUM_LINES = 100
# FIRST_RATIO = 0.5
# BEGINNING_RATION = 0.4
# BEGINNING_MULTI = 2.5

JOB_STARTED_NOT_DICT = {
    "job started": "The errors happened, during the job training process",
    "job not started": "The errors happened, and before the the job training running",
}

POLICIES = ["Suggest to NOT RESTART THE JOB IMMEDIATELY", "Suggest to RESTART THE JOB IMMEDIATELY"]

HARDWARE_THR = 40

CONTEXT_SIZE = 100_000

LLM_ENDPOINT_FAILED = "LLM ENDPOINT FAILED"

ENABLE_LLM_ERROR_EXTRACTION = False
