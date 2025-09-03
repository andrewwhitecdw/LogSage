#  Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
#  NVIDIA CORPORATION and its licensors retain all intellectual property
#  and proprietary rights in and to this software, related documentation
#  and any modifications thereto.  Any use, reproduction, disclosure or
#  distribution of this software and related documentation without an express
#  license agreement from NVIDIA CORPORATION is strictly prohibited.

SIZE = 4000
SIZE_TRACE = 1000
BATCH_WIDTH = 1000

llm_model = "nvdev/meta/llama-3.1-70b-instruct"
llm_function_id = "https://api.nvcf.nvidia.com/v2/nvcf/pexec/functions/8e04ee4f-53a5-4a39-85bd-fd40e635e799"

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
    "cuda failure",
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

MINIMUM_ERRORS_BEGINNING = 10
MINIMUM_LINES = 100
FIRST_RATIO = 0.5
BEGINNING_RATION = 0.4
BEGINNING_MULTI = 2.5

JOB_STARTED_NOT_DICT = {
    "job started": "The errors happened, during the job training process",
    "job not started": "The errors happened, and before the the job training running",
}

POLICIES = ["Suggest to NOT RESTART THE JOB IMMEDIATELY", "Suggest to RESTART THE JOB IMMEDIATELY"]

HARDWARE_THR = 40

CONTEXT_SIZE = 100_000

LLM_ENDPOINT_FAILED = "LLM ENDPOINT FAILED"

ENABLE_LLM_ERROR_EXTRACTION = False
