#  Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
#  NVIDIA CORPORATION and its licensors retain all intellectual property
#  and proprietary rights in and to this software, related documentation
#  and any modifications thereto.  Any use, reproduction, disclosure or
#  distribution of this software and related documentation without an express
#  license agreement from NVIDIA CORPORATION is strictly prohibited.

import logging
import os

from fastapi import FastAPI
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from attribution_classes import LRUCache, AppLogs, ErrorAttribution, JobLogsResult
from consts import llm_model
from log_sage import get_attribution_from_logs

# app configuration
MAX_JOB_AGE_DAYS = int(os.environ.get("MAX_JOB_AGE_DAYS", "7"))
LOKI_AUTH_TOKEN = os.environ.get("LOKI_AUTH_TOKEN", "")
LOKI_URL = os.environ.get("LOKI_URL", "https://otys-cs-logs.nvidia.com")
FAST_API_ROOT_PATH = os.environ.get("FAST_API_ROOT_PATH", "")
DEBUG = os.environ.get("DEBUG", "false").lower() == "true"

# available clusters (important since job IDs are incremental values and not unique across clusters)
CLUSTER_NAME_ID_MAP = {
    "cw-dfw": "draco-cw-DFW",
    "cw-pdx": "draco-cw-PDX",
    "aws-iad": "draco-aws-IAD",
}

# setup FastAPI app
app = FastAPI(
    title="Log Analysis Service",
    summary="Service which extracts meaningful findings from SLURM job logs via LLM prompting.",
    contact={
        "name": "NVIDIA APS AI Efficiency Team",
        "email": "APS_AI_Efficiency@exchange.nvidia.com",
    },
    root_path=FAST_API_ROOT_PATH,
    debug=DEBUG,
)

# setup uvicorn logger
logger = logging.getLogger("uvicorn.error")


cache_dict = LRUCache(1_000_000)

llm = ChatNVIDIA(
        model = llm_model,
        top_p = 1,
        top_k = 1,
        temperature = 0,
        seed = 0
    )

@app.post("/errors/extract-attribution")
def extract_errors_attribution_from_logs(log: AppLogs) -> ErrorAttribution:
    """
    Input: List of application logs, List of system logs (including the reported host), List of participated host in the job.
    Output: List of application logs that identified as errors, List of system logs that identified as errors, Attribution: errors explanation, training stage categorization, application-system correlation, isolated nodes and GPU ranks.
    * The inputs can be empty lists.
    * The output can be empty lists but the attribution will have the text: "Errors not found", if the attribution is empty, it means that the service failed to get attribution.
    """

    error_attribution= get_attribution_from_logs(llm, log.lines, [], [],cache_dict)

    logger.info(f"Analysis complete: {error_attribution.application_errors_unique}")

    return error_attribution


log_path = "/Users/helisha/Documents/nvidia_projects/LogSageX/aps286979.log"

with open(log_path, encoding='latin-1') as f:
    tm_text = f.readlines()

app_logs = AppLogs()
app_logs.lines = tm_text

error_attribution = extract_errors_attribution_from_logs(app_logs)

print()
