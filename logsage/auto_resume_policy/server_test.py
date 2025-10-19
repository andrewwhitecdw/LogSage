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

import logging
import os

from attribution_classes import AppLogs, ErrorAttribution, LRUCache
from consts import llm_model
from fastapi import FastAPI
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from log_sage import get_attribution_from_logs

# app configuration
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

llm = ChatNVIDIA(model=llm_model, top_p=1, top_k=1, temperature=0, seed=0)


@app.post("/errors/extract-attribution")
def extract_errors_attribution_from_logs(log: AppLogs) -> ErrorAttribution:
    """Input: List of application logs, List of system logs (including the reported host), List of participated host in the job.
    Output: List of application logs that identified as errors, List of system logs that identified as errors, Attribution: errors explanation, training stage categorization, application-system correlation, isolated nodes and GPU ranks.
    * The inputs can be empty lists.
    * The output can be empty lists but the attribution will have the text: "Errors not found", if the attribution is empty, it means that the service failed to get attribution.
    """
    error_attribution = get_attribution_from_logs(llm, log.lines, [], [])

    logger.info(f"Analysis complete: {error_attribution.application_errors_unique}")

    return error_attribution


log_path = (
    "/Users/helisha/Documents/nvidia_projects/thermal_poc/12B_hybrid_20T_phase1_5066686_date_25-08-15_time_17-35-27.log"
)

with open(log_path, encoding="latin-1") as f:
    tm_text = f.readlines()

app_logs = AppLogs()
app_logs.lines = tm_text

error_attribution = extract_errors_attribution_from_logs(app_logs)

print()
