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

import json
import logging
import sys
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from logsage.auto_resume_policy.utils import handle_text_file

try:
    from importlib.metadata import version

    __version__ = version("logsage")
except Exception:
    __version__ = "0.0.1"  # Fallback version

from logsage.auto_resume_policy.attribution_classes import (
    AppLogs,
    AppLogsLen,
    AttributionID,
    AttributionRequest,
    ErrorAttribution,
    ErrorAttributionWithJobId,
    LogsRequest,
    NewAttributionRequest,
)
from logsage.auto_resume_policy.config import Settings
from logsage.auto_resume_policy.consts import llm_model, list_llms
from logsage.auto_resume_policy.log_sage import (
    append_logs,
    generate_attribution_id,
    get_attribution_from_attribution_id,
)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Load configuration
config = Settings()

# Setup FastAPI app
app = FastAPI(
    title="Log Analysis Service",
    version=__version__,
    description="""
    ## Overview
    Service for extracting meaningful findings from AI training job logs via LLM prompting.

    ## Features
    - Generate error attributions using NVIDIA NIM
    - Process and analyze log streams
    """,
    summary="Service which extracts meaningful findings from SLURM job logs via LLM prompting.",
    contact={
        "name": "NVIDIA Networking AI Security Team",
        "email": "helisha@nvidia.com",
    },
    root_path=config.fast_api_root_path,
    debug=config.debug,
    docs_url="/docs",  # Swagger UI
    redoc_url="/redoc",  # ReDoc
    openapi_url="/openapi.json",
    openapi_tags=[
        {
            "name": "Health",
            "description": "Health check endpoints",
        },
        {
            "name": "System",
            "description": "System information and metadata",
        },
        {
            "name": "Logs",
            "description": "Log retrieval operations",
        },
        {
            "name": "Error Analysis",
            "description": "Error attribution and analysis endpoints",
        },
    ],
)


@lru_cache
def get_llm():
    """Get cached LLM instance."""

    model_name = handle_text_file(mode="read")
    if model_name not in list_llms:
        model_name = llm_model

    return ChatNVIDIA(model=model_name, api_key=config.nvidia_api_key, top_p=1, top_k=1, temperature=0, seed=0)


@app.on_event("startup")
async def startup_event():
    """Validate configuration on startup."""
    logger.info(f"Starting Log Analysis Service v{__version__}")
    logger.info(f"Debug mode: {config.debug}")

    # Validate required configuration
    if config.is_production():
        try:
            config.require_auth_tokens()
            logger.info("All required authentication tokens are present")
        except ValueError as e:
            logger.error(f"Configuration error: {e}")
            raise


@app.get("/healthz", tags=["Health"], summary="Health Check", description="Check if the service is running")
async def healthcheck():
    """Health check endpoint.

    Returns:
        dict: Status response with 'OK' if service is healthy
    """
    return {"status": "OK"}


@app.get("/version", tags=["System"], summary="Get Version", description="Get the current API version")
async def get_version():
    """Get API version information.

    Returns:
        dict: Version information including API version and other metadata
    """
    return {
        "version": __version__,
        "api": "Log Analysis Service",
        "python": sys.version.split()[0],
    }


@app.post(
    "/errors/attribution",
    response_model=ErrorAttribution,
    tags=["Error Analysis"],
    summary="Get Error Attribution",
    description="Analyze logs and get error attribution using a previously generated attribution ID",
    responses={
        200: {"description": "Successfully analyzed logs and returned attribution"},
        500: {"description": "Failed to analyze attribution"},
    },
)
def get_errors_attribution_from_attribution_id(
    attribution_request: AttributionRequest, llm: ChatNVIDIA = Depends(get_llm)
) -> ErrorAttributionWithJobId:
    """Get error attribution from attribution ID.

    Args:
        attribution_request: Request containing attribution ID
        llm: LLM instance for analysis

    Returns:
        ErrorAttributionWithJobId object containing analysis results
    """
    try:
        logger.info(f"Analyzing attribution ID: {attribution_request.attribution_id}")
        error_attribution = get_attribution_from_attribution_id(llm, attribution_request.attribution_id)

        if not error_attribution.auto_resume:
            error_attribution.auto_resume = "Error in LLM endpoint"

        return error_attribution
    except Exception as e:
        logger.error(f"Error in attribution analysis: {e!s}")
        raise HTTPException(status_code=500, detail="Failed to analyze attribution")


@app.post(
    "/errors/attribution_id",
    response_model=AttributionID,
    tags=["Error Analysis"],
    summary="Generate Attribution ID",
    description="Generate a unique attribution ID for a job to be used in subsequent analysis",
    responses={
        200: {"description": "Successfully generated attribution ID"},
        400: {"description": "Failed to generate attribution ID"},
    },
)
def get_attribution_id(attribution_request: NewAttributionRequest) -> AttributionID:
    """Generate attribution ID for a job.

    Args:
        attribution_request: Request containing job ID

    Returns:
        AttributionID object
    """
    try:
        logger.info(f"Generating attribution ID for job {attribution_request.job_id}")
        attribution_id = generate_attribution_id(attribution_request.job_id)
        return attribution_id
    except Exception as e:
        logger.error(f"Error generating attribution ID: {e!s}")
        raise HTTPException(status_code=400, detail="Failed to generate attribution ID")


@app.post(
    "/errors/logs",
    response_model=AppLogsLen,
    tags=["Error Analysis"],
    summary="Submit Logs for Analysis",
    description="Submit log streams for analysis with an attribution ID",
    responses={
        200: {"description": "Successfully processed logs"},
        400: {"description": "Invalid log stream format"},
        500: {"description": "Failed to process logs"},
    },
)
def post_logs(logs_request: LogsRequest) -> AppLogsLen:
    """Post logs for analysis.

    Args:
        logs_request: Request containing logs and attribution ID

    Returns:
        AppLogsLen object containing number of logs processed
    """
    logger.info(
        f"Processing logs for attribution ID: {logs_request.attribution_id}, log stream: {len(logs_request.log_stream)}"
    )

    try:
        log_stream_json = json.loads(logs_request.log_stream)
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in log stream: {e!s}")
        raise HTTPException(status_code=400, detail="Invalid log stream format")

    try:
        log_messages = []
        for entry in log_stream_json:
            for value in entry.get("values", []):
                timestamp, log_data_str = value
                log_data = json.loads(log_data_str)
                body = log_data.get("body", "")
                log_messages.append(body)

        log = AppLogs(lines=log_messages)
        app_logs_len = append_logs(logs_request.attribution_id, log)

        return app_logs_len
    except Exception as e:
        logger.error(f"Error processing logs: {e!s}")
        raise HTTPException(status_code=500, detail="Failed to process logs")
