#  Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
#  NVIDIA CORPORATION and its licensors retain all intellectual property
#  and proprietary rights in and to this software, related documentation
#  and any modifications thereto.  Any use, reproduction, disclosure or
#  distribution of this software and related documentation without an express
#  license agreement from NVIDIA CORPORATION is strictly prohibited.

import json
import logging
import os
from datetime import datetime, timedelta
from functools import lru_cache
from http.client import HTTPException
from typing import List, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from pydantic import BaseModel, Field

from attribution_analyzer.attribution_classes import (
    ADILog,
    AppLogs,
    AppLogsLen,
    AttributionID,
    AttributionRequest,
    ErrorAttribution,
    ErrorAttributionWithJobId,
    JobLogsResult,
    LogsRequest,
    LRUCache,
    NewAttributionRequest,
)
from attribution_analyzer.consts import llm_model
from attribution_analyzer.log_sage import (
    append_logs,
    generate_attribution_id,
    get_attribution_from_attribution_id,
    get_attribution_from_logs,
)
from attribution_analyzer.loki_client import LokiLogFetcher

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# App configuration
class Config:
    MAX_JOB_AGE_DAYS: int = int(os.environ.get("MAX_JOB_AGE_DAYS", "7"))
    LOKI_AUTH_TOKEN: str = os.environ.get("LOKI_AUTH_TOKEN", "")
    LOKI_URL: str = os.environ.get("LOKI_URL", "https://otys-cs-logs.nvidia.com")
    FAST_API_ROOT_PATH: str = os.environ.get("FAST_API_ROOT_PATH", "")
    DEBUG: bool = os.environ.get("DEBUG", "false").lower() == "true"
    NVIDIA_API_KEY: str = os.environ.get("NVIDIA_API_KEY", "")

    CLUSTER_NAME_ID_MAP = {
        "cw-dfw": "draco-cw-DFW",
        "cw-pdx": "draco-cw-PDX",
        "aws-iad": "draco-aws-IAD",
    }


config = Config()

# Setup FastAPI app
app = FastAPI(
    title="Log Analysis Service",
    summary="Service which extracts meaningful findings from SLURM job logs via LLM prompting.",
    contact={
        "name": "NVIDIA APS AI Efficiency Team",
        "email": "APS_AI_Efficiency@exchange.nvidia.com",
    },
    root_path=config.FAST_API_ROOT_PATH,
    debug=config.DEBUG,
)

# Setup Loki client
loki_client = LokiLogFetcher(loki_url=config.LOKI_URL, auth_token=config.LOKI_AUTH_TOKEN)


@lru_cache()
def get_llm():
    """Get cached LLM instance."""
    return ChatNVIDIA(model=llm_model, api_key=config.NVIDIA_API_KEY, top_p=1, top_k=1, temperature=0, seed=0)


@app.get("/healthz")
async def healthcheck():
    """Health check endpoint."""
    return {"status": "OK"}


@app.get("/logs")
def logs_for_job(cluster_name: Literal["cw-dfw", "cw-pdx", "aws-iad"], job_id: str) -> JobLogsResult:
    """Fetch logs for a specific job."""
    try:
        query = f"""{{exporter="OTLP", appName="slurm-app-log", serviceName="{config.CLUSTER_NAME_ID_MAP[cluster_name]}"}}
                    |= "{job_id}"
                    | json
                    | attributes_job_id="{job_id}"
        """
        job_query = loki_client.fetch_logs(
            query=query,
            start_time=datetime.now() - timedelta(days=config.MAX_JOB_AGE_DAYS),
            end_time=datetime.now(),
            max_num_pages=1000,
        )

        return JobLogsResult(
            job_id=job_id,
            cluster_name=cluster_name,
            log_lines=job_query.log_lines,
        )
    except Exception as e:
        logger.error(f"Error fetching logs for job {job_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to fetch job logs")


@app.post("/errors/attribution", response_model=ErrorAttribution)
def get_errors_attribution_from_attribution_id(
    attribution_request: AttributionRequest, llm: ChatNVIDIA = Depends(get_llm)
) -> ErrorAttributionWithJobId:
    """
    Get error attribution from attribution ID.

    Args:
        attribution_request: Request containing attribution ID
        llm: LLM instance for analysis

    Returns:
        ErrorAttributionWithJobId object containing analysis results
    """
    try:
        logger.info(f"Analyzing attribution ID: {attribution_request.attribution_id}")
        error_attribution = get_attribution_from_attribution_id(llm, attribution_request.attribution_id)

        if not error_attribution.attribution:
            error_attribution.attribution = "Error in LLM endpoint"

        return error_attribution
    except Exception as e:
        logger.error(f"Error in attribution analysis: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to analyze attribution")


@app.post("/errors/attribution_id", response_model=AttributionID)
def get_attribution_id(attribution_request: NewAttributionRequest) -> AttributionID:
    """
    Generate attribution ID for a job.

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
        logger.error(f"Error generating attribution ID: {str(e)}")
        raise HTTPException(status_code=400, detail="Failed to generate attribution ID")


@app.post("/errors/logs", response_model=AppLogsLen)
def post_logs(logs_request: LogsRequest) -> AppLogsLen:
    """
    Post logs for analysis.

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
        logger.error(f"Invalid JSON in log stream: {str(e)}")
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
        logger.error(f"Error processing logs: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to process logs")
