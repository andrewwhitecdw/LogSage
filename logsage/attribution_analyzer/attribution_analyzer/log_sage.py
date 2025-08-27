#  Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
#  NVIDIA CORPORATION and its licensors retain all intellectual property
#  and proprietary rights in and to this software, related documentation
#  and any modifications thereto.  Any use, reproduction, disclosure or
#  distribution of this software and related documentation without an express
#  license agreement from NVIDIA CORPORATION is strictly prohibited.

import logging
import uuid
from typing import Dict, List, Optional, Tuple

from langchain_nvidia_ai_endpoints import ChatNVIDIA

from attribution_analyzer.attribution_classes import (
    AppLogs,
    AppLogsLen,
    AttributionID,
    ErrorAttribution,
    ErrorAttributionWithJobId,
    LRUCache,
)
from attribution_analyzer.error_attribution import get_proposed_solution_cat
from attribution_analyzer.error_extraction import return_application_errors

# Configure logging
logger = logging.getLogger(__name__)

# Initialize caches and dictionaries
cache_dict = LRUCache(1_000_000)
logs_dict: Dict[str, List[str]] = {}
attributionid_jobid_dict: Dict[str, str] = {}


def get_attribution_from_logs(
    llm: ChatNVIDIA, log_lines: List[str], syslogs_lines: List[str], participated_hosts: List[str]
) -> ErrorAttribution:
    """Extract error attribution from application logs.

    Args:
        llm: ChatNVIDIA instance for analysis
        log_lines: List of application log lines
        syslogs_lines: List of system log lines
        participated_hosts: List of participating hosts

    Returns:
        ErrorAttribution object containing analysis results

    Raises:
        Exception: If there's an error during attribution analysis
    """
    try:
        logger.info("Starting job processing")

        # Extract application errors
        (
            application_errors_list_full,
            application_errors_list_unique,
            batch_list,
            tm_text_unique,
            finished,
            application_errors_list_iteration,
            traceback_dict,
            training_started,
        ) = return_application_errors(llm, log_lines, cache_dict, "")

        application_errors_full = [error[0] for error in application_errors_list_full]

        if not application_errors_list_full:
            logger.info("No errors found in logs")
            return ErrorAttribution(
                application_errors_full=[],
                application_errors_unique=[],
                syslogs_errors_full=[],
                syslogs_errors_unique=[],
                attribution="Errors not found",
            )

        # Get solution category and attribution
        logger.info("Getting policy suggestions")
        solution_cat_proposed, training_started, error_category = get_proposed_solution_cat(
            llm,
            application_errors_list_full,
            tm_text_unique,
            application_errors_list_iteration,
            traceback_dict,
            training_started,
        )
        logger.info(f"Policy suggestion: {solution_cat_proposed}")

        return ErrorAttribution(
            application_errors_full=application_errors_full,
            application_errors_unique=application_errors_list_unique,
            syslogs_errors_full=[],
            syslogs_errors_unique=[],
            attribution=solution_cat_proposed,
        )

    except Exception as e:
        logger.error(f"Error in attribution analysis: {str(e)}")
        raise


def get_attribution_from_attribution_id(llm: ChatNVIDIA, attribution_id: str) -> ErrorAttributionWithJobId:
    """Get error attribution from attribution ID.

    Args:
        llm: ChatNVIDIA instance for analysis
        attribution_id: Unique identifier for the attribution

    Returns:
        ErrorAttributionWithJobId object containing analysis results

    Raises:
        Exception: If there's an error during attribution analysis
    """
    try:
        if attribution_id not in attributionid_jobid_dict or attribution_id not in logs_dict:
            logger.error(f"Invalid attribution ID: {attribution_id}")
            return ErrorAttributionWithJobId(
                application_errors_full=[],
                application_errors_unique=[],
                syslogs_errors_full=[],
                syslogs_errors_unique=[],
                attribution="Bad jobid",
                job_id="Bad jobid",
            )

        logger.info(f"Processing attribution ID: {attribution_id}")
        log_lines = logs_dict[attribution_id]
        job_id = attributionid_jobid_dict[attribution_id]

        # Clean up after processing
        logs_dict.pop(attribution_id, None)
        attributionid_jobid_dict.pop(attribution_id, None)

        # Extract application errors
        (
            application_errors_list_full,
            application_errors_list_unique,
            batch_list,
            tm_text_unique,
            finished,
            application_errors_list_iteration,
            traceback_dict,
            training_started,
        ) = return_application_errors(llm, log_lines, cache_dict, "")

        application_errors_full = [error[0] for error in application_errors_list_full]

        if not application_errors_list_full:
            logger.info("No errors found in logs")
            return ErrorAttributionWithJobId(
                application_errors_full=[],
                application_errors_unique=[],
                syslogs_errors_full=[],
                syslogs_errors_unique=[],
                attribution="Errors not found",
                job_id=job_id,
            )

        # Get solution category and attribution
        logger.info("Getting policy suggestions")
        solution_cat_proposed, training_started, error_category = get_proposed_solution_cat(
            llm,
            application_errors_list_full,
            tm_text_unique,
            application_errors_list_iteration,
            traceback_dict,
            training_started,
        )
        logger.info(f"Policy suggestion: {solution_cat_proposed}")

        return ErrorAttributionWithJobId(
            application_errors_full=application_errors_full,
            application_errors_unique=application_errors_list_unique,
            syslogs_errors_full=[],
            syslogs_errors_unique=[],
            attribution=solution_cat_proposed,
            job_id=job_id,
        )

    except Exception as e:
        logger.error(f"Error in attribution analysis: {str(e)}")
        raise


def generate_attribution_id(job_id: str) -> AttributionID:
    """Generate a unique attribution ID for a job.

    Args:
        job_id: Job identifier

    Returns:
        AttributionID object containing the generated ID

    Raises:
        Exception: If there's an error generating the attribution ID
    """
    try:
        attribution_id = str(uuid.uuid4())
        attribution_id_obj = AttributionID(attribution_id=attribution_id)

        # Initialize storage for this attribution ID
        logs_dict[attribution_id] = []
        attributionid_jobid_dict[attribution_id] = job_id

        logger.info(f"Generated attribution ID {attribution_id} for job {job_id}")
        return attribution_id_obj

    except Exception as e:
        logger.error(f"Error generating attribution ID: {str(e)}")
        raise


def append_logs(attribution_id: str, app_logs: AppLogs) -> AppLogsLen:
    """Append logs to an existing attribution ID.

    Args:
        attribution_id: Unique identifier for the attribution
        app_logs: Application logs to append

    Returns:
        AppLogsLen object containing the number of logs

    Raises:
        Exception: If there's an error appending logs
    """
    try:
        if attribution_id not in attributionid_jobid_dict or attribution_id not in logs_dict:
            logger.error(f"Invalid attribution ID: {attribution_id}")
            return AppLogsLen(lines_len=0)

        logs_dict[attribution_id].extend(app_logs.lines)
        app_log = AppLogs(lines=logs_dict[attribution_id])

        logger.info(f"Appended {len(app_logs.lines)} logs to attribution ID {attribution_id}")
        return AppLogsLen(lines_len=len(app_log.lines))

    except Exception as e:
        logger.error(f"Error appending logs: {str(e)}")
        raise
