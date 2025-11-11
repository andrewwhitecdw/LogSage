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

import argparse
import logging
import os
import uuid
import re

from langchain_nvidia_ai_endpoints import ChatNVIDIA

from logsage.auto_resume_policy.attribution_classes import (
    AppLogs,
    AppLogsLen,
    AttributionID,
    ErrorAttribution,
    ErrorAttributionWithJobId,
    LRUCache,
)
from logsage.auto_resume_policy.config import Config
from logsage.auto_resume_policy.consts import XSS_FILTERING, PERSONAL_ENDPOINT
from logsage.auto_resume_policy.error_attribution import get_proposed_solution_cat
from logsage.auto_resume_policy.error_extraction import return_application_errors
from logsage.auto_resume_policy.utils import sanitize_xss, handle_text_file

from langchain_nvidia_ai_endpoints import Model, register_model

# Configure logging
logger = logging.getLogger(__name__)

# Initialize caches and dictionaries
cache_dict = LRUCache(1_000_000)
cache_user_dict = {}
# TODO: Consider thread safety for global mutable state.
logs_dict: dict[str, list[str]] = {}
attributionid_jobid_dict: dict[str, str] = {}
attributionid_userid_dict: dict[str, str] = {}

config = Config()

def get_llm():
    """Get LLM instance."""

    if PERSONAL_ENDPOINT:

        register_model(
            Model(
                id=config.MODEL_NAME,
                model_type="chat",
                client="ChatNVIDIA",
                endpoint=config.MODEL_FUNCTION_ID
            )
        )

        llm = ChatNVIDIA(model=config.MODEL_NAME, api_key=config.NVIDIA_API_KEY, temperature=0.0, top_p=1, max_tokens=50000)
    else:
        model_name = handle_text_file(mode="read")
        if model_name == "ExceptionFile":
            model_name = config.MODEL_NAME
        try:
            llm = ChatNVIDIA(model=model_name, api_key=config.NVIDIA_API_KEY, temperature=0.0, top_p=1,
                             max_tokens=50000)
        except:
            llm = ChatNVIDIA(model=config.MODEL_NAME, api_key=config.NVIDIA_API_KEY, temperature=0.0, top_p=1,
                             max_tokens=50000)

    return llm

def split_by_cycle(log_lines):
    """
    Split a list of log lines into chunks between 'Cycle: N' and 'Cycle: N+1'.

    Args:
        log_lines (list[str]): Lines from the log.

    Returns:
        list[list[str]]: Each sublist represents one cycle's chunk.
    """
    cycle_pattern = re.compile(r"Cycle:\s*(\d+)")
    cycle_indices = {}

    # 1️⃣ Find the FIRST occurrence index for each cycle number
    for i, line in enumerate(log_lines):
        match = cycle_pattern.search(line)
        if match:
            cycle_num = int(match.group(1))
            if cycle_num not in cycle_indices:
                cycle_indices[cycle_num] = i

    if not cycle_indices:
        return [log_lines]  # no cycles found → one big chunk

    # 2️⃣ Sort cycles numerically
    sorted_cycles = sorted(cycle_indices.items())

    # 3️⃣ Slice the logs between each cycle
    chunks = []
    for idx, (cycle_num, start_idx) in enumerate(sorted_cycles):
        # next cycle start (if exists)
        if idx + 1 < len(sorted_cycles):
            next_start_idx = sorted_cycles[idx + 1][1]
            chunk = log_lines[start_idx:next_start_idx]
        else:
            # last cycle → go until end
            chunk = log_lines[start_idx:]
        chunks.append(chunk)

    return chunks

def get_attribution_from_file(log_path, isolation, attribution, verbose):
    """Function to return application logs errors and resume policy

    Args:
        log_path: Path to the log file
        isolation: Enable isolation mode
        attribution: Enable attribution analysis
        verbose: Enable verbose output


    Returns:
        ErrorAttribution object with analysis results
    """
    logger.info("Job processing started")


    # TODO:
    # Prio by 'error' and 'fault' is higher than limit, 'saved' for checkpoints, 'iteration'/'iter/epoch' for iterations
    # Timeout for batch error extraction and return by 'error: '...
    # Harden cycles history and tests...

    if (not PERSONAL_ENDPOINT and (not config.MODEL_NAME or not config.NVIDIA_API_KEY)) or (PERSONAL_ENDPOINT and (not config.MODEL_NAME or not config.NVIDIA_API_KEY or not config.MODEL_FUNCTION_ID)):
        logger.info("Missing NVIDIA endpoint env var")
        return ErrorAttribution(
            application_errors_full=[],
            application_errors_unique=[],
            syslogs_errors_full=[],
            syslogs_errors_unique=[],
            auto_resume="Missing NVIDIA endpoint env var",
            auto_resume_verbose="Missing NVIDIA endpoint env var",
            attribution="Missing NVIDIA endpoint env var",
        )

    llm = get_llm()

    logger.info("Error extraction started")

    with open(log_path, encoding="latin-1") as f:
        log_lines = f.readlines()

    app_data = return_application_errors(llm, log_lines, cache_dict)
    application_errors_full = [error[0] for error in app_data.application_errors_list_full]

    if XSS_FILTERING:
        application_errors_list_unique = [
            sanitize_xss(error)
            for error in app_data.application_errors_list_unique
        ]
    else:
        application_errors_list_unique = app_data.application_errors_list_unique

    if len(app_data.application_errors_list_full) == 0:
        logger.info("Error not found")
        return ErrorAttribution(
            application_errors_full=[],
            application_errors_unique=application_errors_list_unique,
            syslogs_errors_full=[],
            syslogs_errors_unique=[],
            auto_resume="",
            auto_resume_verbose="",
            attribution="",
        )
    logger.info("Policy suggestion and Error attribution started")
    auto_resume_output, auto_resume_verbose, attribution_output, attribution_verbose, training_started = (
        get_proposed_solution_cat(llm, app_data, isolation, attribution, verbose)
    )

    logger.info(auto_resume_output)

    if XSS_FILTERING:
        application_errors_full = [sanitize_xss(error) for error in application_errors_full]
        auto_resume_output = sanitize_xss(auto_resume_output)
        auto_resume_verbose = sanitize_xss(auto_resume_verbose)
        attribution_output = sanitize_xss(attribution_output)

    return ErrorAttribution(
        application_errors_full=application_errors_full,
        application_errors_unique=application_errors_list_unique,
        syslogs_errors_full=[],
        syslogs_errors_unique=[],
        auto_resume=auto_resume_output,
        auto_resume_verbose=auto_resume_verbose,
        attribution=attribution_output,
    )


def get_attribution_from_logs(
    llm: ChatNVIDIA, log_lines: list[str], syslogs_lines: list[str], participated_hosts: list[str]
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

        app_data = return_application_errors(llm, log_lines, cache_dict)
        application_errors_full = [error[0] for error in app_data.application_errors_list_full]

        if XSS_FILTERING:
            application_errors_list_unique = [
                sanitize_xss(error)
                for error in app_data.application_errors_list_unique
            ]
        else:
            application_errors_list_unique = app_data.application_errors_list_unique

        if len(app_data.application_errors_list_full) == 0:
            logger.info("Error not found")
            return ErrorAttribution(
                application_errors_full=[],
                application_errors_unique=application_errors_list_unique,
                syslogs_errors_full=[],
                syslogs_errors_unique=[],
                auto_resume="Errors not found",
                auto_resume_verbose="",
                attribution="",
            )
        logger.info("Policy suggestion and Error attribution started")
        auto_resume_output, auto_resume_verbose, attribution_output, attribution_verbose, training_started = (
            get_proposed_solution_cat(llm, app_data, config.ISOLATION, config.ATTRIBUTION, config.VERBOSE)
        )

        logger.info(auto_resume_output)

        if XSS_FILTERING:
            application_errors_full = [sanitize_xss(error) for error in application_errors_full]
            auto_resume_output = sanitize_xss(auto_resume_output)
            auto_resume_verbose = sanitize_xss(auto_resume_verbose)
            attribution_output = sanitize_xss(attribution_output)

        return ErrorAttribution(
            application_errors_full=application_errors_full,
            application_errors_unique=application_errors_list_unique,
            syslogs_errors_full=[],
            syslogs_errors_unique=[],
            auto_resume=auto_resume_output,
            auto_resume_verbose=auto_resume_verbose,
            attribution=attribution_output,
        )

    except Exception as e:
        logger.error(f"Error in attribution analysis: {e!s}")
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
            logger.info(f"Invalid attribution ID: {attribution_id}")
            return ErrorAttributionWithJobId(
                application_errors_full=[],
                application_errors_unique=[],
                syslogs_errors_full=[],
                syslogs_errors_unique=[],
                auto_resume="Bad jobid",
                auto_resume_verbose="Bad jobid",
                attribution="Bad jobid",
                job_id="Bad jobid",
            )

        logger.info(f"Processing attribution ID: {attribution_id}")
        log_lines = logs_dict[attribution_id]
        job_id = attributionid_jobid_dict[attribution_id]

        user_id = ""
        if attribution_id in attributionid_userid_dict:
            user_id = attributionid_userid_dict[attribution_id]
            attributionid_userid_dict.pop(attribution_id, None)

        if user_id in cache_user_dict:
            cache_user = cache_user_dict[user_id]
        else:
            cache_user_dict[user_id] = LRUCache(1_000_000)
            cache_user = cache_user_dict[user_id]

        # Clean up after processing
        logs_dict.pop(attribution_id, None)
        attributionid_jobid_dict.pop(attribution_id, None)

        app_data = return_application_errors(llm, log_lines, cache_user)
        application_errors_full = [error[0] for error in app_data.application_errors_list_full]

        if XSS_FILTERING:
            application_errors_list_unique = [
                sanitize_xss(error)
                for error in app_data.application_errors_list_unique
            ]
        else:
            application_errors_list_unique = app_data.application_errors_list_unique

        if not application_errors_full:
            logger.info("No errors found in logs")
            return ErrorAttributionWithJobId(
                application_errors_full=[],
                application_errors_unique=application_errors_list_unique,
                syslogs_errors_full=[],
                syslogs_errors_unique=[],
                auto_resume="Errors not found",
                auto_resume_verbose="Errors not found",
                attribution="Errors not found",
                job_id=job_id,
            )

        # Get solution category and attribution
        logger.info("Policy suggestion and Error attribution started")
        auto_resume_output, auto_resume_verbose, attribution_output, attribution_verbose, training_started = (
            get_proposed_solution_cat(llm, app_data, config.ISOLATION, config.ATTRIBUTION, config.VERBOSE)
        )

        logger.info(f"Policy suggestion: {auto_resume_output}")

        if XSS_FILTERING:
            application_errors_full = [sanitize_xss(error) for error in application_errors_full]
            auto_resume_output = sanitize_xss(auto_resume_output)
            auto_resume_verbose = sanitize_xss(auto_resume_verbose)
            attribution_output = sanitize_xss(attribution_output)
            attribution_verbose = sanitize_xss(attribution_verbose)

        return ErrorAttributionWithJobId(
            application_errors_full=application_errors_full,
            application_errors_unique=application_errors_list_unique,
            syslogs_errors_full=[],
            syslogs_errors_unique=[],
            auto_resume=auto_resume_output,
            auto_resume_verbose=auto_resume_verbose,
            attribution=attribution_output,
            job_id=job_id,
        )

    except Exception as e:
        logger.error(f"Error in attribution analysis: {e!s}")
        raise


def generate_attribution_id(job_id: str, user_id: str = "") -> AttributionID:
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

        attributionid_userid_dict[attribution_id] = user_id

        logger.info(f"Generated attribution ID {attribution_id} for job {job_id}")
        return attribution_id_obj

    except Exception as e:
        logger.error(f"Error generating attribution ID: {e!s}")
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
            logger.info(f"Invalid attribution ID: {attribution_id}")
            return AppLogsLen(lines_len=0)

        logs_dict[attribution_id].extend(app_logs.lines)
        app_log = AppLogs(lines=logs_dict[attribution_id])

        logger.info(f"Appended {len(app_logs.lines)} logs to attribution ID {attribution_id}")
        return AppLogsLen(lines_len=len(app_log.lines))

    except Exception as e:
        logger.error(f"Error appending logs: {e!s}")
        raise


def main():
    # NVRx params:
    # ATTRIBUTION = False
    # VERBOSE = False
    # ISOLATION = False

    parser = argparse.ArgumentParser(description="Run attribution analysis on logs.")

    parser.add_argument("filepath", type=str, help="Path to the log file")
    parser.add_argument("--isolation", action="store_true", help="Enable ISOLATION")
    parser.add_argument("--attribution", action="store_true", help="Enable ATTRIBUTION")
    parser.add_argument("--verbose", action="store_true", help="Enable VERBOSE output")

    args = parser.parse_args()

    # Call your function with parsed args
    attribution = get_attribution_from_file(
        args.filepath,
        args.isolation,
        args.attribution,
        args.verbose,
    )


if __name__ == "__main__":
    main()
