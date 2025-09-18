#  Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
#  NVIDIA CORPORATION and its licensors retain all intellectual property
#  and proprietary rights in and to this software, related documentation
#  and any modifications thereto.  Any use, reproduction, disclosure or
#  distribution of this software and related documentation without an express
#  license agreement from NVIDIA CORPORATION is strictly prohibited.

import logging
import os
import uuid

from langchain_nvidia_ai_endpoints import ChatNVIDIA

from logsage.auto_resume_policy.attribution_classes import (  # .
    AppLogs,
    AppLogsLen,
    AttributionID,
    ErrorAttribution,
    ErrorAttributionWithJobId,
    LRUCache,
)
from logsage.auto_resume_policy.consts import llm_model
from logsage.auto_resume_policy.error_attribution import get_proposed_solution_cat
from logsage.auto_resume_policy.error_extraction import return_application_errors

# llm_model = "nvdev/workload-efficiency/llama-3.1-70b-instruct-deterministic"
llm_function_id = "https://api.nvcf.nvidia.com/v2/nvcf/pexec/functions/8e04ee4f-53a5-4a39-85bd-fd40e635e799"

# Configure logging
logger = logging.getLogger(__name__)

# Initialize caches and dictionaries
cache_dict = LRUCache(1_000_000)
logs_dict: dict[str, list[str]] = {}
attributionid_jobid_dict: dict[str, str] = {}


# App configuration
class Config:
    ATTRIBUTION = True
    VERBOSE = True
    ERROR_LLM = True
    ISOLATION = True
    NVIDIA_API_KEY: str = os.environ.get("NVIDIA_API_KEY", "")


config = Config()


def get_llm():
    """Get cached LLM instance."""
    # return ChatNVIDIA(model=llm_model,endpoint=llm_function_id,api_key=os.getenv("NVIDIA_API_KEY"),temperature = 0.0,top_p = 1,max_tokens = 50000)#ChatNVIDIA(model=consts.llm_model, api_key=os.getenv("NVAPI_KEY"), top_p=1, top_k=1, temperature=0, seed=0)
    return ChatNVIDIA(
        model=llm_model, api_key=config.NVIDIA_API_KEY, temperature=0.0, top_p=1, max_tokens=50000
    )  # ChatNVIDIA(model=consts.llm_model, api_key=os.getenv("NVAPI_KEY"), top_p=1, top_k=1, temperature=0, seed=0)


def get_attribution_from_file(log_path, error_llm, isolation, attribution, verbose):
    """Function to return application logs errors and resume policy

    Args:
        log_path: Path to the log file
        error_llm: Enable LLM error extraction
        isolation: Enable isolation mode
        attribution: Enable attribution analysis
        verbose: Enable verbose output


    Returns:
        ErrorAttribution object with analysis results
    """
    logger.info("Job processing started")

    llm = get_llm()

    attribution_output = {}
    attribution_output["attribution"] = {}
    logger.info("Error extraction started")

    with open(log_path, encoding="latin-1") as f:
        log_lines = f.readlines()

    app_data = return_application_errors(llm, log_lines, cache_dict, error_llm)
    application_errors_full = [error[0] for error in app_data.application_errors_list_full]

    if len(app_data.application_errors_list_full) == 0:
        logger.info("Error not found")
        return ErrorAttribution(
            application_errors_full=[],
            application_errors_unique=app_data.application_errors_list_unique,
            syslogs_errors_full=[],
            syslogs_errors_unique=[],
            auto_resume="",
            auto_resume_verbose="",
            attribution="",
            attribution_verbose="",
        )
    logger.info("Policy suggestion started")
    print("------------- Error attribution started -------------")
    auto_resume_output, auto_resume_verbose, attribution_output, attribution_verbose, training_started = (
        get_proposed_solution_cat(llm, app_data, isolation, attribution, verbose)
    )

    logger.info(auto_resume_output)

    print(auto_resume_output)

    return ErrorAttribution(
        application_errors_full=application_errors_full,
        application_errors_unique=app_data.application_errors_list_unique,
        syslogs_errors_full=[],
        syslogs_errors_unique=[],
        auto_resume=auto_resume_output,
        auto_resume_verbose=auto_resume_verbose,
        attribution=attribution_output,
        attribution_verbose=attribution_verbose,
    )


def get_attribution_from_directory(directory_path):
    """Process all .txt log files in the given directory to extract application errors and resume policy.

    Args:
        directory_path (str): Path to the directory containing .txt log files.
        cache_dict (dict): Cache dictionary for reuse across files.

    Returns:
        dict: Mapping of filename to application errors extracted.
    """
    # Initialize the LLM once
    llm = get_llm()

    output = {}

    import glob

    # Get all files matching pattern log_<rank>.txt
    log_files = glob.glob(directory_path + "/log_*.txt")
    log_lines = []
    for file_path in log_files:
        logger.error(f"Processing file: {file_path}")

        # Extract rank from filename
        filename = os.path.basename(file_path)
        rank = filename.split("_")[1].split(".")[0]
        try:
            # Read lines and prepend rank
            with open(file_path) as f:
                lines = f.readlines()

            updated_lines = [f"{rank}: {line}" for line in lines]
            print()

            log_lines.extend(updated_lines)

            logger.error(f"Error extraction started for: {filename}")

        except Exception as e:
            logger.error(f"Failed to process {filename}: {e}")
            output[filename] = f"Error: {e!s}"

    app_data = return_application_errors(llm, log_lines, cache_dict, "")
    application_errors_full = [error[0] for error in app_data.application_errors_list_full]
    directory = True

    if len(app_data.application_errors_list_full) == 0:
        logger.info("Error not found")
        return ErrorAttribution(
            application_errors_full=[],
            application_errors_unique=app_data.application_errors_list_unique,
            syslogs_errors_full=[],
            syslogs_errors_unique=[],
            attribution="",
        )
    logger.info("Policy suggestion started")
    print("------------- Error attribution started -------------")
    solution_cat_proposed, training_started = get_proposed_solution_cat(llm, app_data, directory)

    logger.info(solution_cat_proposed)

    print(solution_cat_proposed)

    return ErrorAttribution(
        application_errors_full=application_errors_full,
        application_errors_unique=app_data.application_errors_list_unique,
        syslogs_errors_full=[],
        syslogs_errors_unique=[],
        attribution=solution_cat_proposed,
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

        app_data = return_application_errors(llm, log_lines, cache_dict, config.ERROR_LLM)
        application_errors_full = [error[0] for error in app_data.application_errors_list_full]

        if len(app_data.application_errors_list_full) == 0:
            logger.info("Error not found")
            return ErrorAttribution(
                application_errors_full=[],
                application_errors_unique=app_data.application_errors_list_unique,
                syslogs_errors_full=[],
                syslogs_errors_unique=[],
                auto_resume="Errors not found",
                auto_resume_verbose="",
                attribution="",
                attribution_verbose="",
            )
        logger.info("Policy suggestion started")
        print("------------- Error attribution started -------------")
        auto_resume_output, auto_resume_verbose, attribution_output, attribution_verbose, training_started = (
            get_proposed_solution_cat(llm, app_data, config.ISOLATION, config.ATTRIBUTION, config.VERBOSE)
        )

        logger.info(auto_resume_output)

        print(auto_resume_output)

        return ErrorAttribution(
            application_errors_full=application_errors_full,
            application_errors_unique=app_data.application_errors_list_unique,
            syslogs_errors_full=[],
            syslogs_errors_unique=[],
            auto_resume=auto_resume_output,
            auto_resume_verbose=auto_resume_verbose,
            attribution=attribution_output,
            attribution_verbose=attribution_verbose,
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
            logger.error(f"Invalid attribution ID: {attribution_id}")
            return ErrorAttributionWithJobId(
                application_errors_full=[],
                application_errors_unique=[],
                syslogs_errors_full=[],
                syslogs_errors_unique=[],
                auto_resume="Bad jobid",
                auto_resume_verbose="Bad jobid",
                attribution="Bad jobid",
                attribution_verbose="Bad jobid",
                job_id="Bad jobid",
            )

        logger.info(f"Processing attribution ID: {attribution_id}")
        log_lines = logs_dict[attribution_id]
        job_id = attributionid_jobid_dict[attribution_id]

        # Clean up after processing
        logs_dict.pop(attribution_id, None)
        attributionid_jobid_dict.pop(attribution_id, None)

        app_data = return_application_errors(llm, log_lines, cache_dict, config.ERROR_LLM)
        application_errors_full = [error[0] for error in app_data.application_errors_list_full]

        if not application_errors_full:
            logger.info("No errors found in logs")
            return ErrorAttributionWithJobId(
                application_errors_full=[],
                application_errors_unique=app_data.application_errors_list_unique,
                syslogs_errors_full=[],
                syslogs_errors_unique=[],
                auto_resume="Errors not found",
                auto_resume_verbose="Errors not found",
                attribution="Errors not found",
                attribution_verbose="Errors not found",
                job_id=job_id,
            )

        # Get solution category and attribution
        logger.info("Getting policy suggestions")
        auto_resume_output, auto_resume_verbose, attribution_output, attribution_verbose, training_started = (
            get_proposed_solution_cat(llm, app_data, config.ISOLATION, config.ATTRIBUTION, config.VERBOSE)
        )

        logger.info(f"Policy suggestion: {auto_resume_output}")

        return ErrorAttributionWithJobId(
            application_errors_full=application_errors_full,
            application_errors_unique=app_data.application_errors_list_unique,
            syslogs_errors_full=[],
            syslogs_errors_unique=[],
            auto_resume=auto_resume_output,
            auto_resume_verbose=auto_resume_verbose,
            attribution=attribution_output,
            attribution_verbose=attribution_verbose,
            job_id=job_id,
        )

    except Exception as e:
        logger.error(f"Error in attribution analysis: {e!s}")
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
            logger.error(f"Invalid attribution ID: {attribution_id}")
            return AppLogsLen(lines_len=0)

        logs_dict[attribution_id].extend(app_logs.lines)
        app_log = AppLogs(lines=logs_dict[attribution_id])

        logger.info(f"Appended {len(app_logs.lines)} logs to attribution ID {attribution_id}")
        return AppLogsLen(lines_len=len(app_log.lines))

    except Exception as e:
        logger.error(f"Error appending logs: {e!s}")
        raise


import argparse


def main():
    # NVRx params:
    # ATTRIBUTION = False
    # VERBOSE = False
    # ERROR_LLM = False
    # ISOLATION = False

    parser = argparse.ArgumentParser(description="Run attribution analysis on logs.")

    parser.add_argument("filepath", type=str, help="Path to the log file")
    parser.add_argument("--error-llm", action="store_true", help="Enable ERROR_LLM")
    parser.add_argument("--isolation", action="store_true", help="Enable ISOLATION")
    parser.add_argument("--attribution", action="store_true", help="Enable ATTRIBUTION")
    parser.add_argument("--verbose", action="store_true", help="Enable VERBOSE output")

    args = parser.parse_args()

    # Call your function with parsed args
    attribution = get_attribution_from_file(
        args.filepath,
        args.error_llm,
        args.isolation,
        args.attribution,
        args.verbose,
    )


if __name__ == "__main__":
    # main()

    ATTRIBUTION = True
    VERBOSE = True
    ERROR_LLM = True
    ISOLATION = True

    attribution = get_attribution_from_file(
        "/Users/helisha/Documents/nvidia_projects/thermal_poc/64N@vid2vid_2B_control@seg_720p_t24_spaced_layer4_cr1pt1_hqv4p1_20250823_rectified_flow_image0p5_ctr_refim0p5@p0_1077350_date_25-09-12_time_00-24-26.log",
        ERROR_LLM,
        ISOLATION,
        ATTRIBUTION,
        VERBOSE,
    )

    print()
