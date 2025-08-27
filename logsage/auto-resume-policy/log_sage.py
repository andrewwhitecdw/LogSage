#  Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
#  NVIDIA CORPORATION and its licensors retain all intellectual property
#  and proprietary rights in and to this software, related documentation
#  and any modifications thereto.  Any use, reproduction, disclosure or
#  distribution of this software and related documentation without an express
#  license agreement from NVIDIA CORPORATION is strictly prohibited.

import logging
import time

from .attribution_classes import ErrorAttribution #.
from error_attribution import get_proposed_solution_cat
from error_extraction import return_application_errors

import pandas as pd

from attribution_classes import (
    LRUCache
)

import consts

import os

from langchain_nvidia_ai_endpoints import ChatNVIDIA

from langchain_nvidia_ai_endpoints import Model, register_model

llm_model = "nvdev/workload-efficiency/llama-3.1-70b-instruct-deterministic"
llm_function_id = "https://api.nvcf.nvidia.com/v2/nvcf/pexec/functions/8e04ee4f-53a5-4a39-85bd-fd40e635e799"

"""register_model(
    Model(
        id=llm_model,
        model_type="chat",
        client="ChatNVIDIA",
        endpoint=llm_function_id
    )
)"""

# setup uvicorn logger
logger = logging.getLogger("uvicorn.error")

cache_dict = LRUCache(1_000_000)

def get_attribution_from_logs(llm: ChatNVIDIA, log_lines):
    """Function to return application logs errors and resume policy

    Args:
        log_lines: application logs
        cache_dict: cache dict

    Returns:
        application logs errors and resume policy
    """
    logger.error(f"Job processing started")

    attribution_output = {}
    attribution_output['attribution'] = {}
    logger.error(f"Error extraction started")
    app_data = return_application_errors(
        llm, log_lines, cache_dict, "")
    application_errors_full = [error[0] for error in app_data.application_errors_list_full]

    if len(app_data.application_errors_list_full) == 0:
        logger.info(f"Error not found")
        return ErrorAttribution(
        application_errors_full=[],
        application_errors_unique=app_data.application_errors_list_unique,
        syslogs_errors_full=[],
        syslogs_errors_unique=[],
        attribution=""
    )
    else:
        logger.info(f"Policy suggestion started")
        solution_cat_proposed, training_started = get_proposed_solution_cat(
            llm, app_data)

        logger.info(solution_cat_proposed)

    return ErrorAttribution(
        application_errors_full=application_errors_full,
        application_errors_unique=app_data.application_errors_list_unique,
        syslogs_errors_full=[],
        syslogs_errors_unique=[],
        attribution=solution_cat_proposed,
    )

def get_llm():
    """Get cached LLM instance."""
    #return ChatNVIDIA(model=llm_model,endpoint=llm_function_id,api_key=os.getenv("NVIDIA_API_KEY"),temperature = 0.0,top_p = 1,max_tokens = 50000)#ChatNVIDIA(model=consts.llm_model, api_key=os.getenv("NVAPI_KEY"), top_p=1, top_k=1, temperature=0, seed=0)
    return ChatNVIDIA(model=consts.llm_model, api_key=os.getenv("NVDEV_API_KEY"), temperature=0.0,
                      top_p=1,
                      max_tokens=50000)  # ChatNVIDIA(model=consts.llm_model, api_key=os.getenv("NVAPI_KEY"), top_p=1, top_k=1, temperature=0, seed=0)

def get_attribution_from_file(log_path,error_llm,isolation,attribution,verbose):
    """Function to return application logs errors and resume policy

    Args:
        log_lines: application logs
        cache_dict: cache dict

    Returns:
        application logs errors and resume policy
    """
    logger.error(f"Job processing started")

    llm = get_llm()

    attribution_output = {}
    attribution_output['attribution'] = {}
    logger.error(f"Error extraction started")

    with open(log_path, encoding='latin-1') as f:
        log_lines = f.readlines()

    app_data = return_application_errors(
        llm, log_lines, cache_dict,error_llm)
    application_errors_full = [error[0] for error in app_data.application_errors_list_full]

    if len(app_data.application_errors_list_full) == 0:
        logger.info(f"Error not found")
        return ErrorAttribution(
        application_errors_full=[],
        application_errors_unique=app_data.application_errors_list_unique,
        syslogs_errors_full=[],
        syslogs_errors_unique=[],
        auto_resume="",
        auto_resume_verbose="",
        attribution="",
        attribution_verbose=""
    )
    else:
        logger.info(f"Policy suggestion started")
        print("------------- Error attribution started -------------")
        auto_resume_output, auto_resume_verbose, attribution_output, attribution_verbose, training_started = get_proposed_solution_cat(
            llm, app_data,isolation,attribution,verbose)

        logger.info(auto_resume_output)

        print(auto_resume_output)

    return ErrorAttribution(
        application_errors_full=application_errors_full,
        application_errors_unique=app_data.application_errors_list_unique,
        syslogs_errors_full=[],
        syslogs_errors_unique=[],
        auto_resume=auto_resume_output,
        auto_resume_verbose=auto_resume_verbose,
        attribution = attribution_output,
        attribution_verbose = attribution_verbose
    )

def get_attribution_from_directory(directory_path):
    """
    Process all .txt log files in the given directory to extract application errors and resume policy.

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
    log_files = glob.glob(directory_path+"/log_*.txt")
    log_lines = []
    for file_path in log_files:
        logger.error(f"Processing file: {file_path}")

        # Extract rank from filename
        filename = os.path.basename(file_path)
        rank = filename.split("_")[1].split(".")[0]
        try:
            # Read lines and prepend rank
            with open(file_path, "r") as f:
                lines = f.readlines()

            updated_lines = [f"{rank}: {line}" for line in lines]
            print()

            log_lines.extend(updated_lines)

            logger.error(f"Error extraction started for: {filename}")


        except Exception as e:
            logger.error(f"Failed to process {filename}: {e}")
            output[filename] = f"Error: {str(e)}"

    app_data = return_application_errors(llm, log_lines, cache_dict, "")
    application_errors_full = [error[0] for error in app_data.application_errors_list_full]
    directory = True

    if len(app_data.application_errors_list_full) == 0:
        logger.info(f"Error not found")
        return ErrorAttribution(
        application_errors_full=[],
        application_errors_unique=app_data.application_errors_list_unique,
        syslogs_errors_full=[],
        syslogs_errors_unique=[],
        attribution=""
    )
    else:
        logger.info(f"Policy suggestion started")
        print("------------- Error attribution started -------------")
        solution_cat_proposed, training_started = get_proposed_solution_cat(
            llm, app_data, directory)

        logger.info(solution_cat_proposed)

        print(solution_cat_proposed)

    return ErrorAttribution(
        application_errors_full=application_errors_full,
        application_errors_unique=app_data.application_errors_list_unique,
        syslogs_errors_full=[],
        syslogs_errors_unique=[],
        attribution=solution_cat_proposed,
    )

def get_attribution_from_content_lines(log_lines):
    """Function to return application logs errors and resume policy

    Args:
        log_lines: application logs
        cache_dict: cache dict

    Returns:
        application logs errors and resume policy
    """
    logger.error(f"Job processing started")

    llm = get_llm()

    attribution_output = {}
    attribution_output['attribution'] = {}
    logger.error(f"Error extraction started")

    app_data = return_application_errors(
        llm, log_lines, cache_dict, "")
    application_errors_full = [error[0] for error in app_data.application_errors_list_full]

    if len(app_data.application_errors_list_full) == 0:
        logger.info(f"Error not found")
        return ErrorAttribution(
        application_errors_full=[],
        application_errors_unique=app_data.application_errors_list_unique,
        syslogs_errors_full=[],
        syslogs_errors_unique=[],
        attribution=""
    )
    else:
        logger.info(f"Policy suggestion started")
        print("------------- Error attribution started -------------")
        solution_cat_proposed, training_started = get_proposed_solution_cat(
            llm, app_data)

        logger.info(solution_cat_proposed)

        print(solution_cat_proposed)

    return ErrorAttribution(
        application_errors_full=application_errors_full,
        application_errors_unique=app_data.application_errors_list_unique,
        syslogs_errors_full=[],
        syslogs_errors_unique=[],
        attribution=solution_cat_proposed,
    )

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
    main()