#  Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
#  NVIDIA CORPORATION and its licensors retain all intellectual property
#  and proprietary rights in and to this software, related documentation
#  and any modifications thereto.  Any use, reproduction, disclosure or
#  distribution of this software and related documentation without an express
#  license agreement from NVIDIA CORPORATION is strictly prohibited.
import logging
import os
import re

import pandas as pd
from drain3.drain import Drain
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from logsage.auto_resume_policy.attribution_classes import ApplicationData, LRUCache  # .
from logsage.auto_resume_policy.consts import (
    BATCH_WIDTH,
    CONTEXT_SIZE,
    LLM_ENDPOINT_FAILED,
)
from logsage.auto_resume_policy.prompts import (
    template_app_error_extraction,
    template_app_error_extraction_validation,  # .
    template_app_iteration,
    template_application_crash_check,
    template_application_error_check,
    template_application_finish_check,
)
from logsage.auto_resume_policy.utils import (
    add_spaces_around_punctuation,
    check_finished,
    check_if_iteration,
    compress_application_log,
    convert_hex_to_special_token,
    convert_long_words_to_special_token,
    convert_numbers_to_token,  # .
    create_batches_long,
    get_regex_errors,
    get_templating,
    remove_not_errors,
    replace_quoted_text_with_token,
    return_not_benign,
)

# setup uvicorn logger
logger = logging.getLogger("uvicorn.error")

import requests


def get_llm_batch_answers(text_list, max_retries=5):
    """Sends a list of user messages to the LLM API with retry logic.
    Each text is sent in a separate request.
    """
    url = "https://api.nvcf.nvidia.com"
    bearer_token = os.getenv("NVIDIA_API_KEY")

    headers = {"Authorization": f"Bearer {bearer_token}", "Content-Type": "application/json"}

    results = []

    for text in text_list:
        payload = {
            "model": "nvdev/workload-efficiency/llama-3.1-70b-instruct-deterministic",
            "messages": [{"role": "user", "content": text}],
            "temperature": 0.0,
            "top_p": 1,
            "max_tokens": 50000,
        }

        for attempt in range(1, max_retries + 1):
            try:
                response = requests.post(url, json=payload, headers=headers, timeout=60)
                response.raise_for_status()  # Raise error for bad HTTP codes

                result = response.json()["choices"][0]["message"]["content"]
                results.append(result)
                break  # Successful request; exit retry loop

            except Exception as e:
                if attempt == max_retries:
                    results.append(f"[ERROR] Failed after {max_retries} attempts: {e}")

    return results


def retry_batch_operation(operation, max_retries=5) -> str | list[str]:
    """Helper function to retry batch operations with exponential backoff.

    Args:
        operation: Callable that performs the batch operation
        max_retries: Maximum number of retry attempts

    Returns:
        Result of the operation if successful, empty list if all retries fail
    """
    attempt = 0
    while attempt < max_retries:
        try:
            result = operation()
            return result
        except Exception as e:
            attempt += 1
            logger.error(f"Attempt {attempt} failed: {e}. Retrying...")
            if attempt == max_retries:
                logger.error(LLM_ENDPOINT_FAILED)
                return []


def extract_ranks(lines: list) -> list:
    """Helper function to extract the rank

    Args:
        lines: Log lines

    Returns:
        List of ranks
    """
    numbers = set()
    pattern = re.compile(r"^(?:\[rank)?(\d+)]?:")

    for line in lines:
        match = pattern.match(line)
        if match:
            numbers.add(int(match.group(1)))

    return list(numbers)


def extract_numbers(lines: list) -> list:
    """Helper function to extract the rank

    Args:
        lines: Log lines

    Returns:
        List of ranks
    """
    numbers = set()
    pattern = re.compile(r"^(?:\[rank)?(\d+)]?:")

    for line in lines:
        match = pattern.match(line)
        if match:
            numbers.add(int(match.group(1)) // 8)

    return list(numbers)


def replace_number_with_rank(text: str) -> str:
    """Helper function to replace the rank with node number

    Args:
        text: Log line

    Returns:
        text after replacement
    """
    text = text.strip()
    match = re.match(r"^(\d+):", text)
    if match:
        number = int(match.group(1))
        new_prefix = f"node{number // 8}"
        text = new_prefix
    return text


def get_texts_for_first_unique_cluster(texts: list, cluster_ids: list) -> list:
    """Helper function to return the first lines for clustering

    Args:
        texts: Log lines
        cluster_ids: Cluster_ids

    Returns:
        list of lines by clusters ids
    """
    unique_cluster_ids = set()
    result_texts = []
    cluster_to_text = {}

    for text, cluster_id in zip(texts, cluster_ids, strict=False):
        if cluster_id not in cluster_to_text:
            cluster_to_text[cluster_id] = text
        if cluster_id not in unique_cluster_ids:
            unique_cluster_ids.add(cluster_id)
            result_texts.append(text)

    return result_texts

def create_drain_clusters(
    tm_text: list, tm_text_original: list
) -> tuple[list[str], list[str], list[str], list[str], dict, dict]:
    """Helper function to return to use Drain3 for clustering

    Args:
        tm_text: Log lines
        tm_text_original: Log lines

    Returns:
        Unique log lines, Unique log patterns
    """
    actual = []
    model = Drain()

    clusters = []
    for entry in tm_text:
        cluster, change_type = model.add_log_message(entry)
        actual.append(cluster.get_template())
        clusters.append(cluster.cluster_id)

    tm_text = get_texts_for_first_unique_cluster(tm_text, clusters)#get_longest_texts_per_cluster(tm_text, clusters)

    error_full = tm_text.copy()

    unique_clusters = list(pd.unique(clusters))

    tm_text_cleaned = get_templating(tm_text)
    tm_text_pattern = tm_text_cleaned.copy()

    seen = set()
    new_text_list = []
    new_pattern_list = []

    for text, pattern in zip(tm_text, tm_text_pattern, strict=False):
        if pattern not in seen:
            new_text_list.append(text)
            new_pattern_list.append(pattern)
            seen.add(pattern)

    # Return the filtered lists
    tm_text = new_text_list
    tm_text_pattern = new_pattern_list
    error_full = tm_text.copy()

    tm_text_short = [text[:BATCH_WIDTH] for text in tm_text]
    dict_text_pattern = dict(zip(tm_text_short, tm_text_pattern, strict=False))
    dict_text_pattern_long = dict(zip(tm_text, tm_text_pattern, strict=False))

    cluster_template_dict = {}
    for i in range(len(tm_text_cleaned)):
        cluster_template_dict[unique_clusters[i]] = tm_text_cleaned[i]

    tm_text_pattern_original = []
    for i in range(len(tm_text_original)):
        tm_text_pattern_original.append(cluster_template_dict[clusters[i]])

    return tm_text, tm_text_pattern, tm_text_pattern_original, error_full, dict_text_pattern, dict_text_pattern_long


def create_drain_clusters_syslogs(
    tm_text: list, tm_text_original: list, syslogs_hostnames: list, syslogs_timestamp: list
) -> tuple[list[str], list[str], list[str], list[str], dict, dict]:
    """Helper function to return to use Drain3 for clustering

    Args:
        tm_text: Log lines
        tm_text_original: Log lines

    Returns:
        Unique log lines, Unique log patterns
    """
    actual = []
    model = Drain()

    clusters = []
    for entry in tm_text:
        cluster, change_type = model.add_log_message(entry)
        actual.append(cluster.get_template())
        clusters.append(cluster.cluster_id)

    tm_text = get_texts_for_first_unique_cluster(tm_text, clusters)

    error_full = tm_text.copy()

    unique_clusters = list(pd.unique(clusters))

    tm_text_cleaned = get_templating(tm_text)
    tm_text_pattern = tm_text_cleaned.copy()
    tm_text_short = [text[:BATCH_WIDTH] for text in tm_text]
    dict_text_pattern = dict(zip(tm_text_short, tm_text_pattern, strict=False))
    dict_text_pattern_long = dict(zip(tm_text, tm_text_pattern, strict=False))

    cluster_template_dict = {}
    for i in range(len(tm_text_cleaned)):
        cluster_template_dict[unique_clusters[i]] = tm_text_cleaned[i]

    tm_text_pattern_original = []
    for i in range(len(tm_text_original)):
        tm_text_pattern_original.append(cluster_template_dict[clusters[i]])

    return tm_text, tm_text_pattern, tm_text_pattern_original, error_full, dict_text_pattern, dict_text_pattern_long


def return_relevant_lines(errors_list: list, stacktrace_lines: list) -> list:
    """Helper function to return the relevant stacktraces

    Args:
        errors_list: List errors
        stacktrace_lines: Log lines

    Returns:
        Stacktraces lines
    """
    pattern = re.compile(r"^\d+: .+")
    return [
        line
        for line in stacktrace_lines
        if pattern.match(line) and extract_ranks([line])[0] in extract_ranks(errors_list)
    ]


def return_stacktrace(unified_errors_list: list, last_iteration_i: int, tm_text_original: list) -> dict:
    """Helper function to return the stacktraces

    Args:
        unified_errors_list: List (log, pattern, i)
        tm_text_original: Log lines

    Returns:
        Dict of stacktraces
    """
    errors_patterns_raw = {}
    errors_nodes = {}
    errors_nodes_location = {}
    for error in unified_errors_list:
        if error[1] in errors_nodes:
            errors_nodes[error[1]].append(error[0])
        else:
            errors_nodes[error[1]] = [error[0]]
        if error[1] not in errors_nodes_location:
            errors_nodes_location[error[1]] = error[2]
    errors_nodes_amount = {}
    for error in errors_nodes:
        errors_nodes_amount[error] = extract_numbers(errors_nodes[error])
    traceback_dict = {}
    for error in errors_nodes_amount:
        if len(errors_nodes_amount[error]) > 0 and len(errors_nodes_amount[error]) < 4:
            traceback_dict[error] = return_relevant_lines(
                errors_nodes[error], tm_text_original[errors_nodes_location[error] - 20 : errors_nodes_location[error]]
            )
    error_patterns_after_iteration = []
    if last_iteration_i != -1:
        for error in unified_errors_list:
            if error[2] > last_iteration_i:
                error_patterns_after_iteration.append((error[0], error[1], error[2]))
    else:
        for error in unified_errors_list:
            error_patterns_after_iteration.append((error[0], error[1], error[2]))
    if len(pd.unique([error[1] for error in error_patterns_after_iteration])) == 1:
        traceback_dict[error_patterns_after_iteration[0][1]] = return_relevant_lines(
            [error[0] for error in error_patterns_after_iteration],
            tm_text_original[error_patterns_after_iteration[0][2] - 20 : error_patterns_after_iteration[0][2]],
        )

    return traceback_dict


def add_rank_in_beginning(tm_text: list) -> list:
    """Helper function to add rank in the beginning of the line

    Args:
        tm_text: Log lines

    Returns:
        Log lines with rank in the beginning
    """
    new_lines = []
    for line in tm_text:
        match = re.match(r"\[rank(\d+)\]:(.*)", line)
        if match:
            rank_num = match.group(1)
            rest_of_line = match.group(0)  # full matched line
            new_line = f"{rank_num}: {rest_of_line}"
            new_lines.append(new_line)
        else:
            new_lines.append(line)
    return new_lines


def return_application_errors(
    llm: ChatNVIDIA, tm_text: list, cache_dict: LRUCache, error_llm: bool = False
) -> ApplicationData:
    """Function returns application errors

    Args:
        tm_text: Log lines
        cache_dict: cache

    Returns:
        Errors log lines with dict of stacktraces
    """
    tm_text = [text.rstrip("\n") for text in tm_text]
    tm_text = [text.strip() for text in tm_text]

    tm_text = add_rank_in_beginning(tm_text)

    tm_text = [
        line
        for line in tm_text
        if line.replace(" ", "").strip()
        and not re.fullmatch(r"\d+:", line.replace(" ", "").strip())
        and not re.fullmatch(r"[^\w\s]+", line.replace(" ", "").strip())
        and not re.fullmatch(r"\d+:[^\w\s]+", line.replace(" ", "").strip())
    ]

    tm_text = [
        line
        for line in tm_text
        if "INFO:nvidia_resiliency_ext" not in line
        and "WARNING:nvidia_resiliency_ext" not in line
        and "[INFO] [ft_launcher" not in line
        and "[WARNING] [ft_launcher" not in line
    ]

    # If iteration started - remove all the logs before
    tm_text_iteration = []
    iteration_flag = False
    for i, text in enumerate(tm_text):
        tm_text_iteration.append(text)
        if check_if_iteration(text):
            if iteration_flag == False:
                tm_text_iteration = [text]
                iteration_flag = True

    tm_text = tm_text_iteration
    tm_text_original = tm_text.copy()

    # Create templates to "unique" logs
    tm_text, tm_text_pattern, tm_text_pattern_original, error_full, dict_text_pattern, dict_text_pattern_long = (
        create_drain_clusters(tm_text, tm_text_original)
    )

    tm_text_iteration_check = [tm_text[i] for i in range(len(tm_text)) if "<NUMBER> / <NUMBER>" in tm_text_pattern[i]]
    tm_text_iteration_pattern_check = [tm_text_pattern[i] for i in range(len(tm_text_pattern)) if
                                       "<NUMBER> / <NUMBER>" in tm_text_pattern[i]]
    tm_text_iteration_pattern_check = [tm_text_iteration_pattern_check[i] for i in
                                       range(len(tm_text_iteration_pattern_check)) if
                                       check_if_iteration(tm_text_iteration_check[i]) == False]
    tm_text_iteration_check = [tm_text_iteration_check[i] for i in range(len(tm_text_iteration_check)) if check_if_iteration(tm_text_iteration_check[i])==False]

    prompt_iteration = ChatPromptTemplate.from_template(template_app_iteration)

    application_llm_iteration = {"question": RunnablePassthrough()} | prompt_iteration | llm | StrOutputParser()

    # First error extraction
    iteration_answer_list = retry_batch_operation(lambda: application_llm_iteration.batch(tm_text_iteration_check))

    tm_text_iteration_pattern = []
    for i, iteration_answer in enumerate(iteration_answer_list):
        if iteration_answer == 'yes':
            tm_text_iteration_pattern.append(tm_text_iteration_pattern_check[i])

    if iteration_flag == False and len(tm_text_iteration_pattern)>0:
        flag_iteration = False
        for i, line_pattern in enumerate(tm_text_pattern_original):
            if line_pattern in tm_text_iteration_pattern and flag_iteration == False:
                tm_text_iteration = [tm_text_original[i]]
                tm_text_iteration_pattern = [line_pattern]
                flag_iteration = True
                continue
            if flag_iteration == True:
                tm_text_iteration.append(tm_text_original[i])
                tm_text_iteration_pattern.append(line_pattern)

        # Keep track of seen patterns
        seen = set()
        new_text_list = []
        new_pattern_list = []

        for text, pattern in zip(tm_text_iteration, tm_text_iteration_pattern, strict=False):
            if pattern not in seen:
                new_text_list.append(text)
                new_pattern_list.append(pattern)
                seen.add(pattern)

        # Return the filtered lists
        tm_text = new_text_list
        tm_text_pattern = new_pattern_list
        error_full = tm_text.copy()

        tm_text_short = [text[:BATCH_WIDTH] for text in tm_text]
        dict_text_pattern = dict(zip(tm_text_short, tm_text_pattern, strict=False))
        dict_text_pattern_long = dict(zip(tm_text, tm_text_pattern, strict=False))


    logger.info(f"Number of unique lines {len(tm_text)}")
    logger.info(f"Number of lines in cache {cache_dict.length()}")

    # Find errors based regex
    tm_text_benign_error = remove_not_errors(tm_text)

    errors_list_regex = get_regex_errors(tm_text_benign_error)

    tm_text_template_remain = [
        tm_text_pattern[i]
        for i in range(len(tm_text_pattern))
        if tm_text[i] not in errors_list_regex and tm_text[i] in tm_text_benign_error
    ]

    tm_text_remain = [
        tm_text[i]
        for i in range(len(tm_text))
        if tm_text[i] not in errors_list_regex and tm_text[i] in tm_text_benign_error
    ]

    error_list_cache = []
    error_list_cache_raw = []
    benign_list_cache = []

    # Find errors based cache
    for i, text_pattern in enumerate(tm_text_template_remain):
        if cache_dict.get(text_pattern) != -1 and cache_dict.get(text_pattern) == "yes":
            error_list_cache.append(text_pattern)
            error_list_cache_raw.append(tm_text_remain[i])
        elif cache_dict.get(text_pattern) != -1 and cache_dict.get(text_pattern) == "no":
            benign_list_cache.append(text_pattern)

    # Unknown logs - check by LLM
    tm_text_llm_pattern = [
        tm_text_template_remain[i]
        for i in range(len(tm_text_template_remain))
        if tm_text_template_remain[i] not in error_list_cache and tm_text_template_remain[i] not in benign_list_cache
    ]
    tm_text_llm = [
        tm_text_remain[i]
        for i in range(len(tm_text_remain))
        if tm_text_template_remain[i] not in error_list_cache and tm_text_template_remain[i] not in benign_list_cache
    ]

    error_list_batch = []
    batch_list = []

    # Create batches for errors extraction based LLM
    if len(tm_text_llm) > 0 and error_llm == True:
        batch_list, batch_list_pattern, batch_list_long = create_batches_long(
            tm_text_llm, tm_text_llm_pattern, max_batch_length=BATCH_WIDTH
        )

        prompt = ChatPromptTemplate.from_template(template_app_error_extraction)

        application_llm_error_extraction = {"question": RunnablePassthrough()} | prompt | llm | StrOutputParser()

        # First error extraction
        batch_answer = retry_batch_operation(lambda: application_llm_error_extraction.batch(batch_list))
        # batch_answer = get_llm_batch_answers(batch_list)
        if len(batch_list) != 0 and len(batch_answer) == 0:
            logger.error(LLM_ENDPOINT_FAILED)

        # Continue just with batches with errors
        errors_list = []
        errors_list_long = []
        batch_answer_tmp = []
        for i, answer in enumerate(batch_answer):
            if "yes" in answer.lower():
                batch_answer_tmp.append(batch_list[i])
                batch_errors = [line for line in batch_list[i].split("\n") if line.strip()]
                errors_list.extend(batch_errors)
                errors_list_long.extend([line for line in batch_list_long[i].split("\n") if line.strip()])
            else:
                batch_benign_pattern = [line for line in batch_list_pattern[i].split("\n") if line.strip()]
                for benign_pattern in batch_benign_pattern:
                    cache_dict.put(benign_pattern, "no")

        errors_list = [error for error in errors_list if len(error) > 3]

        # Error extraction based LLM
        prompt = ChatPromptTemplate.from_template(template_app_error_extraction_validation)
        application_llm_error_extraction_validation = (
            {"question": RunnablePassthrough()} | prompt | llm | StrOutputParser()
        )

        # Validate errors
        batch_answer = retry_batch_operation(lambda: application_llm_error_extraction_validation.batch(errors_list))
        if len(errors_list) != 0 and len(batch_answer) == 0:
            logger.error(LLM_ENDPOINT_FAILED)

        error_list_batch = [errors_list[i] for i in range(len(errors_list)) if "yes" in batch_answer[i].lower()]
        benign_list_pattern_cache = [
            dict_text_pattern[errors_list[i]] for i in range(len(errors_list)) if "no" in batch_answer[i].lower()
        ]

        errors_list_pattern_cache = [
            dict_text_pattern[errors_list[i]] for i in range(len(errors_list)) if "yes" in batch_answer[i].lower()
        ]

        for error_pattern in errors_list_pattern_cache:
            cache_dict.put(error_pattern, "yes")

        for benign_pattern in benign_list_pattern_cache:
            cache_dict.put(benign_pattern, "no")

    # Errors from regex, cache and LLM
    errors_list = [
        error_full[i]
        for i in range(len(error_full))
        if error_full[i] in error_list_batch
        or error_full[i] in errors_list_regex
        or error_full[i] in error_list_cache_raw
    ]

    errors_list_unique = errors_list.copy()

    slurmstepd_errors = [
        error for error in errors_list_unique if "slurmstepd: error: pyxis:" in error or "DUE TO NODE FAILURE" in error
    ]

    if len(errors_list_unique) == 0:
        logger.info("No errors found in any batch")
        return ApplicationData(
            application_errors_list_full=[],
            application_errors_list_unique=[],
            tm_text_unique=tm_text,
            finished="no errors",
            application_errors_list_iteration=[],
            traceback_dict=[],
            training_started="no",
        )
    errors_list_pattern = [dict_text_pattern_long[errors_list_unique[i]] for i in range(len(errors_list_unique))]

    # Extract all the errors - not just unique
    unified_errors_list = []
    for l in range(len(tm_text_pattern_original)):
        if tm_text_pattern_original[l] in errors_list_pattern and return_not_benign(tm_text_original[l]):
            unified_errors_list.append((tm_text_original[l], tm_text_pattern_original[l], l))

    finished = "no"

    # Analyze the logs based slurm logs
    unified_errors_list_temp = []
    for error in unified_errors_list:
        if "slurmstepd" in error[0]:
            if "CANCELLED AT" in error[0] and "DUE TO NODE FAILURE" not in error[0]:
                if len(slurmstepd_errors) > 0:
                    continue
                break
            unified_errors_list_temp.append(error)
        unified_errors_list_temp.append(error)
    unified_errors_list = unified_errors_list_temp

    error_flag = check_real_error(llm, unified_errors_list)

    app_log_full = "\n\n".join(tm_text)
    finished = check_finished(app_log_full)

    # Add all the logs that are an indication for iteration
    unified_errors_iteration = unified_errors_list.copy()
    training_started = "JOB NOT STARTED"
    last_iteration_i = -1
    for i, text in enumerate(tm_text_original):
        if check_if_iteration(text) or tm_text_pattern_original[i] in tm_text_iteration_pattern:
            training_started = "JOB STARTED"
            pattern = replace_quoted_text_with_token(text)
            pattern = add_spaces_around_punctuation(pattern)
            pattern = convert_hex_to_special_token(pattern)
            pattern = convert_long_words_to_special_token(pattern)
            pattern = convert_numbers_to_token(pattern)
            unified_errors_iteration.append((text, pattern, i))
            last_iteration_i = i

    # if training_started == 'JOB NOT STARTED':
    #    crash_flag = check_crash(llm, "\n".join(tm_text_original)[-CONTEXT_SIZE:])
    #    logger.info("Job crashed: " + crash_flag)

    logger.info("Job status: " + training_started)

    unified_errors_list = sorted(unified_errors_list, key=lambda x: x[2])
    unified_errors_iteration = sorted(unified_errors_iteration, key=lambda x: x[2])

    # Add traceback
    traceback_dict = return_stacktrace(unified_errors_list, last_iteration_i, tm_text_original)

    logger.info("Error extraction ended")

    if (
        "yes" not in finished and "yes" in error_flag
    ):  # and len(errors_list_regex)>0 and all("DUE TO TIME LIMIT" in line or ("CANCELLED AT" in line and 'DUE TO NODE FAILURE' not in line) for line in errors_list_regex)==False:
        return ApplicationData(
            application_errors_list_full=unified_errors_list,
            application_errors_list_unique=errors_list_unique,
            tm_text_unique=tm_text,
            finished=finished,
            application_errors_list_iteration=unified_errors_iteration,
            traceback_dict=traceback_dict,
            training_started=training_started,
        )
    return ApplicationData(
        application_errors_list_full=[],
        application_errors_list_unique=errors_list_unique,
        tm_text_unique=tm_text,
        finished=finished,
        application_errors_list_iteration=unified_errors_iteration,
        traceback_dict=traceback_dict,
        training_started=training_started,
    )


def return_application_errors_directory(
    llm: ChatNVIDIA, tm_texts: list, cache_dict: LRUCache, error_llm=False, directory=False
) -> ApplicationData:
    """Function returns application errors

    Args:
        tm_text: Log lines
        cache_dict: cache

    Returns:
        Errors log lines with dict of stacktraces
    """
    tm_text = [item for sublist in tm_texts for item in sublist]

    tm_text = [text.rstrip("\n") for text in tm_text]
    tm_text = [text.strip() for text in tm_text]

    tm_text = add_rank_in_beginning(tm_text)

    tm_text = [
        line
        for line in tm_text
        if line.replace(" ", "").strip()
        and not re.fullmatch(r"\d+:", line.replace(" ", "").strip())
        and not re.fullmatch(r"[^\w\s]+", line.replace(" ", "").strip())
        and not re.fullmatch(r"\d+:[^\w\s]+", line.replace(" ", "").strip())
    ]

    tm_text = [
        line
        for line in tm_text
        if "INFO:nvidia_resiliency_ext" not in line
        and "WARNING:nvidia_resiliency_ext" not in line
        and "[INFO] [ft_launcher" not in line
        and "[WARNING] [ft_launcher" not in line
    ]

    # If iteration started - remove all the logs before
    tm_text_iteration = []
    iteration_flag = False
    for i, text in enumerate(tm_text):
        tm_text_iteration.append(text)
        if check_if_iteration(text):
            if iteration_flag == False:
                tm_text_iteration = [text]
                iteration_flag = True

    tm_text = tm_text_iteration
    tm_text_original = tm_text.copy()

    # Create templates to "unique" logs
    tm_text, tm_text_pattern, tm_text_pattern_original, error_full, dict_text_pattern, dict_text_pattern_long = (
        create_drain_clusters(tm_text, tm_text_original)
    )

    logger.info(f"Number of unique lines {len(tm_text)}")
    logger.info(f"Number of lines in cache {cache_dict.length()}")

    # Find errors based regex
    tm_text_benign_error = remove_not_errors(tm_text)

    errors_list_regex = get_regex_errors(tm_text_benign_error)

    tm_text_template_remain = [
        tm_text_pattern[i]
        for i in range(len(tm_text_pattern))
        if tm_text[i] not in errors_list_regex and tm_text[i] in tm_text_benign_error
    ]

    tm_text_remain = [
        tm_text[i]
        for i in range(len(tm_text))
        if tm_text[i] not in errors_list_regex and tm_text[i] in tm_text_benign_error
    ]

    error_list_cache = []
    error_list_cache_raw = []
    benign_list_cache = []

    # Find errors based cache
    for i, text_pattern in enumerate(tm_text_template_remain):
        if cache_dict.get(text_pattern) != -1 and cache_dict.get(text_pattern) == "yes":
            error_list_cache.append(text_pattern)
            error_list_cache_raw.append(tm_text_remain[i])
        elif cache_dict.get(text_pattern) != -1 and cache_dict.get(text_pattern) == "no":
            benign_list_cache.append(text_pattern)

    # Unknown logs - check by LLM
    tm_text_llm_pattern = [
        tm_text_template_remain[i]
        for i in range(len(tm_text_template_remain))
        if tm_text_template_remain[i] not in error_list_cache and tm_text_template_remain[i] not in benign_list_cache
    ]
    tm_text_llm = [
        tm_text_remain[i]
        for i in range(len(tm_text_remain))
        if tm_text_template_remain[i] not in error_list_cache and tm_text_template_remain[i] not in benign_list_cache
    ]

    error_list_batch = []
    batch_list = []

    # Create batches for errors extraction based LLM
    if len(tm_text_llm) > 0 and error_llm == True:
        batch_list, batch_list_pattern, batch_list_long = create_batches_long(
            tm_text_llm, tm_text_llm_pattern, max_batch_length=BATCH_WIDTH
        )

        prompt = ChatPromptTemplate.from_template(template_app_error_extraction)

        application_llm_error_extraction = {"question": RunnablePassthrough()} | prompt | llm | StrOutputParser()

        # First error extraction
        batch_answer = retry_batch_operation(lambda: application_llm_error_extraction.batch(batch_list))
        # batch_answer = get_llm_batch_answers(batch_list)
        if len(batch_list) != 0 and len(batch_answer) == 0:
            logger.error(LLM_ENDPOINT_FAILED)

        # Continue just with batches with errors
        errors_list = []
        errors_list_long = []
        batch_answer_tmp = []
        for i, answer in enumerate(batch_answer):
            if "yes" in answer.lower():
                batch_answer_tmp.append(batch_list[i])
                batch_errors = [line for line in batch_list[i].split("\n") if line.strip()]
                errors_list.extend(batch_errors)
                errors_list_long.extend([line for line in batch_list_long[i].split("\n") if line.strip()])
            else:
                batch_benign_pattern = [line for line in batch_list_pattern[i].split("\n") if line.strip()]
                for benign_pattern in batch_benign_pattern:
                    cache_dict.put(benign_pattern, "no")

        errors_list = [error for error in errors_list if len(error) > 3]

        # Error extraction based LLM
        prompt = ChatPromptTemplate.from_template(template_app_error_extraction_validation)
        application_llm_error_extraction_validation = (
            {"question": RunnablePassthrough()} | prompt | llm | StrOutputParser()
        )

        # Validate errors
        batch_answer = retry_batch_operation(lambda: application_llm_error_extraction_validation.batch(errors_list))
        if len(errors_list) != 0 and len(batch_answer) == 0:
            logger.error(LLM_ENDPOINT_FAILED)

        error_list_batch = [errors_list[i] for i in range(len(errors_list)) if "yes" in batch_answer[i].lower()]
        benign_list_pattern_cache = [
            dict_text_pattern[errors_list[i]] for i in range(len(errors_list)) if "no" in batch_answer[i].lower()
        ]

        errors_list_pattern_cache = [
            dict_text_pattern[errors_list[i]] for i in range(len(errors_list)) if "yes" in batch_answer[i].lower()
        ]

        for error_pattern in errors_list_pattern_cache:
            cache_dict.put(error_pattern, "yes")

        for benign_pattern in benign_list_pattern_cache:
            cache_dict.put(benign_pattern, "no")

    # Errors from regex, cache and LLM
    errors_list = [
        error_full[i]
        for i in range(len(error_full))
        if error_full[i] in error_list_batch
        or error_full[i] in errors_list_regex
        or error_full[i] in error_list_cache_raw
    ]

    errors_list_unique = errors_list.copy()

    slurmstepd_errors = [
        error for error in errors_list_unique if "slurmstepd: error: pyxis:" in error or "DUE TO NODE FAILURE" in error
    ]

    if len(errors_list_unique) == 0:
        logger.info("No errors found in any batch")
        return ApplicationData(
            application_errors_list_full=[],
            application_errors_list_unique=[],
            tm_text_unique=tm_text,
            finished="no errors",
            application_errors_list_iteration=[],
            traceback_dict=[],
            training_started="no",
        )
    errors_list_pattern = [dict_text_pattern_long[errors_list_unique[i]] for i in range(len(errors_list_unique))]

    # Extract all the errors - not just unique
    unified_errors_list = []
    for l in range(len(tm_text_pattern_original)):
        if tm_text_pattern_original[l] in errors_list_pattern and return_not_benign(tm_text_original[l]):
            unified_errors_list.append((tm_text_original[l], tm_text_pattern_original[l], l))

    finished = "no"

    # Analyze the logs based slurm logs
    unified_errors_list_temp = []
    for error in unified_errors_list:
        if "slurmstepd" in error[0]:
            if "CANCELLED AT" in error[0] and "DUE TO NODE FAILURE" not in error[0]:
                if len(slurmstepd_errors) > 0:
                    continue
                break
            unified_errors_list_temp.append(error)
        unified_errors_list_temp.append(error)
    unified_errors_list = unified_errors_list_temp

    error_flag = check_real_error(llm, unified_errors_list)

    app_log_full = "\n\n".join(tm_text)
    finished = check_finished(app_log_full)

    # Add all the logs that are an indication for iteration
    unified_errors_iteration = unified_errors_list.copy()
    training_started = "JOB NOT STARTED"
    last_iteration_i = -1
    for i, text in enumerate(tm_text_original):
        if check_if_iteration(text):
            training_started = "JOB STARTED"
            pattern = replace_quoted_text_with_token(text)
            pattern = add_spaces_around_punctuation(pattern)
            pattern = convert_hex_to_special_token(pattern)
            pattern = convert_long_words_to_special_token(pattern)
            pattern = convert_numbers_to_token(pattern)
            unified_errors_iteration.append((text, pattern, i))
            last_iteration_i = i

    # if training_started == 'JOB NOT STARTED':
    #    crash_flag = check_crash(llm, "\n".join(tm_text_original)[-CONTEXT_SIZE:])
    #    logger.info("Job crashed: " + crash_flag)

    finished_llm = check_finish(llm, "\n".join(tm_text_original)[-CONTEXT_SIZE:])

    logger.info("Job status: " + training_started)

    unified_errors_list = sorted(unified_errors_list, key=lambda x: x[2])
    unified_errors_iteration = sorted(unified_errors_iteration, key=lambda x: x[2])

    # Add traceback
    traceback_dict = return_stacktrace(unified_errors_list, last_iteration_i, tm_text_original)

    logger.info("Error extraction ended")

    if "yes" not in finished and "yes" in error_flag:
        return ApplicationData(
            application_errors_list_full=unified_errors_list,
            application_errors_list_unique=errors_list_unique,
            tm_text_unique=tm_text,
            finished=finished,
            application_errors_list_iteration=unified_errors_iteration,
            traceback_dict=traceback_dict,
            training_started=training_started,
        )
    return ApplicationData(
        application_errors_list_full=[],
        application_errors_list_unique=errors_list_unique,
        tm_text_unique=tm_text,
        finished=finished,
        application_errors_list_iteration=unified_errors_iteration,
        traceback_dict=traceback_dict,
        training_started=training_started,
    )


def check_real_error(llm: ChatNVIDIA, application_errors_list_full_purified: list) -> str:
    """Function uses LLM to decide if the errors are real errors

    Args:
        application_errors_list_full_purified: List (log, pattern, i)

    Returns:
        'Yes', or 'No'
    """
    application_log = compress_application_log(application_errors_list_full_purified)
    application_errors_log = application_log.replace("{", "[").replace("}", "]")

    template_application_error = (
        template_application_error_check
        + f"""
                    These are the log line:
                    "
                    {application_errors_log}
                    "
                    """
    )
    prompt_application = PromptTemplate.from_template(template_application_error)

    application_app = (
        {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
        | prompt_application
        | llm
        | StrOutputParser()
    )
    result_app_error = application_app.invoke(template_application_error)

    return result_app_error


def check_crash(llm: ChatNVIDIA, application_log: str) -> str:
    """Function uses LLM to decide if the errors are real errors

    Args:
        application_errors_list_full_purified: List (log, pattern, i)

    Returns:
        'Yes', or 'No'
    """
    application_errors_log = application_log.replace("{", "[").replace("}", "]")

    template_application_error = (
        template_application_crash_check
        + f"""
                    These are the log lines:
                    "
                    {application_errors_log}
                    "
                    """
    )
    prompt_application = PromptTemplate.from_template(template_application_error)

    application_app = (
        {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
        | prompt_application
        | llm
        | StrOutputParser()
    )
    result_app_error = application_app.invoke(template_application_error)

    return result_app_error

def check_finish(llm: ChatNVIDIA, application_log: str) -> str:
    """Function uses LLM to decide if the errors are real errors

    Args:
        application_errors_list_full_purified: List (log, pattern, i)

    Returns:
        'Yes', or 'No'
    """
    application_errors_log = application_log.replace("{", "[").replace("}", "]")

    template_application_error = (
        template_application_finish_check
        + f"""
                    These are the log lines:
                    "
                    {application_errors_log}
                    "
                    """
    )
    prompt_application = PromptTemplate.from_template(template_application_error)

    application_app = (
        {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
        | prompt_application
        | llm
        | StrOutputParser()
    )
    result_app_error = application_app.invoke(template_application_error)

    return result_app_error
