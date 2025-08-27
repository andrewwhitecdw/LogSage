#  Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
#  NVIDIA CORPORATION and its licensors retain all intellectual property
#  and proprietary rights in and to this software, related documentation
#  and any modifications thereto.  Any use, reproduction, disclosure or
#  distribution of this software and related documentation without an express
#  license agreement from NVIDIA CORPORATION is strictly prohibited.

import logging, re, time, os

from collections import defaultdict
from typing import Optional, Union, List

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from sympy.printing.numpy import const

from .attribution_classes import ApplicationData #.
from .consts import LLM_ENDPOINT_FAILED, CONTEXT_SIZE, HARDWARE_THR, \
    POLICIES #.
from .prompts import template_hardware_category_prompt, \
    suggest_not_restart_not_started, suggest_not_restart_started, suggest_restart_not_started, suggest_restart_started, \
    template_policy_instructions_training_started, template_policy_instructions_training_started_cut, \
    template_policy_instructions_training_not_started, template_policy_instructions_output_format, \
    template_app_error_cat, template_port_error, template_connection_issue, template_compute_networking_prompt, \
    cordon_node_global_template_num, cordon_node_global_template_notnum, cordon_node_global_1o1_template_num, \
    cordon_node_global_1o1_template_notnum, proposed_solution_text, template_app_memory_resource_exhaustion #.
from .utils import return_started_or_not_text, compress_application_log, \
    prepare_log_for_llm, compress_application_log_ordered_cut, sanitize_log_text, get_hardware_regex_errors, \
    add_spaces_around_punctuation, convert_hex_to_special_token, convert_long_words_to_special_token, \
    convert_numbers_to_token, compress_application_log_2, check_less_three, node_to_rank, \
    compress_application_log_ordered_user_rec, get_not_hardware_regex_errors, check_if_iteration #.

# setup uvicorn logger
logger = logging.getLogger("uvicorn.error")

def check_end_iteration(application_log):
    application_log_lines = application_log.split("\n")
    # Check if all lines return True
    all_iteration = all(check_if_iteration(line) for line in application_log_lines)
    return all_iteration

def parse_text_to_dict(text: str) -> dict:
    """
    Parses a formatted text into a dictionary.

    Args:
        text (str): The input text containing key-value pairs.

    Returns:
        dict: Parsed dictionary with categories as keys and their corresponding values.
    """
    pattern = r"'(.*?)':\s*(\d+)"  # Regex pattern to extract key-value pairs
    parsed_dict = {match[0]: int(match[1]) for match in re.findall(pattern, text)}
    return parsed_dict

def get_first_strings(tuples_list: list) -> tuple[list, list]:
    """Helper function returns error lines and patterns

    Args:
        tuples_list: List (log, pattern, i)

    Returns:
        2 lists: errors, patterns
    """
    unique_templates = {}

    for string, template, i in tuples_list:
        if template not in unique_templates:
            unique_templates[template] = string  # Store first occurrence

    return list(unique_templates.values()), list(unique_templates.keys())

def retry_operation(operation, max_retries = 5) -> Union[str, List[str]]:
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
                return LLM_ENDPOINT_FAILED

def retry_operation_sleep(operation, max_retries = 5) -> Union[str, List[str]]:
    """Helper function to retry batch operations with exponential backoff.

    Args:
        operation: Callable that performs the batch operation
        max_retries: Maximum number of retry attempts

    Returns:
        Result of the operation if successful, empty list if all retries fail
    """
    attempt = 0
    sleep = 1
    while attempt < max_retries:
        result = operation()
        if result == LLM_ENDPOINT_FAILED:
            attempt += 1
            logger.warn(f"Sleeping {sleep}...")
            time.sleep(sleep)
            if attempt == max_retries:
                logger.error(LLM_ENDPOINT_FAILED)
                return LLM_ENDPOINT_FAILED
        else:
            return result

def get_proposed_solution_cat(llm: ChatNVIDIA, app_data: ApplicationData, isolation:bool = False,attribution:bool = True,verbose:bool = True, directory: bool = False) -> str:

    """Function return category of the errors

    Args:
        app_data: ApplicationData:
            application_errors_list_full_purified: List (log, pattern, i)
            application_errors_list_iteration: List (log, pattern, i), with iteration signatures
            traceback_dict: Dict of stacktraces
            training_started: Training status

    Returns:
        job resume-policy and cordon ambiguous nodes
    """
    logger.info(f"Errors categorization started")

    # Create text for training started or not for LLM
    training_started_text = return_started_or_not_text(app_data.training_started)


    # Create application log based on errors
    application_log = compress_application_log(app_data.application_errors_list_full)
    application_log = prepare_log_for_llm(application_log, max_length=CONTEXT_SIZE // 2)

    template_hardware_category = template_hardware_category_prompt+f"""
    These are the application errors: {application_log}

    Additional information: {training_started_text}, take it in consideration when suggesting category.

    """

    prompt_sol = PromptTemplate.from_template(template_hardware_category)

    app_sol_chain = (
            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
            | prompt_sol
            | llm
            | StrOutputParser()
    )

    # Categorize the errors based LLM
    result_sol = retry_operation(
        lambda: app_sol_chain.invoke(template_hardware_category)
    )

    if result_sol == LLM_ENDPOINT_FAILED:
        result_dict = {}
    else:
        result_dict = parse_text_to_dict(result_sol)

    hardware_score = 0
    numerical_instability_score = 0

    if result_dict:
        hardware_score = result_dict.get('HARDWARE', 0)
        numerical_instability_score = result_dict.get('NUMERICAL INSTABILITY', 0)

    if 'HARDWARE' in result_dict and (hardware_score >= HARDWARE_THR or (hardware_score + numerical_instability_score >= HARDWARE_THR and hardware_score >= 20)) or result_sol == LLM_ENDPOINT_FAILED:

        # identify the faulty node
        uniques, patterns = get_first_strings(app_data.application_errors_list_full)
        # Find cordon nodes
        if isolation == True:
            result_sol = get_cordon_nodes(llm, app_data, uniques, patterns, attribution, verbose, directory), app_data.training_started
            attribution_output = ""
            if 'TEMPORAL ISOLATION' in result_sol[0]:
                if attribution == True:
                    attribution_output = 'Hardware'

            if isinstance(result_sol[0], tuple):
                auto_resume_output = result_sol[0][0]
                auto_resume_explanation = result_sol[0][1]
            else:
                auto_resume_output = result_sol[0].split("\n")[0]
                auto_resume_explanation = result_sol[0].split("\n")[1]

            if verbose == True:
                result_sol = auto_resume_output, auto_resume_explanation, attribution_output, "", result_sol[1] #(result_sol[0][0], *result_sol[1:])
            else:
                result_sol = auto_resume_output, "", attribution_output, "", \
                result_sol[1]
        else:
                result_sol = ('RESTART IMMEDIATE','', 'Hardware', '', app_data.training_started)

    else:
        # Provide resume policy
        result_sol = get_proposed_solution_policies(llm, POLICIES, app_data, attribution, verbose, directory)

    logger.info(f"Errors categorization ended")
    return result_sol

def check_restart_or_stop(log_text: str) -> str:
    """Helper function to extract if the recommendation is stop ir restart immediate

    Args:
        log_text: Text of log

    Returns:
        'RESTART IMMEDIATE' and 'STOP - DONT RESTART IMMEDIATE'
    """
    # Extract values using regex
    restart_match = re.search(r"'RESTART THE JOB IMMEDIATELY':\s*(\d+)", log_text)
    stop_match = re.search(r"'NOT RESTART THE JOB IMMEDIATELY':\s*(\d+)", log_text)

    # Get values (default to None if not found)
    restart_value = int(restart_match.group(1)) if restart_match else None
    stop_value = int(stop_match.group(1)) if stop_match else None

    if restart_value is not None and stop_value is not None:
        bigger = "RESTART IMMEDIATE" if restart_value > stop_value else "STOP - DONT RESTART IMMEDIATE"
        return bigger
    else:
        return "RESTART IMMEDIATE"


def get_proposed_solution_policies(llm: ChatNVIDIA, policies: list, app_data: ApplicationData, attribution: bool = True, verbose: bool = True, directory: bool = False) -> tuple[str, str, str]:
    """Function to recommend resume policy

    Args:
        policies: Policies
        training_started: Status training
        application_errors_list_iteration: List (log, pattern, i), with iteration signatures
        traceback_dict: Dict stacktraces

    Returns:
        'RESTART IMMEDIATE' and 'STOP - DONT RESTART IMMEDIATE'
    """
    logger.info(f"Policy suggestion started")

    # Create the log based errors, iterations and stacktraces to LLM context size
    if directory == False:
        application_log, flag_remove = compress_application_log_not_ordered_cut(app_data.application_errors_list_iteration, app_data.traceback_dict.copy(), app_data.training_started, CONTEXT_SIZE)
    else:
        application_log, flag_remove = compress_application_log_not_ordered_cut(app_data.application_errors_list_iteration,
                                                                            app_data.traceback_dict.copy(),
                                                                            app_data.training_started, CONTEXT_SIZE)

    end_iteration = check_end_iteration(application_log)
    if end_iteration == True:
        if verbose == True:
            return "RESTART IMMEDIATE","The errors are not fatal","","", app_data.training_started
        else:
            return "RESTART IMMEDIATE", "", "", "", app_data.training_started
    application_log = sanitize_log_text(application_log)
    if len(application_log)==0:
        if verbose == True:
            return "RESTART IMMEDIATE","The errors are not fatal","","", app_data.training_started
        else:
            return "RESTART IMMEDIATE", "", "", "", app_data.training_started

    policies_dict = {}

    # AUTO-RESUME
    # Instructions to do RESTART or NOT
    if app_data.training_started == 'JOB NOT STARTED':
        policies_dict['Suggest to NOT RESTART THE JOB IMMEDIATELY'] = suggest_not_restart_not_started
    else:
        policies_dict['Suggest to NOT RESTART THE JOB IMMEDIATELY'] = suggest_not_restart_started

    if app_data.training_started == 'JOB NOT STARTED':
        policies_dict['Suggest to RESTART THE JOB IMMEDIATELY'] = suggest_restart_not_started

    else:
        policies_dict['Suggest to RESTART THE JOB IMMEDIATELY'] = suggest_restart_started

    # General instructions
    if 'JOB STARTED' == app_data.training_started:
        if flag_remove == False:
            template_policy_instructions = template_policy_instructions_training_started
        else:
            template_policy_instructions = template_policy_instructions_training_started_cut
    else:
        template_policy_instructions = template_policy_instructions_training_not_started

    for policy in policies:
        template_policy_instructions += policy + ", in the following cases:\n" + policies_dict[policy] + "\n"
    template_policy_instructions = template_policy_instructions + template_policy_instructions_output_format + f"""
    These are the application errors: {application_log}
    """

    started_flag = False
    if 'JOB STARTED' == app_data.training_started:
        started_flag = True

    if started_flag == False:
        template_policy_instructions += f"""

        Additional information: The job training didn't start, the errors may be the reason for preventing the job training, take it in consideration when suggesting resume policy.

        """

    prompt_sol = PromptTemplate.from_template(template_policy_instructions)

    app_sol_chain = (
            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
            | prompt_sol
            | llm
            | StrOutputParser()
    )

    result_sol = retry_operation(
        lambda: app_sol_chain.invoke(template_policy_instructions)
    )

    if result_sol == LLM_ENDPOINT_FAILED:
        return LLM_ENDPOINT_FAILED, app_data.training_started

    restart_or_stop = check_restart_or_stop(result_sol)
    # Regex pattern to extract the first occurrence after "Justification:" until the next newline or the end of text
    pattern = r"Justification:\s*([^\n]+)"

    # Find the first match
    match = re.search(pattern, result_sol)

    # If a match is found, print the justification
    justification = ""
    if match:
        justification = match.group(1)
    result_sol = restart_or_stop+"\n"
    result_sol += justification

    result_proposed_sol = ""

    if attribution:
        application_log_user_rec, flag_remove = compress_application_log_ordered_user_rec(app_data.application_errors_list_iteration,
                                                                            app_data.traceback_dict, app_data.training_started,
                                                                            CONTEXT_SIZE)
        application_log_user_rec = sanitize_log_text(application_log_user_rec)

        template_main_issue = f"""I will provide you text, find the main issue: 
                        This is the text: {justification}
                        Output:
                        Main issue from the logs: <main_issue>
                        """

        prompt_main_issue = PromptTemplate.from_template(template_main_issue)

        main_issue_chain = (
                {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
                | prompt_main_issue
                | llm
                | StrOutputParser()
        )

        result_main_issue = retry_operation(
            lambda: main_issue_chain.invoke(template_main_issue)
        )

        intermittent= ""
        if 'STOP' not in restart_or_stop:
            intermittent = 'because the issue intermittent.'

        template_proposed_solution = f"""Provide attribution for the following errors:
                These are the application errors: {application_log_user_rec}
                It's recommended to: {restart_or_stop} to next job {intermittent}
                {result_main_issue}, Use the main issue to explain the attribution.

                Please identify the most critical error and attribute it into one or two of the following categories, if applicable. If two categories are clearly relevant, include both. When determining severity, consider how many GPU ranks are affected by each error and prioritize the most widespread or impactful issue. Provide a brief explanation for your attribution.
                Infrastructure – e.g., GPU/CPU/NIC hardware failures, ECC error, PCIe or I/O controller issues, networking problems, database connectivity failures, link instability.
                Data – e.g., data formatting issues, corrupted data.
                Model – e.g., incorrect model hyperparameters, invalid model structure, exploding gradients.
                Configuration – e.g., incorrect job or application configuration.
                Application – e.g., failures originating from application-level logic.
                Communication – e.g., synchronization issues, communication timeouts between nodes.
                Code – e.g., syntax errors, logic bugs in the code.
                Software – e.g., library incompatibility, missing or conflicting dependencies.
                Disk – e.g., out of disk space, I/O errors, mount failures.
                Memory – e.g., CPU/GPU out-of-memory errors, memory fragmentation, segfaults or bus errors due to invalid memory access.
                Missing files/variables – e.g., missing checkpoints, dataset files, or required environment variables.

                This is the output format:
                '
                Attribution: <attribution>, Explanation: <explanation>
                '
                """

        prompt_prop_sol = PromptTemplate.from_template(template_proposed_solution)

        prop_sol_chain = (
                {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
                | prompt_prop_sol
                | llm
                | StrOutputParser()
        )

        result_proposed_sol = retry_operation(
            lambda: prop_sol_chain.invoke(template_proposed_solution)
        )

        if result_proposed_sol == LLM_ENDPOINT_FAILED:
            return LLM_ENDPOINT_FAILED, LLM_ENDPOINT_FAILED, app_data.training_started

    logger.info(f"Policy suggestion ended")

    attribution_dict = extract_attribution_explanation(result_proposed_sol)
    if verbose == True:
        return result_sol.split("\n")[0],result_sol.split("\n")[1], attribution_dict['attribution'], attribution_dict['explanation'], app_data.training_started
    else:
        return result_sol.split("\n")[0], "", attribution_dict['attribution'], "", app_data.training_started

def replace_number_with_rank(text: str) -> str:
    """Helper function to replace rank to node number

    Args:
        text: Log line

    Returns:
        Log lines after node replacement
    """
    text = text.strip()
    match = re.match(r'^(\d+):', text)
    if match:
        number = int(match.group(1))
        new_prefix = f"node{number // 8}:"
        text = re.sub(r'^\d+:', new_prefix, text, count=1)
    return text

def get_gpu_rank(text: str) -> str:
    """Helper function to extract rank

    Args:
        text: Log line

    Returns:
        Extract rank from text
    """
    text = text.strip()
    match = re.match(r'^(\d+):', text)
    number = ""
    if match:
        number = match.group(1)
        number = int(number)
    return str(number)

def get_node(text: str) -> str:
    """Helper function to get nodes

    Args:
        text: Log line

    Returns:
        Extract rank from text
    """
    text = text.strip()
    match = re.match(r'^(\d+):', text)
    number = ""
    if match:
        number = match.group(1)
        number = int(number)//8
    return str(number)

def categorize_errors(llm: ChatNVIDIA, unique_application_errors: list) -> list:
    """Helper function to give score for each line of being the hardware error

    Args:
        unique_application_errors: unique application errors

    Returns:
        List of hardware issues
    """
    unique_application_errors_confidence = {key: 0 for key in unique_application_errors}

    unique_application_errors_hw_regex = get_hardware_regex_errors(unique_application_errors)
    for error in unique_application_errors_hw_regex:
        unique_application_errors_confidence[error] = 100

    unique_application_errors_not_hw_regex = get_not_hardware_regex_errors(unique_application_errors)
    for error in unique_application_errors_not_hw_regex:
        unique_application_errors_confidence[error] = 0

    unique_application_errors_remain = [error for error in unique_application_errors if
                                        error not in unique_application_errors_hw_regex and error not in unique_application_errors_not_hw_regex]


    prompt = ChatPromptTemplate.from_template(template_app_error_cat)

    application_llm_categorization = (
            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )

    batch_answer = retry_operation(
        lambda: application_llm_categorization.batch(unique_application_errors_remain)
    )

    if batch_answer == LLM_ENDPOINT_FAILED:
        batch_answer = []

    batch_conf = []
    for i, conf in enumerate(batch_answer):

        match = re.search(r'\d+', conf)

        if match:

            first_number = int(match.group())
            unique_application_errors_confidence[unique_application_errors_remain[i]] = first_number

        else:
            unique_application_errors_confidence[unique_application_errors_remain[i]] = 0

    return list(unique_application_errors_confidence.values())

def categorize_memory_exhaustion(llm: ChatNVIDIA, unique_application_errors: list) -> list:
    """Helper function to give score for each line of being the hardware error

    Args:
        unique_application_errors: unique application errors

    Returns:
        List of hardware issues
    """
    unique_application_errors_confidence = {key: 0 for key in unique_application_errors}

    unique_application_errors_remain = [error for error in unique_application_errors]


    prompt = ChatPromptTemplate.from_template(template_app_memory_resource_exhaustion)

    application_llm_categorization = (
            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )

    batch_answer = retry_operation(
        lambda: application_llm_categorization.batch(unique_application_errors_remain)
    )

    if batch_answer == LLM_ENDPOINT_FAILED:
        batch_answer = []

    batch_conf = []
    for i, conf in enumerate(batch_answer):

        match = re.search(r'\d+', conf)

        if match:

            first_number = int(match.group())
            unique_application_errors_confidence[unique_application_errors_remain[i]] = first_number

        else:
            unique_application_errors_confidence[unique_application_errors_remain[i]] = 0

    if len(unique_application_errors_confidence)>0 and max([confidence for confidence in unique_application_errors_confidence.values()])>=80:
        print("categorize_memory_exhaustion:")
        for key in unique_application_errors_confidence:
            if unique_application_errors_confidence[key]>80:
                print(key)

    return list(unique_application_errors_confidence.values())

def check_port_error(llm: ChatNVIDIA, unique_app_logs: list) -> list:
    """Helper function to extract port errors

    Args:
        unique_app_logs: unique application errors

    Returns:
        List port errors
    """
    prompt = ChatPromptTemplate.from_template(template_port_error)

    application_llm_categorization = (
            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )

    batch_answer = retry_operation(
        lambda: application_llm_categorization.batch(unique_app_logs)
    )

    if batch_answer == LLM_ENDPOINT_FAILED:
        batch_answer = ['no'] * len(unique_app_logs)

    return [unique_app_logs[i] for i in range(len(unique_app_logs)) if batch_answer[i].lower() == 'yes' or 'Got async event : port error' in unique_app_logs[i]]

def check_connection_issue(llm: ChatNVIDIA, unique_app_logs: list, unique_app_logs_patterns: list, port_error_extracted: list, port_error_extracted_pattern: list) -> tuple[list, list]:
    """Helper function to extract connections

    Args:
        unique_app_logs: unique application errors
        unique_app_logs_patterns: unique application patterns of errors
        port_error_extracted_pattern: port errors patterns

    Returns:
        List connection issues nodes
    """

    unique_app_logs = [error for error in unique_app_logs if 'net/' in error.lower()]
    unique_app_logs_patterns = [error for error in unique_app_logs_patterns if 'net /' in error.lower()]

    unique_app_logs = [unique_app_logs[i] for i in range(len(unique_app_logs)) if unique_app_logs_patterns[i] not in port_error_extracted_pattern]
    unique_app_logs_patterns = [error for error in unique_app_logs_patterns if error not in port_error_extracted_pattern]

    unique_app_logs = unique_app_logs[:200]
    unique_app_logs_patterns = unique_app_logs_patterns[:200]
    prompt = ChatPromptTemplate.from_template(template_connection_issue)

    application_llm_categorization = (
            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )

    batch_answer = retry_operation(
        lambda: application_llm_categorization.batch(
                [replace_number_with_rank(error) for error in unique_app_logs])
    )

    if batch_answer == LLM_ENDPOINT_FAILED:
        batch_answer = []

    def extract_confidence(log_line: str) -> Optional[int]:
        """Helper function to extract confidence

        Args:
            log_line: Log application errors

        Returns:
            Confidence, to cordon ambiguous node
        """
        match = re.search(r'Confidence:\s*(\d+)', log_line)
        if match:
            return int(match.group(1))
        return None

    def extract_nodes(log_line: str) -> Optional[list]:
        """Function to extract nodes

        Args:
            log_line: Log application errors

        Returns:
            Nodes text
        """
        if 'Nodes:' in log_line:
            nodes = log_line.split("Nodes:")[1].strip()
        else:
            nodes = None
        return nodes

    if len(batch_answer) > 0:

        connection_issues_lines = [(unique_app_logs[i], unique_app_logs_patterns[i], extract_nodes(batch_answer[i])) for
                                   i in range(len(unique_app_logs)) if
                                   extract_confidence(batch_answer[i]) is not None and extract_nodes(
                                       batch_answer[i]) is not None and extract_confidence(batch_answer[i]) == 100]

        # Sample input list
        peer_list = [line[2] for line in connection_issues_lines]

        # Dictionary to store connections
        connections = defaultdict(set)

        # Process peer pairs
        for entry in peer_list:
            nodes = [node.strip() for node in entry.split(",")]
            if len(nodes) == 2:
                node_a, node_b = nodes
                connections[node_a].add(node_b)
                connections[node_b].add(node_a)

        multiple_connections = {node: peers for node, peers in connections.items() if len(peers) > 1}

        # Check if multiple nodes have multiple different connections
        connections_move = []
        if len(multiple_connections) > 0:
            nodes = ", ".join(f"{node}: {', '.join(peers)}" for node, peers in multiple_connections.items())
            connections_move = multiple_connections
        else:
            nodes = ", ".join(f"{node}: {', '.join(peers)}" for node, peers in connections.items())
            connections_move = connections

        seen_nodes = set()
        filtered_data = []

        for message, pattern, node in connection_issues_lines:
            if node not in seen_nodes:
                seen_nodes.add(node)
                filtered_data.append((message, pattern, node))

        return [error[0] for error in connection_issues_lines], connections_move

    else:
        return [], []

def get_networking_compute(llm: ChatNVIDIA, log_text: str) -> str:
    """Helper function to use LLM to categorize if the issue is compute or networking

    Args:
        log_text: Log application errors

    Returns:
        networking or compute
    """
    template_compute_networking = template_compute_networking_prompt + f"""
    These are log errors: 
    "
    {log_text}
    "
    """

    prompt_compute_networking = PromptTemplate.from_template(template_compute_networking)

    compute_networking_chain = (
            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
            | prompt_compute_networking
            | llm
            | StrOutputParser()
    )

    result_compute_networking = retry_operation(
        lambda: compute_networking_chain.invoke(template_compute_networking)
    )

    if result_compute_networking == LLM_ENDPOINT_FAILED:
        result_compute_networking = 'networking'

    return result_compute_networking


def get_cordon_nodes(llm: ChatNVIDIA, app_data: ApplicationData, unique_application_errors: list, patterns_errors: list, attribution: bool = True, verbose: bool = True, directory: bool = False) -> str:
    """Function to use LLM to detect ambiguous bad nodes

    Args:
        application_errors_list_full_purified: List (log, pattern, i)
        application_errors_list_iteration: List (log, pattern, i), with iteration signatures
        traceback_dict: Dict of stacktraces
        unique_application_errors: unique application errors
        patterns_errors: errors patterns

    Returns:
        Ambiguous bad nodes
    """
    logger.info(f"Nodes cordoning started")

    nodes_connections = []

    application_errors_list_full_purified = app_data.application_errors_list_full

    # Categorize the hardware application errors
    batch_conf = categorize_errors(llm, unique_application_errors)
    #batch_conf_mem = categorize_memory_exhaustion(llm, unique_application_errors)

    # Extract all the hardware errors >= 60 confidence
    conf_pattern = dict(zip(patterns_errors, batch_conf))


    errors_list_hardware_patterns = [patterns_errors[i] for i in range(len(patterns_errors)) if
                                     batch_conf[i] >= 60]

    errors_list_hardware_raw = [unique_application_errors[i] for i in range(len(unique_application_errors)) if
                                batch_conf[i] >= 60]

    errors_list_connection_patterns = [patterns_errors[i] for i in range(len(patterns_errors)) if
                                       batch_conf[i] >= 60]

    errors_list_connection_raw = [unique_application_errors[i] for i in range(len(unique_application_errors)) if
                                  batch_conf[i] >= 60]

    errors_list_connection_all = [application_errors_list_full_purified[i][0] for i in
                                  range(len(application_errors_list_full_purified)) if
                                  application_errors_list_full_purified[i][1] in errors_list_connection_patterns]
    errors_list_connection_all_pattern = [application_errors_list_full_purified[i][1] for i in
                                          range(len(application_errors_list_full_purified)) if
                                          application_errors_list_full_purified[i][
                                              1] in errors_list_connection_patterns]

    # Dealing with networking error logs
    # Port down
    check_port_error_relation_text = ""
    port_error_extracted_pattern_new = []
    port_error_extracted_pattern = []
    port_error_extracted = []
    net_log_hardware = [error[0] for error in application_errors_list_full_purified if
                        error[1] in errors_list_hardware_patterns and 'net/' in error[0].lower()]
    if len(net_log_hardware) > 0:
        port_error_extracted = check_port_error(llm, net_log_hardware)
        port_error_extracted_pattern = []
        if len(port_error_extracted) > 0:
            port_error_extracted_pattern = [add_spaces_around_punctuation(text) for text in port_error_extracted]
            port_error_extracted_pattern = [convert_hex_to_special_token(text) for text in port_error_extracted_pattern]
            port_error_extracted_pattern = [convert_long_words_to_special_token(text) for text in
                                            port_error_extracted_pattern]
            port_error_extracted_pattern = [convert_numbers_to_token(text) for text in port_error_extracted_pattern]
            port_error_extracted_pattern = [item.strip() for item in port_error_extracted_pattern]

            port_error_extracted_pattern_new = list(pd.unique(port_error_extracted_pattern))

            errors_list_hardware_patterns = [errors_list_hardware_patterns[i] for i in
                                             range(len(errors_list_hardware_patterns)) if
                                             errors_list_hardware_patterns[i] not in port_error_extracted_pattern_new]
            check_port_error_relation_text = ""
    # Completion errors
    completion_error_extracted = []
    if len(errors_list_connection_raw) > 0:
        completion_error_extracted, nodes_connections = check_connection_issue(llm, errors_list_connection_all,
                                                                               errors_list_connection_all_pattern,
                                                                               port_error_extracted,
                                                                               port_error_extracted_pattern)
        if len(port_error_extracted) > 0 and len(completion_error_extracted) > 0:
            port_error_nodes = [get_node(line) for line in port_error_extracted]
            completion_error_nodes = [get_node(line) for line in completion_error_extracted]
            bad_nodes = ["node" + node for node in list(set(port_error_nodes) & set(completion_error_nodes))]
            check_port_error_relation_text = ", ".join(bad_nodes)


    application_errors_list_full_purified = [error for error in application_errors_list_full_purified if
                                             error[1] not in port_error_extracted_pattern_new]

    errors_list_hardware_list = [error[0] for error in
                                 application_errors_list_full_purified if
                                 error[1] in errors_list_hardware_patterns]

    hardware_gpu_ranks = list(pd.unique([get_gpu_rank(error) for error in errors_list_hardware_list if get_gpu_rank(error) != ""]))

    completion_gpu_ranks = list(pd.unique([get_gpu_rank(error) for error in completion_error_extracted if get_gpu_rank(error) != ""]))

    errors_list_hardware_full_filter = [error for error in
                                        application_errors_list_full_purified if (
                                                error[1] in errors_list_hardware_patterns and error[
                                            1] not in port_error_extracted_pattern_new) or (
                                                get_gpu_rank(error[0]) != "" and get_gpu_rank(
                                            error[0]) in hardware_gpu_ranks and conf_pattern[error[1]] > 10)]

    errors_list_hardware_full_filter_no_gpu = [error for error in
                                        application_errors_list_full_purified if (
                                                error[1] in errors_list_hardware_patterns and error[
                                            1] not in port_error_extracted_pattern_new)]

    # If there is a match between port down and completion errors, we are removing the completion errors to try identifying other errors, we will add the port down as ambiguous bad node
    if len(check_port_error_relation_text) > 0:
        errors_list_hardware_full_filter = [(replace_number_with_rank(error[0]), error[1], error[2]) for error in
                                            errors_list_hardware_full_filter if
                                            get_gpu_rank(error[0]) not in completion_gpu_ranks]
    else:
        errors_list_hardware_full_filter = [(replace_number_with_rank(error[0]), error[1], error[2]) for error in
                                            errors_list_hardware_full_filter if
                                            get_gpu_rank(error[0])]

    application_errors_list_full_purified = [error for error in application_errors_list_full_purified if
                                             get_gpu_rank(error[0]) not in completion_gpu_ranks]

    errors_list_hardware_full = errors_list_hardware_full_filter

    networking_compute_text = get_networking_compute(llm, sanitize_log_text("\n".join(errors_list_hardware_raw)))

    networking_compute = {}
    # Extract key-value pairs using regex
    for line in networking_compute_text.strip().split("\n"):
        match = re.match(r"(\w+):\s*(\d+)", line)
        if match:
            key, value = match.groups()
            networking_compute[key] = int(value)

    if len(errors_list_hardware_full) > 0 or len(errors_list_hardware_full_filter_no_gpu)>0:

        gpu_ranks_flag = True

        if len(errors_list_hardware_full) > 0:
            cordon_node_global_template = cordon_node_global_template_num

            cordon_node_global_1o1_template = cordon_node_global_1o1_template_num
        else:
            cordon_node_global_template = cordon_node_global_template_notnum

            cordon_node_global_1o1_template = cordon_node_global_1o1_template_notnum

            errors_list_hardware_full = errors_list_hardware_full_filter_no_gpu

            gpu_ranks_flag = False



        cordon_node_global = cordon_node_global_template

        training_started_text = return_started_or_not_text(app_data.training_started)


        cordon_node_global += f"""

        Additional information: {training_started_text}, take it in consideration when suggesting to cordon or not. If the errors happened before the the job training running  - probably you don't have to cordon the nodes.

        """
        if len(errors_list_hardware_full) > 0 and gpu_ranks_flag == True:
            application_log_hardware = compress_application_log_2(errors_list_hardware_full)
        if len(errors_list_hardware_full) > 0 and gpu_ranks_flag == False:
            application_log_hardware = "\n".join([error[0] for error in errors_list_hardware_full])
            application_log_hardware = application_log_hardware[:CONTEXT_SIZE]

        if len(application_log_hardware)==0:
            result_sol = get_proposed_solution_policies(llm, POLICIES, app_data, attribution, verbose, directory)

            return result_sol

        application_log_hardware = "\n".join(pd.unique(application_log_hardware.split("\n")))
        application_log_hardware = sanitize_log_text(application_log_hardware)

        cordon_node_global_text = cordon_node_global
        template_application_isolation = cordon_node_global_text + f"""

                                                    This is the errors: {application_log_hardware}

                                                    """
        prompt_application_isolation = PromptTemplate.from_template(template_application_isolation)

        application_isolation_chain = (
                {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
                | prompt_application_isolation
                | llm
                | StrOutputParser()
        )
        # Return the nodes that are potential faulty nodes
        result_isolate = retry_operation(
            lambda: application_isolation_chain.invoke(template_application_isolation)
        )

        if result_isolate == LLM_ENDPOINT_FAILED:
            return LLM_ENDPOINT_FAILED

        result_isolate_first = result_isolate
        def parse_confidence(text: str) -> Optional[int]:
            """Helper function to parse confidence

            Args:
                text: log

            Returns:
                Confidence
            """
            # Define a regex pattern to find the confidence value
            pattern = r"Confidence:\s*(\d+)"

            # Search for the pattern in the given text
            match = re.search(pattern, text)

            if match:
                confidence = int(match.group(1))  # Extract the confidence as an integer
                confidence_extraction = confidence
            else:
                return None, None

            # Extract the content between "Nodes:" and "Confidence:"
            match = re.search(r"Nodes:\s*(.*?)\s*,\s*Confidence:", text)

            if match:
                nodes = [node.strip() for node in match.group(1).split(",")]
                nodes_extraction = nodes
            else:
                return None, None

            return nodes_extraction, confidence_extraction

        nodes_list, confidence = parse_confidence(result_isolate)
        if confidence is not None:
            confidence = int(confidence)
            # If the confidence of hardware is less than 80 or the amount or nodes are above 3 - don't cordon the nodes
            if confidence < 80 or len(nodes_list) > 3:

                if len(nodes_connections) > 0:
                    multiple_flag = False
                    nodes_connections = dict(nodes_connections)
                    for node in nodes_connections:
                        if len(nodes_connections[node]) > 1:
                            multiple_flag = True
                    cordon_nodes = [key for key in nodes_connections.keys()]
                    if multiple_flag == True and check_less_three(cordon_nodes) == True:
                        result_isolate = "TEMPORAL ISOLATION + RESTART\n"
                        for node in nodes_connections:
                            result_isolate += node_to_rank(node) + ", ambiguous bad link\n"
                        logger.info(f"Nodes cordoning ended")
                        return result_isolate
                    #else:
                    #    cordon_nodes = [key for key in nodes_connections.keys()]
                    #    if check_less_three(cordon_nodes) == True:
                    #        result_isolate = "Shuffling ambiguous nodes:\n"
                    #        for node in cordon_nodes:
                    #            result_isolate += node_to_rank(node) + ", ambiguous bad link\n"
                    #        return result_isolate

                # Propose auto-resume based LLM

                result_sol = get_proposed_solution_policies(llm, POLICIES, app_data, attribution, verbose, directory)

                return result_sol
            # Otherwise - provide confidence for cordoning per node
            elif len(errors_list_hardware_full) > 0:

                cordon_node_global = cordon_node_global_1o1_template

                training_started_text = return_started_or_not_text(app_data.training_started)

                cordon_node_global += f"""

                Additional information: {training_started_text}, take it in consideration when suggesting to cordon or not. If the errors happened before the the job training running  - probably you don't have to cordon the nodes.

                """
                application_log_hardware = compress_application_log_2(errors_list_hardware_full)
                application_log_hardware = "\n".join(pd.unique(application_log_hardware.split("\n")))
                application_log_hardware = sanitize_log_text(application_log_hardware)

                cordon_node_global_text = cordon_node_global
                template_application_isolation = cordon_node_global_text + f"""

                                                            This is the errors: {application_log_hardware}

                                                            """
                prompt_application_isolation = PromptTemplate.from_template(template_application_isolation)

                application_isolation_chain = (
                        {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
                        | prompt_application_isolation
                        | llm
                        | StrOutputParser()
                )

                # Return the nodes that are potential faulty nodes
                result_isolate = retry_operation(
                    lambda: application_isolation_chain.invoke(template_application_isolation)
                )

                if result_isolate == LLM_ENDPOINT_FAILED:
                    return LLM_ENDPOINT_FAILED

                multiple_flag = False
                nodes_connections = dict(nodes_connections)
                for node in nodes_connections:
                    if len(nodes_connections[node]) > 1:
                        multiple_flag = True

                if 'networking' in networking_compute and 'compute' in networking_compute and int(
                        networking_compute['networking']) > int(networking_compute['compute']):
                    pattern = r"Node: (\S+), Confidence: (\d+)"
                    cordon_nodes = {match[0]: int(match[1]) for match in re.findall(pattern, result_isolate) if
                                    int(match[1]) >= 80}
                    if len(cordon_nodes) == 0:
                        # Split only the first 3 fields, and treat the rest as justification
                        # Extract nodes
                        nodes_match = re.search(r"Nodes:\s*(.*?)\s*,\s*Confidence:", result_isolate_first)
                        nodes = [n.strip() for n in nodes_match.group(1).split(",")] if nodes_match else []

                        # Extract confidence
                        confidence_match = re.search(r"Confidence:\s*(\d+)", result_isolate_first)
                        confidence = int(confidence_match.group(1)) if confidence_match else None

                        # Extract justification
                        justification_match = re.search(r"Justification:\s*(.+)", result_isolate_first)
                        justification = justification_match.group(1).strip() if justification_match else ""

                        # Create both dictionaries
                        cordon_nodes = {node: confidence for node in nodes}
                        cordon_justification = {node: justification for node in nodes}

                    else:
                        pattern = r"Node:\s*(\S+),.*?Justification:\s*([^\n]+)"
                        matches = re.findall(pattern, result_isolate)
                        cordon_justification = {node: justification for node, justification in matches}

                    if 100 in cordon_nodes.values():
                        cordon_nodes = {k: v for k, v in cordon_nodes.items() if v > 80}
                    else:
                        cordon_nodes = {k: v for k, v in cordon_nodes.items() if v >= 80}
                    if multiple_flag == True:
                        nodes_connections_prime = list(nodes_connections.keys())
                        nodes_connections_sub = [item for sublist in nodes_connections.values() for item in sublist]
                        for node in nodes_connections_prime:
                            cordon_nodes[node] = 200
                        for node in cordon_nodes:
                            if node in nodes_connections_sub and node not in nodes_connections_prime:
                                cordon_nodes[node] = -1
                    if check_less_three(cordon_nodes) == True:
                        result_isolate = "TEMPORAL ISOLATION + RESTART\n"
                        for node in cordon_nodes:
                            if node in cordon_justification:
                                result_isolate += node_to_rank(node)+", "+cordon_justification[node]+"\n"
                            else:
                                result_isolate += node_to_rank(node) + ", ambiguous bad link\n"
                    else:

                        result_sol = get_proposed_solution_policies(llm, POLICIES, app_data, attribution, verbose, directory)
                        return result_sol

                else:
                    pattern = r"Node: (\S+), Confidence: (\d+)"
                    cordon_nodes = {match[0]: int(match[1]) for match in re.findall(pattern, result_isolate) if
                                    int(match[1]) >= 80}
                    if len(cordon_nodes) == 0:
                        # Split only the first 3 fields, and treat the rest as justification
                        # Extract nodes
                        nodes_match = re.search(r"Nodes:\s*(.*?)\s*,\s*Confidence:", result_isolate_first)
                        nodes = [n.strip() for n in nodes_match.group(1).split(",")] if nodes_match else []

                        # Extract confidence
                        confidence_match = re.search(r"Confidence:\s*(\d+)", result_isolate_first)
                        confidence = int(confidence_match.group(1)) if confidence_match else None

                        # Extract justification
                        justification_match = re.search(r"Justification:\s*(.+)", result_isolate_first)
                        justification = justification_match.group(1).strip() if justification_match else ""

                        # Create both dictionaries
                        cordon_nodes = {node: confidence for node in nodes}
                        cordon_justification = {node: justification for node in nodes}
                    else:
                        pattern = r"Node:\s*(\S+),.*?Justification:\s*([^\n]+)"
                        matches = re.findall(pattern, result_isolate)
                        cordon_justification = {node: justification for node, justification in matches}

                    if 100 in cordon_nodes.values():
                        # Remove all keys with value <= 80
                        cordon_nodes = {k: v for k, v in cordon_nodes.items() if v > 80}
                    else:
                        cordon_nodes = {k: v for k, v in cordon_nodes.items() if v >= 80}
                    if check_less_three(cordon_nodes) == True:
                        result_isolate = "TEMPORAL ISOLATION + RESTART\n"
                        for node in cordon_nodes:
                            if node in cordon_justification:
                                result_isolate += node_to_rank(node) + ", " + cordon_justification[node] + "\n"
                            else:
                                result_isolate += node_to_rank(node) + ", ambiguous bad link\n"
                    else:

                        result_sol = get_proposed_solution_policies(llm, POLICIES, app_data, attribution, verbose, directory)
                        return result_sol

                logger.info(f"Nodes cordoning ended")
                return result_isolate
        else:
            if len(nodes_connections)>0:
                multiple_flag = False
                nodes_connections = dict(nodes_connections)
                for node in nodes_connections:
                    if len(nodes_connections[node]) > 1:
                        multiple_flag = True
                cordon_nodes = [key for key in nodes_connections.keys()]
                if multiple_flag == True and check_less_three(cordon_nodes) == True:
                    result_isolate = "TEMPORAL ISOLATION + RESTART\n"
                    for node in nodes_connections:
                        result_isolate += node_to_rank(node) + ", ambiguous bad link\n"
                    logger.info(f"Nodes cordoning ended")
                    return result_isolate
                #else:

                #    cordon_nodes = [key for key in nodes_connections.keys()]
                #    if check_less_three(cordon_nodes) == True:
                #        result_isolate = "Shuffling ambiguous nodes:\n"
                #        for node in cordon_nodes:
                #            result_isolate += node_to_rank(node) + ", ambiguous bad link\n"
                #        logger.info(f"Nodes cordoning ended")
                #        return result_isolate

            result_sol = get_proposed_solution_policies(llm, POLICIES, app_data, attribution, verbose, directory)
            return result_sol
    else:

        if len(application_errors_list_full_purified) == 0:
            if len(check_port_error_relation_text) > 0:
                result_isolate = "TEMPORAL ISOLATION + RESTART\n"
                result_isolate += node_to_rank(check_port_error_relation_text.strip())+", link down"
                logger.info(f"Nodes cordoning ended")
                return result_isolate
            else:
                return "RESTART IMMEDIATE\nIntermittent issue"

        result_sol = get_proposed_solution_policies(llm, POLICIES, app_data, attribution, verbose, directory)
        return result_sol
