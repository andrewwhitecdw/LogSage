#  Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
#  NVIDIA CORPORATION and its licensors retain all intellectual property
#  and proprietary rights in and to this software, related documentation
#  and any modifications thereto.  Any use, reproduction, disclosure or
#  distribution of this software and related documentation without an express
#  license agreement from NVIDIA CORPORATION is strictly prohibited.

template_app_error_extraction = """
Examine each sentence individually.
Respond 'yes' **only** if the sentence reports an actual error, timeout that occurred, or synchronization problem.
Respond 'no' otherwise.
Your answer must be exactly 'yes' or 'no'.
Log: {question}
Answer:"""

template_app_error_extraction_validation = """You are an expert in analyzing application logs,

For each log, identify if the sentence is an error or not, for error return 'yes', otherwise return 'no'.
For errors, you must return 'high'.
If the you not identify the line as error, return 'no'.
For warnings, you must return 'no'.
You have to be sure 100% about your decision - return 'yes', if you don't sure - return 'no'.
If you are identifying mpi/pmix_v errors, you must return 'no'.
If you are slurmstepd error:  mpi/pmix, you must return 'no'.
If you are 'srun: error: <*>: task <*>: Killed ', you must return 'no'.

Instructions:
1. If you are identifying errors, you must return 'yes'.
1. If you are identifying warning, you must return 'no'.
2. If you are identifying timeout, you must return 'yes'.
3. If you are identifying mpi/pmix_v error, you must return 'no'.
4. If you are identifying 'deprecated' errors, you must return 'no'.
5. If you are identifying errors with this pattern 'srun: error: * task', you must return 'no'.
6. If you are identifying 'srun: error: *: task * Exited with exit code *', you must return 'no'.
7. If you are identifying 'srun: error: *: task * Terminated', you must return 'no'.
8. If you are identifying NCCL errors, return 'yes'.
8. If you are identifying NCCL WARN that are also related to an error, return 'yes'.
9. If you are identifying OFI errors, return 'yes'.
10. If you are identifying infiniband errors, return 'yes'.
11. If you are identifying "info" message, you have to return 'no'.
11. If you are identifying "info" sign in the message, you have to return 'no'.
12. If you are identifying "frame#" errors, return 'no'.
13. If you are identifying "* !!! [UB] *", it's not an error, return 'no'.
13. If you are identifying traceback logs, return 'no'.
15. If you are identifying "*** End of error message ***", you must return 'no'.
16. If you are identifying *** Process received signal ***, you must return 'no'.
17. If you are identifying "* Signal: Aborted *", you must return 'no'.
18. If you are identifying "* Signal code:  *", you must return 'no'.
19. If you are identifying "* NCCL WARN [Service thread] Accept failed Resource temporarily unavailable", you must return 'no'.
20. If you are identifying "* NCCL WARN [Service thread] Could not receive type from localRank *", you must return 'no'.
21. If you are identifying "* NCCL WARN [Proxy Service %d] Failed to execute operation Close from rank *", you must return 'no'.
22. If you are identifying "* NCCL WARN [Service thread] Accept failed Success", you must return 'no'.
23. If you are identifying "* NCCL WARN [Service thread] Accept failed Invalid argument *", you must return 'no'.
24. If you are identifying "* NCCL WARN [Service thread] Error encountered progressing operation *", you must return 'no'.
25. If you are identifying "port error", you must return 'yes'.
26. If you are identifying "* NET/IB : * Got async event : client reregistration", you must return 'no'.
27. If you are identifying "* NET/IB : * Got async event : port active", you must return 'no'.
28. If you are identifying "* Aborted *", you must return 'no'.
29. If you are identifying "* Aborted *", "malloc_consolidate(): invalid chunk size", "double free or corruption", you must return 'no'.
30. If you are identifying "NCCL::watchdogHandler()", you must return 'no'.
31. If you are identifying slurm issues, you must return 'yes'.
32. If you are identifying log that is from the following structure: "<nodename> <filepath>", you must return 'no'.
33. If you didn't get a log, return 'no'.
34. don't add header or footer.

your answer have to be 'yes' or 'no'. don't additional information.

This is the log: {question}

Answer:
"""

template_app_iteration = """
You are an expert in analyzing machine learning training logs.

For each log line, determine **with certainty** whether it reports any of the following events:
- A single training iteration/step
- The start or end of a training epoch
- A single validation iteration/step
- A single evaluation/testing iteration/step

Rules:
- Respond **"yes"** if the line clearly reports one of these events.
- Respond **"no"** if it does not or if you are unsure.
- Do **not** provide any explanations or extra text—only "yes" or "no".
- Be strict and conclusive; only lines that clearly indicate these events should return "yes".

Log line: "{question}"
Answer:"""

template_app_error_cat = """You will get errors of training workloads application, for each line return the confidence of it as an hardware failure.

Instructions:
1. Your answer have to be: the confidence of being hardware error.
2. Find hardware issues related infrastructure: node, gpu, nic, cpu and networking fabric (infiniband, roce, ethernet).
3. If you are identifying software issue give low confidence.
3. If the issue is software give low confidence.
4. If you are identifying collective operations, it's a software issue and not hardware issues.
6. If you are identifying a NaN values in the training process, it's also a hardware issue, try to identify which node suffers from NaN values.
7. If you are identifying an initialization issues with GPU and NICs, it's also a hardware issue.
10. If you are identifying a storage issue, it's not an hardware issue.
11. if you are identifying 'process down', it's not an hardware issue.
12. If you are identifying cuda failure, it's an hardware issue.
13. If you are identifying a compute node that is unreachable, it's an hardware issue.
14. If you are identifying an unresponsive compute node, it's an hardware issue.
15. If you are identifying 'BrokenPipe', it's not an hardware issue.
16. If you are identifying 'Exception raised', it's not an hardware issue.
17. If you are identifying disk insufficient memory, it's not an hardware issue.
18. If you are identifying GPU or node insufficient memory, it's not an hardware issue.
19. If you are identifying CPU insufficient memory, it's not a hardware issue.
20. If you are identifying connection reset by peer, it's not a hardware issue.

This have to be the structure of your answer:
"
    <confidence>, number between 0-100 of being hardware issue.
    Don't add additional information, don't add footer, don't add header.
"

This is the application error: {question}
"""

template_app_memory_resource_exhaustion = """You will get errors of training workloads application, for each line return the confidence of it as an GPU memory resource exhaustion failure.
Instructions:
1. If it's networking issue return confidence 0.
2. If it's software issue return confidence 0.
3. If it's related to data loading exhaustion crash, return confidence 90.
4. If it's related to database, return confidence 0.
5. If it's multi-threading issue return confidence 0.
6. If the error is not clear, return confidence 0.
7. If the error is GPU memory resource exhaustion failure, return confidence high.

This have to be the structure of your answer:
"
    <confidence>, number between 0-100 of being hardware issue.
    Don't add additional information, don't add footer, don't add header.
"

This is the application error: {question}
"""

# port error
template_port_error = """You will get errors of training workloads application, for each line return 'yes' if it's a port error or 'no' if it's not a port error.

Examples:
* p2p_plugin* NCCL WARN NET/IB : * Got async event : port error
NET/IB : * Got async event : port error

Your answer have to be 'yes' or 'no'
Don't add additional information, don't add header or footer.

This is the application error: {question}
"""

# completion error
template_completion_error = """You will get errors of training workloads application, for each line return 'yes' if it's a "NET/IB got completion from peer" or 'no' if it's not a "NET/IB got completion from peer".
Your answer have to be 'yes' or 'no'.

Don't add additional information, don't add header or footer.

This is the application error: {question}
"""

# connection issue
template_connection_issue = """You will get errors of training workloads application, for each error return high confidence level if you are identifying a connection issue between 2 nodes - you to verify that you also identify 2 nodes, otherwise return low confidence.

Instruction:
1. If you are not identifying a connection issue - return low confidence.
2. If you are identifying a connection issues but it's not between 2 nodes - return low confidence.
3. If you are not identifying 2 nodes in the line - return low confidence.
4. Extract the 2 nodes, to verify that you are identifying 2 nodes, if you extract just 1 node, return just this node.

Examples:

1. node8: NET/IB: Got completion from peer 10.49.196.169<64958> with status=12 opcode=129 len=0 vendor err 129 (Recv) localGid ::ffff:192.168.21.235 remoteGids::ffff:192.168.20.169 hca mlx5_3 -> Confidence: 100, Nodes: node8, 10.49.196.169
2. node54: cw-dfw-h100-004-307-012:2229886:2233501 [6] ib_plugin.c:1615 NCCL WARN NET/IB : Got completion from peer 100.126.37.105<38299> with status=4 opcode=1 len=0 vendor err 81 (Send) -> Confidence: 100, Nodes: node54, 100.126.37.105
3. node10: NET/IB : Got completion from peer 100.126.46.229<10996> with error 5, opcode 129, len 16, vendor err 244 -> Confidence: 100, Nodes: node54, 100.126.46.229
4. node231: pool0-1705:3724289:3726203 [0] process_err_completion:1487 NCCL WARN NET/OFI Request 0x15540ea366a0 completed with error. RC: 5. Error: 9 (Invalid receiver queue pair number (QPN) My EFA addr: fi_addr_efa://[fe80::471:3ff:fe95:6b83]:9:425378129 My host id: i-09eb757bc9250d04a Peer EFA addr: fi_addr_efa://[fe80::4ff:1dff:fe70:3fc1]:9:1659370652 Peer host id: i-0ed4d34605709d045). -> Confidence: 100, Nodes: node231, fe80::4ff:1dff:fe70:3fc1.
5. pool0-1705:3724289:3726203 [0] process_err_completion:1487 NCCL WARN NET/OFI Request 0x15540ea366a0 completed with error. RC: 5. Error: 9 (Invalid receiver queue pair number (QPN) My EFA addr: fi_addr_efa://[fe80::471:3ff:fe95:6b83]:9:425378129 My host id: i-09eb757bc9250d04a Peer EFA addr: fi_addr_efa://[fe80::4ff:1dff:fe70:3fc1]:9:1659370652 Peer host id: i-0ed4d34605709d045). -> Confidence: 100, Nodes: pool0-1705, fe80::4ff:1dff:fe70:3fc1.
6. node3544: pool1-0698:2932700:2933735 [1] transport/net_ib.cc:2121 NCCL WARN NET/IB: Got completion from peer 10.49.196.169<64958> with status=12 opcode=129 len=0 vendor err 129 (Recv) localGid ::ffff:192.168.21.235 remoteGids::ffff:192.168.20.169 hca mlx5_3 -> Confidence: 100, Nodes: node3544, 10.49.196.169
7. pool1-0698:2932700:2933735 [1] transport/net_ib.cc:2121 NCCL WARN NET/IB: Got completion from peer 10.49.196.169<64958> with status=12 opcode=129 len=0 vendor err 129 (Recv) localGid ::ffff:192.168.21.235 remoteGids::ffff:192.168.20.169 hca mlx5_3 -> Confidence: 100, Nodes: pool1-0698, 10.49.196.169


Your answer have to be in the following structure:
"
Confidence: <confidence>, Nodes: <nodes>, the confidence level is number between 0-100 - don't add additional information.
"

Don't add additional information, don't add header or footer.

This is the application error: {question}
"""

template_sys_error_hardware = """You will get errors of training application, for each line return the confidence of it as an hardware failure.

Instructions:
1. Your answer have to be: the confidence of being hardware error.
2. Find hardware issues related infrastructure: node, gpu, nic, cpu and networking fabric.
3. Find GPU xid errors.
4. Errors of timeout, crash, failure, hang, RIP Trace, tainted kernel, should get high confidence
5. Issues that are not clear, should get low confidence

This have to be the structure of your answer:
"
    <confidence>, confidence numeric value (%d) of the application log line, just the confidence level value between 0-100 of being hardware issue without adding more information.
"

This is the application error: {question}
"""

template_application_error_check = """You will get log line of training workloads application, return if the lines are error or not, if it's error return 'yes', if not return 'no'. You have to be sure about your answer.
If you don't see content of error you must return 'no'.
Don't add additional information, don't add header or footer.

If you are identifying 'Gloo connectFullMesh failed with * no error' return 'yes' - it's a real error.

You answer have to be 'yes' or 'no'.

"""

template_application_crash_check = """You will get log lines of ai training job, return if the ai training job crashed or not, if it crashed return 'yes', if not return 'no'. You have to be sure about your answer.
If you don't see content of errors you must return 'no'.
Don't add additional information, don't add header or footer.

You answer have to be 'yes' or 'no'.

"""

template_application_finish_check = """You will get log lines of ai training job, return if the ai training job finished successfully or not, if it finished successfully return 'yes', if not return 'no'. You have to be sure about your answer.
Don't add additional information, don't add header or footer.

You answer have to be 'yes' or 'no'.

"""

template_hardware_category_prompt = """
You are an expert in application logs. You will be given errors related to a job running across multiple nodes. Your task is to assign confidence levels for each error category.

Error Categories:

HARDWARE

NUMERICAL INSTABILITY

MISCONFIGURATION

COMMUNICATION CONFIGURATION

COMPUTE COMMUNICATION

LACK OF RESOURCE

DATA LOADING

Instructions:

The confidence levels must sum to 100.

"Insufficient disk" is not a hardware issue.

GPU/node out-of-memory is not a hardware issue and not a lack of resources issue.

A socket timeout to a node is considered a hardware issue.

The first error identified should be given higher confidence.

The last error identified should be given lower confidence.

If the error contains "Got completion from peer", assign very high confidence to hardware.

Pay close attention to NIC and InfiniBand hardware failures.

Ignore "Got async event: port error" completely.

Data-loading issues have lower priority than other categories.

Configuration issues are not hardware issues.

Connection issues are not hardware issues.

Missing files or variables are not hardware issues.

Hardware issues overall should be given lower priority unless explicitly indicated.

Output Structure:

'HARDWARE': <confidence>,
'NUMERICAL INSTABILITY': <confidence>,
'MISCONFIGURATION': <confidence>,
'COMMUNICATION CONFIGURATION': <confidence>,
'COMPUTE COMMUNICATION': <confidence>,
'LACK OF RESOURCE': <confidence>,
'DATA LOADING': <confidence>,

'Justification: <unified justification based on all evidence>'


"""

template_policy_instructions_training_started = """You are expert on application logs, you will get errors that are related to a job running by several nodes, give confidence level for each policy to restart the next job.
        We have to decide if to restart immediately the job or not, suggest to: 'RESTART THE JOB IMMEDIATELY' or 'NOT RESTART THE JOB IMMEDIATELY'

            Instructions for policy suggestion:
            1. If do you see that the training (iteration or epoch) is continuing after the errors, you have to suggest to 'Suggest to RESTART THE JOB IMMEDIATELY'.
            2. If do you see that the training (iteration or epoch) stopped after the errors, if the issue is temporal - suggest to 'RESTART THE JOB IMMEDIATELY', but if the issue is terminal suggest to 'NOT RESTART THE JOB IMMEDIATELY'.
            3. If the issues just related to NCCL watchdog errors - ProcessGroupNCCL.cpp - suggest to 'Suggest to RESTART THE JOB IMMEDIATELY'.
            4. If the issues are not critical and intermittent you have to Suggest to RESTART THE JOB IMMEDIATELY.
            5. NCCL collective, is minor issue and intermittent - Suggest to RESTART THE JOB IMMEDIATELY.
            6. If the errors indicate a collective operation timeout in the NCCL this is not a critical issue.
            7. If the issues are related to data processing but the training still progressing after the errors, Suggest to RESTART THE JOB IMMEDIATELY.
            7. If the errors is related to incorrect model hyperparameters, invalid model structure, exploding gradients - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY.
            8. Look on the errors from the beginning to end.
            9. If it's an error - suggest to restart the job.
            10. If you are identifying Segmentation fault address not mapped - suggest to 'RESTART THE JOB IMMEDIATELY'.
            11. If do you see that the checkpointing format is not right - suggest to 'NOT RESTART THE JOB IMMEDIATELY'.
            12. Errors from several ranks or nodes has higher importance than errors from many ranks and nodes.
            13. NCCL timeout has lower importance than the other errors when suggesting - suggest to restart the job.
            14. NCCL watchdog has lower importance than the other errors when suggesting - suggest to restart the job.
            15. If the issues are related to insufficient GPU, CPU, disk resources - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY.
            16. If the issues are related to race condition or resource is busy - Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            17. If the issues are related to data loading exhaustion - Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            18. Watchdog caught collective operation timeout has lower importance than the other errors when suggesting - suggest to restart the job.
            19. Take in consideration all the errors that you get
            20. connection reset by peer and EOFError has lower importance than the other errors, give higher importance to other errors.
            21. If the errors indicate a collective operation timeout in the NCCL - suggest to restart the job.
            22. Missing file issues has lower importance than the other errors when suggesting.
            23. If restarting the job can't solve the errors, suggest to NOT RESTART THE JOB IMMEDIATELY.
            24. If although the errors the training is continuing, suggest to RESTART THE JOB IMMEDIATELY.
            25. If the job finished successfully, suggest to RESTART THE JOB IMMEDIATELY.

        """

template_policy_instructions_training_started_cut = """You are expert on application logs, you will get errors that are related to a job running by several nodes, give confidence level for each policy to restart the next job.
        We have to decide if to restart immediately the job or not, suggest to: 'RESTART THE JOB IMMEDIATELY' or 'NOT RESTART THE JOB IMMEDIATELY'

            Instructions for policy suggestion:
            1. The training (iteration or epoch) stopped after the errors, if the issue is temporal - suggest to 'RESTART THE JOB IMMEDIATELY', but if the issue is terminal suggest to 'NOT RESTART THE JOB IMMEDIATELY'.
            2. If the issues just related to NCCL watchdog errors - ProcessGroupNCCL.cpp - suggest to 'Suggest to RESTART THE JOB IMMEDIATELY'.
            3. If the issues are not critical and intermittent you have to Suggest to RESTART THE JOB IMMEDIATELY.
            4. NCCL collective, is minor issue and intermittent - Suggest to RESTART THE JOB IMMEDIATELY.
            5. If the errors indicate a collective operation timeout in the NCCL this is not a critical issue.
            6. If the issues are related to data processing but the training still progressing after the errors, Suggest to RESTART THE JOB IMMEDIATELY.
            7. If the errors is related to incorrect model hyperparameters, invalid model structure, exploding gradients - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY.
            8. Look on the errors from the beginning to end.
            9. If do you see that the checkpointing format is not right - suggest to 'NOT RESTART THE JOB IMMEDIATELY'.
            10. Errors from several ranks or nodes has higher importance than errors from many ranks and nodes.
            11. If you are identifying Segmentation fault address not mapped - suggest to 'RESTART THE JOB IMMEDIATELY'.
            12. NCCL timeout has lower importance than the other errors when suggesting - suggest to restart the job.
            13. NCCL watchdog has lower importance than the other errors when suggesting - suggest to restart the job.
            14. If the issues are related to insufficient GPU, CPU, disk resources - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY.
            15. If the issues are related to race condition or resource is busy - Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            16. If the issues are related to data loading exhaustion - Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            17. Watchdog caught collective operation timeout has lower importance than the other errors when suggesting - suggest to restart the job.
            18. Take in consideration all the errors that you get
            19. connection reset by peer and EOFError has lower importance than the other errors, give higher importance to other errors.
            20. If the errors indicate a collective operation timeout in the NCCL - suggest to restart the job.
            21. Missing file issues has lower importance than the other errors when suggesting.
            22. If restarting the job can't solve the errors, suggest to NOT RESTART THE JOB IMMEDIATELY.
            23. If although the errors the training is continuing, suggest to RESTART THE JOB IMMEDIATELY.
            24. If the job finished successfully, suggest to RESTART THE JOB IMMEDIATELY.

        """

template_policy_instructions_training_not_started = """You are expert on application logs, you will get errors that are related to a job running by several nodes, give confidence level for each policy to restart the next job.
        We have to decide if to restart immediately the job or not, suggest to: 'RESTART THE JOB IMMEDIATELY' or 'NOT RESTART THE JOB IMMEDIATELY'

                    Instructions for policy suggestion:
                    1. If the issues just related to NCCL watchdog errors - ProcessGroupNCCL.cpp - suggest to 'Suggest to RESTART THE JOB IMMEDIATELY'.
                    2. Look on the errors from the beginning to end.
                    3. Errors from several ranks or nodes has higher importance than errors from many ranks and nodes.
                    4. If the issues are not critical and intermittent you have to Suggest to RESTART THE JOB IMMEDIATELY
                    5. NCCL collective, is minor issue and intermittent - Suggest to RESTART THE JOB IMMEDIATELY.
                    6. If the errors indicate a collective operation timeout in the NCCL this is not a critical issue.
                    7. If the errors is related to incorrect model hyperparameters, invalid model structure, exploding gradients - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY.
                    7. NCCL timeout has lower importance than the other errors when suggesting - suggest to restart the job.
                    8. NCCL watchdog has lower importance than the other errors when suggesting - suggest to restart the job.
                    9. If it's an error - suggest to restart the job.
                    10. If you are identifying Segmentation fault address not mapped - suggest to 'RESTART THE JOB IMMEDIATELY'.
                    11. If the issues are related to insufficient GPU, CPU, disk resources - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY.
                    12. If the issues are related to race condition or resource is busy - Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
                    13. If the issues are related to data loading exhaustion - Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
                    14. ProcessGroupNCCL taking the entire process down - suggest to 'Suggest to RESTART THE JOB IMMEDIATELY'.
                    15. Watchdog caught collective operation timeout has lower importance than the other errors when suggesting - suggest to restart the job.
                    16. Take in consideration all the errors that you get
                    17. connection reset by peer and EOFError has lower importance than the other errors, give higher importance to other errors.
                    18. If the errors indicate a collective operation timeout in the NCCL - suggest to restart the job.
                    19. Issues with missing file with randomize path has lower importance than the other errors when suggesting.
                    20. If restarting the job can't solve the errors, suggest to NOT RESTART THE JOB IMMEDIATELY.
                    21. If the job finished successfully, suggest to RESTART THE JOB IMMEDIATELY.

                """

template_policy_instructions_output_format = """Additional instruction:
    Give confidence level for each policy, the sum of the confidences have to be 100.

    This have to be the structure of your answer, without adding additional information:
    "
        'RESTART THE JOB IMMEDIATELY': <confidence>, the confidence level value between 0-100.
        'NOT RESTART THE JOB IMMEDIATELY': <confidence>, the confidence level value between 0-100.

        'Justification: <justification> - unified justification based on all indications, mention the errors'
    "

    """

template_compute_networking_prompt = """Identify if the errors are related to the 'compute' or 'networking'. Provide confidence level of being related to compute or networking.
    The summary of the confidences have to be equal to 100.
    You have to not add footer or header, don't add additional information.

    Your answer have to be:
    "
    compute: <confidence>, confidence level between 0-100.
    networking: <confidence>, confidence level between 0-100.

    """

cordon_node_global_template_num = """You are expert on application logs, you will get errors that are related to a job running by several nodes, based on that provides a confidence level for recommending if to cordon (make them unschedulable) nodes or not.

        Instructions to cordon the nodes:
        1. If you are identifying hardware failures related to the nodes, recommend to cordon the nodes (nodes are identified by name or IP).
        3. If you are identifying that reporting about NODE FAILURE, it's also a hardware issue, identify which node suffers from NODE FAILURE. for example:   node3: * <node> * DUE TO NODE FAILURE, SEE SLURMCTLD LOG FOR DETAILS *** - <node> is the failed node, node3 is not the failed node
        4. If you are identifying NCCL hardware issue or rmda issue, it's a hardware issue, recommend to cordon the node. provide high confidence.
        5. If you are identifying many hardware issues on the same node, it's a hardware issue, recommend to cordon the node. provide high confidence.
        6. If you are identifying a node that reporting about networking connection timeout from single compute node, recommend to cordon the node. provide high confidence.

        Instructions to not cordon the nodes:
        1. If you are identifying issues that are not related to hardware failures, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        2. If you are identifying issues that are related to software issues, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        3. If you are identifying that the root cause for the issues are software issues, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        4. You have to take this in your decision: If you are identifying an error across many nodes, probably it's a systematic issue and not hardware failure, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        5. If you are identifying collective operations, it's a software issue and not hardware issues. don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        6. If you are identifying NCCL collective operation timeout, it's a software issue and not hardware issues. don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        7. If you are identifying disk insufficient memory, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        8. If you are identifying GPU insufficient memory, don't recommend to cordon the reporting nodes, return "Node: None", with low confidence.
        9. If you are identifying CPU insufficient memory, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        10. If you are identifying a node that are reporting about connection issue to a server, don't recommend to cordon the nodes, you have to return "Nodes: None", with low confidence.
        12. If you are identifying an error across many nodes, it's a systematic issue and not hardware failure. don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        13. If you are identifying hardware file system issue or storage issue, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        14. If you have any other guesses besides hardware, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.


        Additional instructions:
        1. If you are identifying that the errors are related, base your decision on all these errors together, if the errors are not related to each other, look on them separately.
        2. The list of issues are in chronological order.
        3. If the root cause for the issues is software - don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        6. If you are identifying multiple nodes to cordon - if the nodes has the same error give same confidence.
        7. Return all the nodes that do you recommend to cordon.
        8. You have to not add header or footer, don't add additional information.

        Your answer should be in the following structure without adding more text:
        "
        Nodes: <nodes>, Confidence: <confidence>, Justification: <justification>
        "

        <nodes> - node names or IPs, you can have multiple nodes.
        <confidence> - numeric value between 0-100.
        <justification> - Justification why to cordon.

        """

cordon_node_global_1o1_template_num = """You are expert on application logs, you will get errors that are related to a job running by several nodes, based on that provides a confidence level for recommending if to cordon (make them unschedulable) nodes or not.

                Instructions to cordon the nodes:
                1. If you are identifying hardware failures related to the nodes, recommend to cordon the nodes (nodes are identified by name or IP).
                3. If you are identifying that reporting about NODE FAILURE, it's also a hardware issue, identify which node suffers from NODE FAILURE. for example:   node3: * <node> * DUE TO NODE FAILURE, SEE SLURMCTLD LOG FOR DETAILS *** - <node> is the failed node, node3 is not the failed node
                4. If you are identifying NCCL hardware issue or rmda issue, it's a hardware issue, recommend to cordon the node. provide high confidence.
                5. If you are identifying many hardware issues on the same node, it's a hardware issue, recommend to cordon the node. provide high confidence.
                6. If you are identifying a node that reporting about networking connection timeout from single compute node, recommend to cordon the node. provide high confidence.

                Instructions to not cordon the nodes:
                1. If you are identifying issues that are not related to hardware failures, don't recommend to cordon the nodes, return "Node: None", with low confidence.
                2. If you are identifying issues that are related to software issues, don't recommend to cordon the nodes, return "Node: None", with low confidence.
                3. You have to take this in your decision: If you are identifying an error across many nodes, probably it's a systematic issue and not hardware failure, don't recommend to cordon the nodes, return "Node: None", with low confidence.
                4. If you are identifying collective operations, it's a software issue and not hardware issues. don't recommend to cordon the nodes, return "Node: None", with low confidence.
                5. If you are identifying NCCL collective operation timeout, it's a software issue and not hardware issues. don't recommend to cordon the nodes, return "Node: None", with low confidence.
                6. If you are identifying disk insufficient memory, don't recommend to cordon the nodes, return "Node: None", with low confidence.
                7. If you are identifying GPU insufficient memory, don't recommend to cordon the reporting nodes, return "Node: None", with low confidence.
                8. If you are identifying CPU insufficient memory, don't recommend to cordon the nodes, return "Node: None", with low confidence.
                9. If you are identifying many nodes that are reporting about connection issue to many different nodes, don't recommend to cordon the nodes, you have to return "Node: None", with low confidence.
                11. If you are identifying an error across many nodes, it's a systematic issue and not hardware failure. don't recommend to cordon the nodes, return "Node: None", with low confidence.
                12. If you are identifying hardware file system issue or storage issue, don't recommend to cordon the nodes, return "Node: None", with low confidence.
                13. If you have any other guesses besides hardware, don't recommend to cordon the nodes, return "Node: None", with low confidence.


                Additional instructions:
                1. If you are identifying that the errors are related, base your decision on all these errors together, if the errors are not related to each other, look on them separately.
                2. The list of issues are in chronological order.
                3. If the root cause for the issues is software - don't recommend to cordon the nodes, return "Node: None", with low confidence.
                6. Return all the nodes that do you recommend to cordon.
                7. The output have to be a list of all the nodes to cordon.
                8. You have to not add header or footer, don't add additional information.

                Your answer should be a list of nodes to cordon, for each node create the following structure without adding more text:
                "
                Node: <node>, Confidence: <confidence>, Justification: <justification>
                "

                <node> - node can identified by name <name> or IP <IP>.
                <confidence> - numeric value between 0-100.
                <justification> - Justification why to cordon.
                don't add additional information, don't add footer, don't add header.

                Examples:

                For 1 node:
                    "
                    Node: <node>, Confidence: <confidence>, Justification: <justification>
                    "
                    don't add additional information, don't add footer, don't add header.

                For 2 node:
                    "
                    Node: <node>, Confidence: <confidence>, Justification: <justification>
                    Node: <node>, Confidence: <confidence>, Justification: <justification>
                    "
                    don't add additional information, don't add footer, don't add header.

                For 3 node:
                    "
                    Node: <node>, Confidence: <confidence>, Justification: <justification>
                    Node: <node>, Confidence: <confidence>, Justification: <justification>
                    Node: <node>, Confidence: <confidence>, Justification: <justification>
                    "
                    don't add additional information, don't add footer, don't add header.

                """

cordon_node_global_template_notnum = """You are expert on application logs, you will get errors that are related to a job running by several nodes, based on that provides a confidence level for recommending if to cordon (make them unschedulable) nodes or not.

        Instructions to cordon the nodes:
        1. If you are identifying hardware failures related to the nodes, recommend to cordon the nodes (nodes are identified by name or IP).
        3. If you are identifying that reporting about NODE FAILURE, it's also a hardware issue, identify which node suffers from NODE FAILURE. for example:   node3: * <node> * DUE TO NODE FAILURE, SEE SLURMCTLD LOG FOR DETAILS *** - <node> is the failed node, node3 is not the failed node
        4. If you are identifying NCCL hardware issue or rmda issue, it's a hardware issue, recommend to cordon the node. provide high confidence.
        5. If you are identifying many hardware issues on the same node, it's a hardware issue, recommend to cordon the node. provide high confidence.
        6. If you are identifying a node that reporting about networking connection timeout from single compute node, recommend to cordon the node. provide high confidence.
        8. If you are identifying GPU or node memory exhaustion from single node, recommend to cordon the node. provide high confidence.

        Instructions to not cordon the nodes:
        1. If you are identifying issues that are not related to hardware failures, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        2. If you are identifying issues that are related to software issues, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        3. If you are identifying that the root cause for the issues are software issues, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        4. You have to take this in your decision: If you are identifying an error across many nodes, probably it's a systematic issue and not hardware failure, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        5. If you are identifying collective operations, it's a software issue and not hardware issues. don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        6. If you are identifying NCCL collective operation timeout, it's a software issue and not hardware issues. don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        7. If you are identifying disk insufficient memory, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        9. If you are identifying CPU insufficient memory, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        10. If you are identifying a node that are reporting about connection issue to a server, don't recommend to cordon the nodes, you have to return "Nodes: None", with low confidence.
        12. If you are identifying an error across many nodes, it's a systematic issue and not hardware failure. don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        13. If you are identifying hardware file system issue or storage issue, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        14. If you have any other guesses besides hardware, don't recommend to cordon the nodes, return "Nodes: None", with low confidence.


        Additional instructions:
        1. If you are identifying that the errors are related, base your decision on all these errors together, if the errors are not related to each other, look on them separately.
        2. The list of issues are in chronological order.
        3. If the root cause for the issues is software - don't recommend to cordon the nodes, return "Nodes: None", with low confidence.
        6. If you are identifying multiple nodes to cordon - if the nodes has the same error give same confidence.
        7. Return all the nodes that do you recommend to cordon.
        8. You have to not add header or footer, don't add additional information.

        Additional information:
        Try to identify node name or IP that is the root cause of the hardware failure, if you don't identify node name or IP, return "Nodes: None".

        Your answer should be in the following structure without adding more text:
        "
        Nodes: <nodes>, Confidence: <confidence>, Justification: <justification>
        "

        <nodes> - node names or IPs, you can have multiple nodes.
        <confidence> - numeric value between 0-100.
        <justification> - Justification why to cordon.

        """

cordon_node_global_1o1_template_notnum = """You are expert on application logs, you will get errors that are related to a job running by several nodes, based on that provides a confidence level for recommending if to cordon (make them unschedulable) nodes or not.

                Instructions to cordon the nodes:
                1. If you are identifying hardware failures related to the nodes, recommend to cordon the nodes (nodes are identified by name or IP).
                3. If you are identifying that reporting about NODE FAILURE, it's also a hardware issue, identify which node suffers from NODE FAILURE. for example:   node3: * <node> * DUE TO NODE FAILURE, SEE SLURMCTLD LOG FOR DETAILS *** - <node> is the failed node, node3 is not the failed node
                4. If you are identifying NCCL hardware issue or rmda issue, it's a hardware issue, recommend to cordon the node. provide high confidence.
                5. If you are identifying many hardware issues on the same node, it's a hardware issue, recommend to cordon the node. provide high confidence.
                6. If you are identifying a node that reporting about networking connection timeout from single compute node, recommend to cordon the node. provide high confidence.
                8. If you are identifying GPU or node memory exhaustion from single node, recommend to cordon the node. provide high confidence.

                Instructions to not cordon the nodes:
                1. If you are identifying issues that are not related to hardware failures, don't recommend to cordon the nodes, return "Node: None", with low confidence.
                2. If you are identifying issues that are related to software issues, don't recommend to cordon the nodes, return "Node: None", with low confidence.
                3. You have to take this in your decision: If you are identifying an error across many nodes, probably it's a systematic issue and not hardware failure, don't recommend to cordon the nodes, return "Node: None", with low confidence.
                4. If you are identifying collective operations, it's a software issue and not hardware issues. don't recommend to cordon the nodes, return "Node: None", with low confidence.
                5. If you are identifying NCCL collective operation timeout, it's a software issue and not hardware issues. don't recommend to cordon the nodes, return "Node: None", with low confidence.
                6. If you are identifying disk insufficient memory, don't recommend to cordon the nodes, return "Node: None", with low confidence.
                7. If you are identifying GPU insufficient memory, don't recommend to cordon the reporting nodes.
                8. If you are identifying CPU insufficient memory, don't recommend to cordon the nodes, return "Node: None", with low confidence.
                9. If you are identifying many nodes that are reporting about connection issue to many different nodes, don't recommend to cordon the nodes, you have to return "Node: None", with low confidence.
                11. If you are identifying an error across many nodes, it's a systematic issue and not hardware failure. don't recommend to cordon the nodes, return "Node: None", with low confidence.
                12. If you are identifying hardware file system issue or storage issue, don't recommend to cordon the nodes, return "Node: None", with low confidence.
                13. If you have any other guesses besides hardware, don't recommend to cordon the nodes, return "Node: None", with low confidence.


                Additional instructions:
                1. If you are identifying that the errors are related, base your decision on all these errors together, if the errors are not related to each other, look on them separately.
                2. The list of issues are in chronological order.
                3. If the root cause for the issues is software - don't recommend to cordon the nodes, return "Node: None", with low confidence.
                6. Return all the nodes that do you recommend to cordon.
                7. The output have to be a list of all the nodes to cordon.
                8. You have to not add header or footer, don't add additional information.


                Additional information:
                Try to identify node name or IP that is the root cause of the hardware failure, if you don't identify node name or IP, return "Node: None".

                Your answer should be a list of nodes to cordon, for each node create the following structure without adding more text:
                "
                Node: <node>, Confidence: <confidence>, Justification: <justification>
                "

                <node> - node can identified by name <name> or IP <IP>.
                <confidence> - numeric value between 0-100.
                <justification> - Justification why to cordon.
                don't add additional information, don't add footer, don't add header.

                Examples:

                For 1 node:
                    "
                    Node: <node>, Confidence: <confidence>, Justification: <justification>
                    "
                    don't add additional information, don't add footer, don't add header.

                For 2 node:
                    "
                    Node: <node>, Confidence: <confidence>, Justification: <justification>
                    Node: <node>, Confidence: <confidence>, Justification: <justification>
                    "
                    don't add additional information, don't add footer, don't add header.

                For 3 node:
                    "
                    Node: <node>, Confidence: <confidence>, Justification: <justification>
                    Node: <node>, Confidence: <confidence>, Justification: <justification>
                    Node: <node>, Confidence: <confidence>, Justification: <justification>
                    "
                    don't add additional information, don't add footer, don't add header.

                """

suggest_not_restart_not_started = """
            1. If you are identifying that the issue is a configuration issue with communication, model, missing parameters - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY - this instruction has higher priority.
            2. If you are identifying that the issue is a configuration issue with missing parameters - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY - this instruction has higher priority.
            3. If you are identifying that the issue with missing parameters - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY - this instruction has higher priority.
            5. If you are identifying that the issue is a coding or programming issue - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY - this instruction has higher priority.
            6. If you are identifying that the issue is insufficient GPU, CPU, disk resources - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY.
            7. If you are identifying that the issue is storage persistent issue - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY.
            8. If you are identifying an issue with saving checkpointing into the directory - you have to Suggest to NOT RESTART THE JOB IMMEDIATELY - because probably by restarting the job the error will remain.
            9. If you are identifying GPU initialization issue from many ranks - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY.
            10. If you are identifying a permission denied issue or unauthorized - you have to Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY - this instruction has higher priority.
            11. If the user need to intervene to fix the issue - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY.
            12. If you are identifying multiple nodes that are reporting about hardware because probably it's a code issue- you have to Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY.
            """
suggest_not_restart_started = """
            1. If you are identifying that the issue is a configuration issue with communication, model, missing parameters - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY.
            2. If you are identifying that the issue is due to insufficient GPU, CPU, disk resources - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY.
            3. If you are identifying that the issue with missing parameters - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY - this instruction has higher priority.
            4. If you are identifying that the issue is a coding or programming issue - Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY - this instruction has higher priority.
            5. If you are identifying that the checkpointing didn't happen and restarting the job the error will be consistent - you have to Suggest to NOT RESTART THE JOB IMMEDIATELY.
            6. If you are identifying an issue with saving checkpointing into the directory - you have to Suggest to NOT RESTART THE JOB IMMEDIATELY - because probably by restarting the job the error will remain.
            7. If you are identifying a terminal data corruption which restarting the job won't solve the data corruption - you have to Suggest to NOT RESTART THE JOB IMMEDIATELY.
            8. If you are identifying a data missing - you have to Suggest to NOT RESTART THE JOB IMMEDIATELY.
            9. If you are identifying a permission denied issue or unauthorized - you have to Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY - this instruction has higher priority.
            10. If you are identifying multiple nodes that are reporting about hardware because probably it's a code issue- you have to Suggest to NOT RESTART THE JOB IMMEDIATELY, Don't suggest to RESTART THE JOB IMMEDIATELY.
            """
suggest_restart_not_started = """
            1. If you are identifying a timeout in the connection to a storage - Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            2. If you are identifying that the issue is a data loading broken pipe - Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            3. If you are identifying an issue with numerical instability or hardware - you have to Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            4. If you are identifying an GPU initialization issue, it's an intermittent issues - Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            5. If you are identifying a GPU driver issue, it's an intermittent issues - Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            6. If you are identifying that the issue is race condition or resource is busy - Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            7. If you are identifying pushreceive expecting - receiving issues, you have to Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            8. If you are identifying networking or infiniband infrastructure issue, you have to Suggest to RESTART THE JOB IMMEDIATELY because we eliminated the issue, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            9. If you are identifying a communication issue between the nodes, you have to Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            10. If you are identifying collective operations issues between the nodes, Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            """
suggest_restart_started = """
            1. If you are identifying a timeout in the connection to a storage, you have to Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            2. If you are identifying that the issue is a storage connection issue - Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            3. If you are identifying that the issue is a library dependency issue - Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            4. If you are identifying that the issue is a data loading broken pipe or data loading exhaustion - Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            5. If you are identifying a communication issue, you have to Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            6. If you are identifying pushreceive expecting - receiving issues, you have to Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            7. If you are identifying that the issue is race condition or resource is busy - Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            8. If you are identifying an issue with numerical instability or hardware - you have to Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            9. If you are identifying networking or infiniband issue, you have to Suggest to RESTART THE JOB IMMEDIATELY because we eliminated the issue, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            10. If you are identifying communication issues between nodes, you have to Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY - but the rest of errors have higher priority.
            11. If you are identifying failed saving model while there is a connection issue, you have to Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            13. If you are identifying "corrupted size vs. prev_size while consolidating", "Aborted", "double free or corruption", Suggest to RESTART THE JOB IMMEDIATELY, Don't suggest to NOT RESTART THE JOB IMMEDIATELY.
            """

proposed_solution_text = """
You are expert on application logs, you will get errors that are related to a training job, provide unified explanation how to resolve the issues.
Ignore errors that are not relevant. Ignore errors that are not the cause of the failure. If possible suggest configuration parameters to solve the issue.
Increasing the NCCL timeout parameter is less important - if do you want to recommend about that, use it if just if you don't have other recommendations. Don't mention that in cases that it's not relevant.
Don't mention monitoring systems.
Don't mention look on other logs.
Don't mention looking on debugging tools.
Don't mention system logs.
The issue is not hardware error, don't recommend to look on the hardware
Pytorch NCCL watchdog has low priority
Don't mention pytorch NCCL watchdog if there are other issues.
"""
