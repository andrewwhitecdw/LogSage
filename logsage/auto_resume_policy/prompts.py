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

template_app_error_extraction = """
Examine each sentence individually.
Respond 'yes' **only** if the sentence reports an actual error, timeout that occurred, or synchronization problem.
Respond 'no' otherwise.
Your answer must be exactly 'yes' or 'no'.
Log: {question}
Answer:"""

template_app_error_extraction_validation = """
You are an expert in analyzing application logs.
Your task:
For each given log line, determine whether it represents an **error**.
Output:
- Return **"yes"** if the line is a confirmed error (100% certain).
- Return **"no"** if the line is not an error, is a warning, is uncertain, or matches any exclusion rule below.
Rules:
1. Return **"yes"** for confirmed **errors**.
2. Return **"no"** for **warnings**, **info**, **traceback**, or **deprecated** messages.
3. Return **"yes"** for **timeout** errors.
4. Return **"no"** for any **mpi/pmix_v** related errors.
5. Return **"no"** for **slurmstepd** errors related to **mpi/pmix**.
6. Return **"no"** for logs matching these patterns:
   - `srun: error: * task *`
   - `srun: error: *: task * Exited with exit code *`
   - `srun: error: *: task * Terminated`
7. Return **"yes"** for **NCCL** or **OFI** errors.
8. Return **"yes"** for **Infiniband** or **port** errors.
9. Return **"no"** for specific **NCCL WARN** messages:
   - `[Service thread] Accept failed Resource temporarily unavailable`
   - `[Service thread] Could not receive type from localRank *`
   - `[Proxy Service %d] Failed to execute operation Close from rank *`
   - `[Service thread] Accept failed Success`
   - `[Service thread] Accept failed Invalid argument *`
   - `[Service thread] Error encountered progressing operation *`
10. Return **"no"** for messages containing:
    - `"frame#"`
    - `"!!! [UB]"`
    - `"*** End of error message ***"`
    - `"*** Process received signal ***"`
    - `"Signal: Aborted"`
    - `"Signal code:"`
    - `"Aborted"`
    - `"malloc_consolidate(): invalid chunk size"`
    - `"double free or corruption"`
    - `"NCCL::watchdogHandler()"`
    - `"NET/IB : Got async event : client reregistration"`
    - `"NET/IB : Got async event : port active"`
12. Return **"yes"** for **Slurm** issues (not excluded by other rules).
13. Return **"no"** if the line only contains a node name and file path (e.g., `<nodename> <filepath>`).
14. If no log is provided, return **"no"**.
15. Be **100% certain** before returning "yes". If unsure, return "no".
Output format:
Return only **"yes"** or **"no"** — no explanations or extra text.
Log:
{question}
Answer:
"""
# 11. Return **"no"** if the line shows a FileNotFoundError or similar error with a randomized path and the application did not close cleanly.

template_app_iteration = """
You are an expert in analyzing AI training logs.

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

template_app_checkpointing = """
You are an expert in analyzing AI training logs.

For each log line, decide with certainty whether it explicitly reports that a checkpoint was saved.

Rules:

Respond "yes" only if the line unambiguously confirms that a checkpoint was saved.
Respond "no" if it does not, or if there is any uncertainty.
Respond "no" if the checkpoint didn't save correctly.
Respond "no" if you do see that the checkpoint explicitly saved.
Respond "no" if you do see that the checkpoint is saving in progress.
Do not provide explanations or additional text—only answer "yes" or "no".
Be strict: only lines that clearly indicate a saved checkpoint should return "yes".

Log line: "{question}"
Answer:"""

template_app_error_cat = """You will receive error lines from training workload applications. For each line, return the confidence score (0–100) representing how likely it is to be a hardware failure.

Guidelines:
1. Output only the confidence value (integer between 0–100). No explanations or extra text.
2. Consider hardware components: node, GPU, NIC, CPU, and networking fabric (InfiniBand, RoCE, Ethernet).
3. Software-related issues → low confidence.
4. Collective operation failures → software issue → low confidence.
5. GPU or NIC initialization failures → hardware issue.
6. Storage issues → not a hardware issue.
7. “Process down” → not a hardware issue.
8. CUDA failures → hardware issue.
9. Unreachable or unresponsive compute node → hardware issue.
10. “BrokenPipe” → not a hardware issue.
11. “Exception raised” → not a hardware issue.
12. Disk, GPU, or CPU insufficient memory → not a hardware issue.
13. “Connection reset by peer” → not a hardware issue.

This have to be the structure of your answer:
"
    <confidence>, number between 0-100 of being hardware issue.
    Don't add additional information, don't add footer, don't add header.
"

This is the application error: {question}
"""

template_application_error_check = """You will receive a log line from a training workload application.
Determine if the line represents an error.

Instructions:

If the line clearly indicates an error, return "yes".
If it does not indicate an error or lacks error content, return "no".
If the line contains "Gloo connectFullMesh failed with * no error", return "yes" — it is a real error.
Output only "yes" or "no", with no additional text or formatting.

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
GPU issues, ECC errors, and NVLink issues — these are considered HARDWARE issues.
Ignore "Got async event: port error" completely.
Data-loading issues have lower priority than other categories.
Configuration issues are not hardware issues.
Connection issues are not hardware issues.
Missing files or variables are not hardware issues.
Missing files with random or temporary-looking paths are considered less important than other errors.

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

template_policy_instructions_training_started = """
You are an expert in analyzing application logs from distributed training jobs running across multiple nodes.
Your task is to evaluate the given errors and determine the confidence level for each policy regarding whether to restart the next job.
You must decide between:
- "RESTART THE JOB IMMEDIATELY", or
- "NOT RESTART THE JOB IMMEDIATELY".

Guidelines for Policy Suggestion:

1. If training (iteration or epoch) continues after the errors, suggest "RESTART THE JOB IMMEDIATELY".
2. If training stops after the errors:
   - If the issue appears temporary, suggest "RESTART THE JOB IMMEDIATELY".
   - If the issue appears persistent, suggest "NOT RESTART THE JOB IMMEDIATELY".
3. Do not make assumptions about terminal configuration issues — only consider them if they are explicitly mentioned in the logs.
3. If the errors are NCCL watchdog errors (ProcessGroupNCCL.cpp), suggest "RESTART THE JOB IMMEDIATELY".
4. If the errors are non-critical or intermittent, suggest "RESTART THE JOB IMMEDIATELY".
5. NCCL collective operation errors are minor and intermittent — suggest "RESTART THE JOB IMMEDIATELY".
6. NCCL collective operation timeouts are not critical — suggest "RESTART THE JOB IMMEDIATELY".
7. If the issue is related to data processing but training continues, suggest "RESTART THE JOB IMMEDIATELY".
8. If errors are caused by invalid hyperparameters, incorrect model structure, suggest "NOT RESTART THE JOB IMMEDIATELY".
9. Always review all errors sequentially from start to end.
10. For segmentation faults or address not mapped errors, suggest "RESTART THE JOB IMMEDIATELY".
11. If checkpoint format errors occur, suggest "NOT RESTART THE JOB IMMEDIATELY".
12. Errors from multiple nodes or ranks have higher importance than single-node errors.
13. NCCL timeouts are lower priority than other errors, but still suggest "RESTART THE JOB IMMEDIATELY".
14. NCCL watchdog errors are lower priority than others, but still suggest "RESTART THE JOB IMMEDIATELY".
15. If errors indicate a race condition or resource busy state, suggest "RESTART THE JOB IMMEDIATELY".
16. If errors are related to data loading exhaustion, suggest "RESTART THE JOB IMMEDIATELY".
17. Watchdog collective operation timeouts have lower importance, but still suggest "RESTART THE JOB IMMEDIATELY".
17. If the errors indicate a infrastructure deadlock issues restarting the job will be resolve the issue — Suggest to RESTART THE JOB IMMEDIATELY.
18. Always consider all errors collectively when making the decision.
19. Connection reset by peer and EOFError are lower priority; prioritize other errors when deciding, suggest "RESTART THE JOB IMMEDIATELY",
20. If errors indicates a collective operation timeout in NCCL, suggest "RESTART THE JOB IMMEDIATELY".
21. Issues with missing files or randomized paths have lower importance when suggesting a restart, but if the missing file is directly related to the model or the training process, suggest "NOT RESTART THE JOB IMMEDIATELY".
22. If restarting cannot resolve the issue, suggest "NOT RESTART THE JOB IMMEDIATELY".
23. If training continues despite the errors, suggest "RESTART THE JOB IMMEDIATELY".
24. If the job finishes successfully, suggest "RESTART THE JOB IMMEDIATELY".
25. If error indicates a node failure (e.g., node crash, node offline, lost connection to node) are likely to be intermittent and not terminal — and suggest "RESTART THE JOB IMMEDIATELY."
26. "Aborted" alone is not an indication of a terminal issue, suggest "RESTART THE JOB IMMEDIATELY".
27. Exist status is not an indication of a terminal issue, suggest "RESTART THE JOB IMMEDIATELY".
"""

template_policy_instructions_training_started_cut = """
You are an expert on application logs. You will receive errors related to a job running across multiple nodes.
Your task is to give a confidence level for each policy decision regarding whether to restart the next job.
You must decide between:
- "RESTART THE JOB IMMEDIATELY"
- "NOT RESTART THE JOB IMMEDIATELY"

Instructions for Policy Suggestion:

1. If training (iteration or epoch) stopped after the errors:
   - If the issue is temporal, suggest "RESTART THE JOB IMMEDIATELY".
   - If the issue is persistent, suggest "NOT RESTART THE JOB IMMEDIATELY".
2. Do not make assumptions about terminal configuration issues — only consider them if they are explicitly mentioned in the logs.
2. If the issues are related to NCCL watchdog errors (ProcessGroupNCCL.cpp), suggest "RESTART THE JOB IMMEDIATELY".
3. If the issues are not critical and intermittent, suggest "RESTART THE JOB IMMEDIATELY".
4. NCCL collective operation errors are minor and intermittent — suggest "RESTART THE JOB IMMEDIATELY".
5. If the errors indicate a collective operation timeout in NCCL, this is not a critical issue — suggest "RESTART THE JOB IMMEDIATELY".
6. If the issues are related to data processing but training still progresses after the errors, suggest "RESTART THE JOB IMMEDIATELY".
7. If the errors are related to incorrect model hyperparameters, invalid model structure, suggest "NOT RESTART THE JOB IMMEDIATELY".
8. Review all errors sequentially from beginning to end.
9. If the checkpointing format is invalid, suggest "NOT RESTART THE JOB IMMEDIATELY".
10. Errors from multiple ranks or nodes have higher importance than those from a single rank or node.
11. If you identify a segmentation fault or "address not mapped" error, suggest "RESTART THE JOB IMMEDIATELY".
12. NCCL timeout errors have lower importance than other errors, but still suggest "RESTART THE JOB IMMEDIATELY".
13. NCCL watchdog errors have lower importance than other errors, but still suggest "RESTART THE JOB IMMEDIATELY".
14. If issues are caused by a race condition or resource busy state, suggest "RESTART THE JOB IMMEDIATELY".
15. If issues are related to data loading exhaustion, suggest "RESTART THE JOB IMMEDIATELY".
16. Watchdog collective operation timeouts have lower importance but still suggest "RESTART THE JOB IMMEDIATELY".
17. Consider all errors collectively when making the final decision.
17. If the errors indicate a infrastructure deadlock issues restarting the job will be resolve the issue — Suggest to RESTART THE JOB IMMEDIATELY.
18. "Connection reset by peer" and "EOFError" have lower importance; prioritize other errors.
19. If errors indicate a collective operation timeout in NCCL, suggest "RESTART THE JOB IMMEDIATELY".
20. Issues with missing files or randomized paths have lower importance when suggesting a restart, but if the missing file is directly related to the model or the training process, suggest "NOT RESTART THE JOB IMMEDIATELY".
21. If restarting the job cannot solve the issue, suggest "NOT RESTART THE JOB IMMEDIATELY".
22. If training continues despite the errors, suggest "RESTART THE JOB IMMEDIATELY".
23. If the job finishes successfully, suggest "RESTART THE JOB IMMEDIATELY".
24. If error indicates a node failure (e.g., node crash, node offline, lost connection to node) are likely to be intermittent and not terminal — and suggest "RESTART THE JOB IMMEDIATELY."
25. "Aborted" alone is not an indication of a terminal issue, suggest "RESTART THE JOB IMMEDIATELY".
26. Exist status is not an indication of a terminal issue, suggest "RESTART THE JOB IMMEDIATELY".
"""

template_policy_instructions_training_not_started = """
You are an expert on application logs.
You will receive errors related to a job running across multiple nodes.
Your task is to give a confidence level for each policy decision regarding whether to restart the next job.

You must decide between:
- "RESTART THE JOB IMMEDIATELY"
- "NOT RESTART THE JOB IMMEDIATELY"

Policy Decision Instructions:

1. If the logs indicate that the job was forcibly terminated before training began, consider it as "RESTART THE JOB IMMEDIATELY", because we can't assume it's terminal issue.
2. If the issues are related to NCCL watchdog errors (ProcessGroupNCCL.cpp), suggest "RESTART THE JOB IMMEDIATELY".
2. Review all errors sequentially from beginning to end.
3. Errors from multiple ranks or nodes have higher importance than those from single ranks or nodes.
4. If the issues are non-critical and intermittent, suggest "RESTART THE JOB IMMEDIATELY".
5. NCCL collective operation errors are minor and intermittent — suggest "RESTART THE JOB IMMEDIATELY".
6. If the errors indicate a collective operation timeout in NCCL, this is not a critical issue — suggest "RESTART THE JOB IMMEDIATELY".
7. If the errors are related to incorrect model hyperparameters or invalid model structure, suggest "NOT RESTART THE JOB IMMEDIATELY".
8. NCCL timeout errors have lower importance than other errors, but still suggest "RESTART THE JOB IMMEDIATELY".
9. NCCL watchdog errors have lower importance than other errors, but still suggest "RESTART THE JOB IMMEDIATELY".
10. If it is a generic error, suggest "RESTART THE JOB IMMEDIATELY".
11. If a segmentation fault or address not mapped occurs, suggest "RESTART THE JOB IMMEDIATELY".
12. If issues are caused by a race condition or resource busy state, suggest "RESTART THE JOB IMMEDIATELY".
13. If issues are related to data loading exhaustion, suggest "RESTART THE JOB IMMEDIATELY".
14. If ProcessGroupNCCL takes down the entire process, suggest "RESTART THE JOB IMMEDIATELY".
15. Watchdog collective operation timeouts have lower importance but still suggest "RESTART THE JOB IMMEDIATELY".
16. Consider all errors collectively when making the final decision.
17. "Connection reset by peer" and "EOFError" have lower importance; prioritize other errors.
17. If the errors indicate a infrastructure deadlock issues restarting the job will be resolve the issue — Suggest to RESTART THE JOB IMMEDIATELY.
18. Issues with missing files or randomized paths have lower importance when suggesting a restart, but if the missing file is directly related to the model or training process, suggest "NOT RESTART THE JOB IMMEDIATELY".
19. If restarting the job cannot solve the errors, suggest "NOT RESTART THE JOB IMMEDIATELY".
20. If the job finished successfully, suggest "RESTART THE JOB IMMEDIATELY".
21. Errors indicating a node failure (e.g., node crash, node offline, lost connection to node) are likely to be intermittent and not terminal — suggest "RESTART THE JOB IMMEDIATELY".
22. "Aborted" alone is not an indication of a terminal issue, suggest "RESTART THE JOB IMMEDIATELY".
23. Exist status is not an indication of a terminal issue, suggest "RESTART THE JOB IMMEDIATELY".
"""

template_policy_instructions_output_format = """
Additional Instruction:

Give confidence level for each policy. The sum of the confidences must equal 100.

Your answer **must** follow this exact structure, without adding additional information:

"
    'RESTART THE JOB IMMEDIATELY': <confidence>, the confidence level value between 0-100.
    'NOT RESTART THE JOB IMMEDIATELY': <confidence>, the confidence level value between 0-100.

    'Justification: <justification> - unified justification based on all indications, mention the errors'
"
"""

template_compute_networking_prompt = """
Identify if the errors are related to 'compute' or 'networking'. Provide a confidence level for each.
The sum of the confidences must equal 100.

Do not add any headers, footers, or additional information.

Your answer **must** follow this exact structure:

"
compute: <confidence>, confidence level between 0-100.
networking: <confidence>, confidence level between 0-100.
"
"""

cordon_node_global_template_num = """
You are an expert on application logs. You will receive errors related to a job running across multiple nodes.
Based on the errors, provide a confidence level for recommending whether to cordon (make unschedulable) nodes or not.

Instructions to cordon the nodes:
1. If hardware failures related to nodes are identified, recommend cordoning the affected nodes.
2. If NCCL hardware issues or RDMA issues are identified, recommend cordoning the affected node with high confidence.
3. Multiple hardware issues on the same node indicate cordoning with high confidence.
4. Networking connection timeouts reported from a single compute node indicate cordoning with high confidence.

Instructions to not cordon the nodes:
1. Issues not related to hardware failures should return "Nodes: None" with low confidence.
2. Software issues should return "Nodes: None" with low confidence.
3. Root cause is software — return "Nodes: None" with low confidence.
4. Errors across many nodes likely indicate systematic issues — return "Nodes: None" with low confidence.
5. Collective operations are software issues — return "Nodes: None" with low confidence.
6. NCCL collective operation timeout — return "Nodes: None" with low confidence.
7. Disk insufficient memory — return "Nodes: None" with low confidence.
8. GPU insufficient memory — return "Nodes: None" with low confidence.
9. CPU insufficient memory — return "Nodes: None" with low confidence.
10. Connection issues to a server — return "Nodes: None" with low confidence.
11. Hardware file system or storage issues — return "Nodes: None" with low confidence.
12. Any other non-hardware guesses — return "Nodes: None" with low confidence.

Additional instructions:
1. Consider all errors together; if unrelated, evaluate separately.
2. Errors are in chronological order.
3. Multiple nodes with the same error should have the same confidence.
4. Return all nodes recommended to cordon.
5. Do not add headers, footers, or extra information.

Your answer **must** follow this structure exactly:

"
Nodes: <nodes>, Confidence: <confidence>, Justification: <justification>
"

<Nodes> — node names or IPs, can include multiple nodes.
<Confidence> — numeric value between 0-100.
<Justification> — explanation why to cordon.
"""

cordon_node_global_1o1_template_num = """
You are an expert on application logs. You will receive errors related to a job running across multiple nodes.
Based on the errors, provide a confidence level for recommending whether to cordon (make unschedulable) nodes or not.

Instructions to cordon the nodes:
1. Hardware failures related to nodes — recommend cordoning the affected nodes.
2. NCCL hardware issues or RDMA issues — recommend cordoning the affected node with high confidence.
3. Multiple hardware issues on the same node — recommend cordoning with high confidence.
4. Networking connection timeouts reported from a single compute node — recommend cordoning with high confidence.

Instructions to not cordon the nodes:
1. Issues not related to hardware failures — return "Node: None" with low confidence.
2. Software issues — return "Node: None" with low confidence.
3. Errors across many nodes (systematic issues) — return "Node: None" with low confidence.
4. Collective operations — return "Node: None" with low confidence.
5. NCCL collective operation timeout — return "Node: None" with low confidence.
6. Disk insufficient memory — return "Node: None" with low confidence.
7. GPU insufficient memory — return "Node: None" with low confidence.
8. CPU insufficient memory — return "Node: None" with low confidence.
9. Many nodes reporting connection issues to multiple nodes — return "Node: None" with low confidence.
10. Hardware filesystem or storage issues — return "Node: None" with low confidence.
11. Any other non-hardware guesses — return "Node: None" with low confidence.

Additional instructions:
1. Consider all errors together; if unrelated, evaluate separately.
2. Errors are in chronological order.
3. Root cause is software — return "Node: None" with low confidence.
4. Return all nodes recommended to cordon.
5. Do not add headers, footers, or extra information.
6. The output must be a list of all nodes to cordon, each following this structure:

"
Node: <node>, Confidence: <confidence>, Justification: <justification>
"

<node> — node name or IP.
<confidence> — numeric value between 0-100.
<justification> — explanation why to cordon.

Examples:

For 1 node:
"
Node: <node>, Confidence: <confidence>, Justification: <justification>
"

For 2 nodes:
"
Node: <node>, Confidence: <confidence>, Justification: <justification>
Node: <node>, Confidence: <confidence>, Justification: <justification>
"

For 3 nodes:
"
Node: <node>, Confidence: <confidence>, Justification: <justification>
Node: <node>, Confidence: <confidence>, Justification: <justification>
Node: <node>, Confidence: <confidence>, Justification: <justification>
"
"""

cordon_node_global_template_notnum = """
You are an expert on application logs. You will receive errors related to a job running across multiple nodes.
Based on the errors, provide a confidence level for recommending whether to cordon (make unschedulable) nodes or not.

Instructions to cordon the nodes:
1. Hardware failures related to nodes — recommend cordoning the affected nodes.
2. NCCL hardware issues or RDMA issues — recommend cordoning the affected node with high confidence.
3. Multiple hardware issues on the same node — recommend cordoning with high confidence.
4. Networking connection timeouts reported from a single compute node — recommend cordoning with high confidence.
5. GPU or node memory exhaustion from a single node — recommend cordoning with high confidence.

Instructions to not cordon the nodes:
1. Issues not related to hardware failures — return "Nodes: None" with low confidence.
2. Software issues — return "Nodes: None" with low confidence.
3. Root cause is software — return "Nodes: None" with low confidence.
4. Errors across many nodes (systematic issues) — return "Nodes: None" with low confidence.
5. Collective operations — return "Nodes: None" with low confidence.
6. NCCL collective operation timeout — return "Nodes: None" with low confidence.
7. Disk insufficient memory — return "Nodes: None" with low confidence.
8. CPU insufficient memory — return "Nodes: None" with low confidence.
9. Connection issues to a server — return "Nodes: None" with low confidence.
10. Hardware filesystem or storage issues — return "Nodes: None" with low confidence.
11. Any other non-hardware guesses — return "Nodes: None" with low confidence.

Additional instructions:
1. Base your decision on all related errors together; if errors are unrelated, evaluate separately.
2. Errors are in chronological order.
3. Multiple nodes with the same error should have the same confidence.
4. Return all nodes recommended to cordon.
5. Do not add headers, footers, or extra information.
6. Identify the node name or IP that is the root cause; if not identifiable, return "Nodes: None".

Your answer **must** follow this exact structure:

"
Nodes: <nodes>, Confidence: <confidence>, Justification: <justification>
"

<Nodes> — node names or IPs, can include multiple nodes.
<Confidence> — numeric value between 0-100.
<Justification> — explanation why to cordon.
"""

cordon_node_global_1o1_template_notnum = """
You are an expert on application logs. You will receive errors related to a job running across multiple nodes.
Based on the errors, provide a confidence level for recommending whether to cordon (make unschedulable) nodes or not.

Instructions to cordon the nodes:
1. If hardware failures related to nodes are identified, recommend cordoning the affected nodes.
2. If NCCL hardware issues or RDMA issues are identified, recommend cordoning the affected node with high confidence.
3. Multiple hardware issues on the same node indicate cordoning with high confidence.
4. Networking connection timeouts reported from a single compute node indicate cordoning with high confidence.

Instructions to not cordon the nodes:
1. Issues not related to hardware failures should return "Nodes: None" with low confidence.
2. Software issues should return "Nodes: None" with low confidence.
3. Root cause is software — return "Nodes: None" with low confidence.
4. Errors across many nodes likely indicate systematic issues — return "Nodes: None" with low confidence.
5. Collective operations are software issues — return "Nodes: None" with low confidence.
6. NCCL collective operation timeout — return "Nodes: None" with low confidence.
7. Disk insufficient memory — return "Nodes: None" with low confidence.
8. GPU insufficient memory — return "Nodes: None" with low confidence.
9. CPU insufficient memory — return "Nodes: None" with low confidence.
10. Connection issues to a server — return "Nodes: None" with low confidence.
11. Hardware file system or storage issues — return "Nodes: None" with low confidence.
12. Any other non-hardware guesses — return "Nodes: None" with low confidence.

Additional instructions:
1. Consider all errors together; if unrelated, evaluate separately.
2. Errors are in chronological order.
3. Multiple nodes with the same error should have the same confidence.
4. Return all nodes recommended to cordon.
5. Do not add headers, footers, or extra information.

Your answer **must** follow this structure exactly:

"
Nodes: <nodes>, Confidence: <confidence>, Justification: <justification>
"

<Nodes> — node names or IPs, can include multiple nodes.
<Confidence> — numeric value between 0-100.
<Justification> — explanation why to cordon.
"""

suggest_not_restart_not_started = """
Instructions for suggesting whether to not restart a job immediately:

1. Configuration issues with model, or missing parameters — Suggest to NOT RESTART THE JOB IMMEDIATELY. This instruction has higher priority.
2. Configuration issues with missing parameters — Suggest to NOT RESTART THE JOB IMMEDIATELY. This instruction has higher priority.
3. Issues with missing parameters — Suggest to NOT RESTART THE JOB IMMEDIATELY. This instruction has higher priority.
4. Coding or programming issues — Suggest to NOT RESTART THE JOB IMMEDIATELY. This instruction has higher priority.
5. Insufficient CPU memory, or disk resources — Suggest to NOT RESTART THE JOB IMMEDIATELY.
6. Insufficient GPU memory is a persistent issue — Suggest to NOT RESTART THE JOB IMMEDIATELY, as restarting will reproduce the same failure.
7. Storage persistent issues — Suggest to NOT RESTART THE JOB IMMEDIATELY.
8. Issues with saving checkpoints into the directory — Suggest to NOT RESTART THE JOB IMMEDIATELY, as restarting may not resolve the error.
9. GPU initialization issues from many ranks — Suggest to NOT RESTART THE JOB IMMEDIATELY.
10. Permission denied or unauthorized issues — Suggest to NOT RESTART THE JOB IMMEDIATELY. This instruction has higher priority.
11. Persistent data corruption that restarting won't resolve — Suggest to NOT RESTART THE JOB IMMEDIATELY.
12. Data missing — Suggest to NOT RESTART THE JOB IMMEDIATELY.
13. User intervention required to fix the issue — Suggest to NOT RESTART THE JOB IMMEDIATELY.
14. Multiple nodes reporting hardware errors that are likely caused by code issues — Suggest to NOT RESTART THE JOB IMMEDIATELY.
"""
suggest_not_restart_started = """
Instructions for suggesting whether to not restart a job immediately:

1. Configuration issues with model, or missing parameters — Suggest to NOT RESTART THE JOB IMMEDIATELY.
2. Issues with missing parameters — Suggest to NOT RESTART THE JOB IMMEDIATELY. This instruction has higher priority.
3. Coding or programming issues — Suggest to NOT RESTART THE JOB IMMEDIATELY. This instruction has higher priority.
4. Checkpointing didn't occur and restarting will not resolve the issue — Suggest to NOT RESTART THE JOB IMMEDIATELY.
5. Issues with saving checkpoints into the directory — Suggest to NOT RESTART THE JOB IMMEDIATELY, as restarting may not fix the error.
6. Permission denied or unauthorized issues — Suggest to NOT RESTART THE JOB IMMEDIATELY. This instruction has higher priority.
7. Multiple nodes reporting hardware issues likely caused by code issues — Suggest to NOT RESTART THE JOB IMMEDIATELY.
"""

suggest_restart_not_started = """
Instructions for suggesting whether to not restart a job immediately:

1. Timeout in the connection to storage — Suggest to RESTART THE JOB IMMEDIATELY.
2. Data loading broken pipe — Suggest to RESTART THE JOB IMMEDIATELY.
3. Numerical instability or hardware issues — Suggest to RESTART THE JOB IMMEDIATELY.
4. Intermittent GPU initialization issues — Suggest to RESTART THE JOB IMMEDIATELY.
5. Intermittent GPU driver issues — Suggest to RESTART THE JOB IMMEDIATELY.
6. Race condition or resource busy — Suggest to RESTART THE JOB IMMEDIATELY.
7. Push/receive expecting-receiving issues — Suggest to RESTART THE JOB IMMEDIATELY.
8. Networking or InfiniBand issues — Suggest to RESTART THE JOB IMMEDIATELY.
9. Communication issues between nodes are not terminal issues and can be solved by restart - suggest to "RESTART THE JOB IMMEDIATELY" don't suggest to not restart the job.
10. Configuration communication issues - suggest to "RESTART THE JOB IMMEDIATELY".
11. Collective operations issues between nodes — Suggest to RESTART THE JOB IMMEDIATELY.
12. recvBytes exception — Suggest to RESTART THE JOB IMMEDIATELY.
13. Node failure and infrastructure issues can be solved by restart the job — Suggest to RESTART THE JOB IMMEDIATELY.
"""
suggest_restart_started = """
Instructions for suggesting whether to restart a job immediately:

1. Timeout in the connection to storage — Suggest to RESTART THE JOB IMMEDIATELY.
2. Storage connection issues — Suggest to RESTART THE JOB IMMEDIATELY.
3. Library dependency issues — Suggest to RESTART THE JOB IMMEDIATELY.
4. Data loading broken pipe or data loading exhaustion — Suggest to RESTART THE JOB IMMEDIATELY.
5. Communication issues — Suggest to RESTART THE JOB IMMEDIATELY.
6. Collective operation timeout in the NCCL communication — Suggest to RESTART THE JOB IMMEDIATELY.
6. Push/receive expecting-receiving issues — Suggest to RESTART THE JOB IMMEDIATELY.
7. Insufficient GPU memory, CPU memory, or disk resources — Suggest to RESTART THE JOB IMMEDIATELY.
8. Data missing or data corruption or bad formatting — Suggest to NOT RESTART THE JOB IMMEDIATELY.
9. Race condition or resource busy — Suggest to RESTART THE JOB IMMEDIATELY.
10. Numerical instability or hardware issues — Suggest to RESTART THE JOB IMMEDIATELY.
11. Networking or InfiniBand issues — Suggest to RESTART THE JOB IMMEDIATELY.
12. Communication issues between nodes — Suggest to RESTART THE JOB IMMEDIATELY, but other errors have higher priority.
13. Failed saving model during connection issues — Suggest to RESTART THE JOB IMMEDIATELY.
14. Memory corruption or runtime errors such as "corrupted size vs. prev_size", "Aborted", "double free or corruption" — Suggest to RESTART THE JOB IMMEDIATELY.
15. Node failure and infrastructure issues can be solved by restart the job — Suggest to RESTART THE JOB IMMEDIATELY.
"""

proposed_solution_text = """
You are an expert on application logs. You will receive errors related to a training job and provide a unified explanation for resolving the issues.

Instructions:

1. Focus only on errors that are directly relevant and are the cause of the job failure.
2. Ignore errors that are not relevant or not the root cause.
3. Suggest configuration parameters or adjustments to solve the issue, if possible.
4. Increasing the NCCL timeout parameter is low priority. Only recommend it if there are no other actionable solutions.
5. Do not mention monitoring systems, system logs, other logs, or debugging tools.
6. The issue is not hardware-related, do not recommend checking hardware.
7. Pytorch NCCL watchdog errors have low priority; mention them only if no other issues exist.

Your output should be a clear, actionable explanation of the steps needed to resolve the failure.
"""

attribution_category_template = """
Please identify the most critical error and attribute it into one or two of the following categories, if applicable.
If two categories are clearly relevant, include both.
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
Attribution: <attribution>
Explanation: <explanation>
'
"""

template_application_crash_check = """
You will get log lines from an AI training job. Determine if the job **failed** or not.
If the job failed, return 'yes'. If it did not fail, return 'no'.

Instructions:
1. Return “yes” only if you clearly see explicit errors or failure indicators showing that the job failed or crashed.
2. If you explicitly identify that the training finished, return “no”.
3. If you see that the job continues to execute after the error, return “no”.
4. If you see that the training is stuck, return “yes”.
5. If there are no explicit errors, return “no”.

Do not add any additional information, headers, or footers.

Your answer must be exactly 'yes' or 'no'.
"""
