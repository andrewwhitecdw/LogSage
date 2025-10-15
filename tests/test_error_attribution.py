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

import unittest

from logsage.auto_resume_policy.attribution_classes import AppLogs, FakeListLLM, LRUCache
from logsage.auto_resume_policy.consts import BATCH_WIDTH, POLICIES
from logsage.auto_resume_policy.error_attribution import (
    categorize_errors,
    get_cordon_nodes,
    get_first_strings,
    get_proposed_solution_policies,
)
from logsage.auto_resume_policy.error_extraction import *
from logsage.auto_resume_policy.log_sage import (
    append_logs,
    generate_attribution_id,
    get_attribution_from_attribution_id,
    get_attribution_from_logs,
)
from logsage.auto_resume_policy.utils import (
    add_spaces_around_punctuation,
    convert_hex_to_special_token,
    convert_long_words_to_special_token,
    convert_numbers_to_token,
    convert_only_numbers_to_token,
    create_batches_long,
    get_templating,
)


class TestLLMOutput(unittest.TestCase):
    # -------------- STOP tests -------------- #

    def test_auto_resume_disk_full(self):
        """Test if the resume-policy for disk-full"""
        # Random responses sent by the LLM
        fake_llm = FakeListLLM(
            batch_responses=[],
            invoke_response=[
                """
                            'RESTART THE JOB IMMEDIATELY': 0
                            'NOT RESTART THE JOB IMMEDIATELY': 100
                            """,
                "",
                "",
            ],
        )

        training_started = "JOB NOT STARTED"
        application_errors_list_iteration = []
        application_errors_list = [
            "1199: ERROR:megatron.core.dist_checkpointing.strategies.filesystem_async:Local process 1 encountered an error: [Errno 122] Disk quota exceeded",
            "183: ERROR:megatron.core.dist_checkpointing.strategies.filesystem_async:Local process 1 encountered an error: [enforce fail at inline_container.cc:603] . unexpected pos 448 vs 342",
            "3071: Exception in thread Thread-2:",
        ]
        application_patterns_list = get_templating(application_errors_list)
        for i in range(len(application_errors_list)):
            application_errors_list_iteration.append((application_errors_list[i], application_patterns_list[i], i))

        app_data = ApplicationData(
            application_errors_list_full=[],
            application_errors_list_unique=[],
            tm_text_unique="",
            finished=False,
            application_errors_list_iteration=application_errors_list_iteration,
            traceback_dict={},
            training_started=training_started,
            iteration_patterns=[],
            checkpoint_saved=True,
        )

        result = get_proposed_solution_policies(
            fake_llm,
            POLICIES,
            app_data,
        )

        self.assertEqual("DONT RESTART" in result[0], True)

    def test_auto_resume_cuda_multiprocessing(self):
        """Test if the resume-policy for cuda-multiprocessing"""
        # Random responses sent by the LLM
        fake_llm = FakeListLLM(
            batch_responses=[],
            invoke_response=[
                """
                            'RESTART THE JOB IMMEDIATELY': 0
                            'NOT RESTART THE JOB IMMEDIATELY': 100
                            """,
                "",
                "",
            ],
        )

        training_started = "JOB NOT STARTED"
        application_errors_list_iteration = []
        application_errors_list = [
            "6: s=MATMUL_CONFIGS + get_configs_nv_sm90(),\n  File &quot;/usr/local/lib/python3.10/dist-packages/transformer_engine/pytorch/experimental/fp8_gemm.py&quot;, line 138, in get_configs_nv_sm90\n    if get_nv_device_compute_capability() < 90:\n  File &quot;/usr/local/lib/python3.10/dist-packages/transformer_engine/pytorch/experimental/fp8_gemm.py&quot;, line 33, in get_nv_device_compute_capability\n    device_id = torch.cuda.current_device()\n  File &quot;/usr/local/lib/python3.10/dist-packages/torch/cuda/__init__.py&quot;, line 936, in current_device\n    _lazy_init()\n  File &quot;/usr/local/lib/python3.10/dist-packages/torch/cuda/__init__.py&quot;, line 301, in _lazy_init\n    raise RuntimeError(\nRuntimeError: Cannot re-initialize CUDA in forked subprocess. To use CUDA with multiprocessing, you must use the 'spawn' start method\n\n\nSet TORCH_LOGS=&quot;+dynamo&quot; and TORCHDYNAMO_VERBOSE=1 for more information\n\n\nYou can suppress this exception and fall back to eager by setting:\n    import torch._dynamo\n    torch._dynamo.config.suppress_errors = True\n"
        ]
        application_patterns_list = get_templating(application_errors_list)
        for i in range(len(application_errors_list)):
            application_errors_list_iteration.append((application_errors_list[i], application_patterns_list[i], i))

        app_data = ApplicationData(
            application_errors_list_full=[],
            application_errors_list_unique=[],
            tm_text_unique="",
            finished=False,
            application_errors_list_iteration=application_errors_list_iteration,
            traceback_dict={},
            training_started=training_started,
            iteration_patterns=[],
            checkpoint_saved=True,
        )

        result = get_proposed_solution_policies(
            fake_llm,
            POLICIES,
            app_data,
        )

        self.assertEqual("DONT RESTART" in result[0], True)

    def test_auto_resume_checkpoint_exception(self):
        """Test if the resume-policy for checkpointing exception"""
        # Random responses sent by the LLM
        fake_llm = FakeListLLM(
            batch_responses=[],
            invoke_response=[
                """
                    'RESTART THE JOB IMMEDIATELY': 0
                    'NOT RESTART THE JOB IMMEDIATELY': 100
                    """,
                "",
                "",
            ],
        )

        training_started = "JOB NOT STARTED"
        application_errors_list_iteration = []
        application_errors_list = [
            "501: [rank501]: ValueError: Size mismatch between saved torch.Size([16384]) and current: torch.Size([9216]) for mm_projector.projector.1.bias",
            "236: [rank236]: ValueError: Size [rank235]: Traceback (most recent call last):",
            "235: [rank235]:   File /usr/local/lib/python3.12/dist-packages/torch/distributed/checkpoint/utils.pymismatch between saved torch.Size([16384]) and current: torch.Size([9216]) for mm_projector.projector.1.bias",
            "266: [rank266]: ValueError: Size mismatch between saved torch.Size([16384]) and current: torch.Siz[rank270]:     local_plan = planner.create_local_plan()",
            "456: [rank456]:            ^^]: ValueError: Size mismatch between saved torch.Size([16384]) and current: torch.Size([9216]) for mm_projector.projector.1.bias",
            "457: [rank457]: ValueError: Size mismatch between saved torch.Size([16384]) and current: torch.Siz12/dist-packages/torch/distributed/checkpoint/utils.py",
            "457: [rank457]:   File /usr/loca]: ValueError: Size mismatch between saved torch.Size([16384]) and current: torch.Size([9216]) for mm_projector.projector.1.bias",
            "196: [rank196]: ValueError: Size mismatch between saved torch.Size([16384]) and current: torch.Size^^^^^^^^^^^^^^^",
            "163: [rank163]: ValueError: Size mismatch between saved torch.Size([16384]) and current: [rank167]:   File /usr/local/lib/python3.12/dist-packages/torch/distributed/checkpoint/default_planner.py",
            "397: [rank397]: torch.distributed.checkpoint.api.CheckpointException: CheckpointException ranks:dict_keys([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 3ted/checkpoint/logger.py",
        ]
        application_patterns_list = get_templating(application_errors_list)
        for i in range(len(application_errors_list)):
            application_errors_list_iteration.append((application_errors_list[i], application_patterns_list[i], i))

        app_data = ApplicationData(
            application_errors_list_full=[],
            application_errors_list_unique=[],
            tm_text_unique="",
            finished=False,
            application_errors_list_iteration=application_errors_list_iteration,
            traceback_dict={},
            training_started=training_started,
            iteration_patterns=[],
            checkpoint_saved=True,
        )

        result = get_proposed_solution_policies(
            fake_llm,
            POLICIES,
            app_data,
        )

        self.assertEqual("DONT RESTART" in result[0], True)

    def test_auto_resume_permission_error(self):
        """Test if the resume-policy for permission error"""
        # Random responses sent by the LLM
        fake_llm = FakeListLLM(
            batch_responses=[],
            invoke_response=[
                """
            'RESTART THE JOB IMMEDIATELY': 0
            'NOT RESTART THE JOB IMMEDIATELY': 100
            """,
                "",
                "",
            ],
        )

        training_started = "JOB NOT STARTED"
        application_errors_list_iteration = []
        application_errors_list = [
            "0: PermissionError: [Errno 13] Permission denied: '/lustre/fsw/portfolios/llmservice/users/chengyud/runs/pretraining/data-quality-7b-code-1T-mixing-1/checkpoints/progress.txt'",
            "379: [rank379]:[E ProcessGroupNCCL.cpp:754] [Rank 379] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=4, OpType=ALLREDUCE, NumelIn=1, NumelOut=1, Timeout(ms)=3600000) ran for 3600016 milliseconds before timing out.",
            "379: [rank379]:[E ProcessGroupNCCL.cpp:1282] [Rank 379] NCCL watchdog thread terminated with exception: [Rank 379] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=4, OpType=ALLREDUCE, NumelIn=1, NumelOut=1, Timeout(ms)=3600000) ran for 3600016 milliseconds before timing out.",
            "379: Exception raised from checkTimeout at /opt/pytorch/pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp:756 (most recent call first):",
            "379: terminate called after throwing an instance of 'c10::DistBackendError'",
            "379:   what():  [Rank 379] NCCL watchdog thread terminated with exception: [Rank 379] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=4, OpType=ALLREDUCE, NumelIn=1, NumelOut=1, Timeout(ms)=3600000) ran for 3600016 milliseconds before timing out.",
        ]
        application_patterns_list = get_templating(application_errors_list)
        for i in range(len(application_errors_list)):
            application_errors_list_iteration.append((application_errors_list[i], application_patterns_list[i], i))

        app_data = ApplicationData(
            application_errors_list_full=[],
            application_errors_list_unique=[],
            tm_text_unique="",
            finished=False,
            application_errors_list_iteration=application_errors_list_iteration,
            traceback_dict={},
            training_started=training_started,
            iteration_patterns=[],
            checkpoint_saved=True,
        )

        result = get_proposed_solution_policies(
            fake_llm,
            POLICIES,
            app_data,
        )

        self.assertEqual("DONT RESTART" in result[0], True)

    # -------------- RESTART tests -------------- #

    def test_auto_resume_pushrecv(self):
        """Test if the resume-policy for pushrecv"""
        # Random responses sent by the LLM
        fake_llm = FakeListLLM(
            batch_responses=[],
            invoke_response=[
                """
            'RESTART THE JOB IMMEDIATELY': 100
            'NOT RESTART THE JOB IMMEDIATELY': 0
            """,
                "",
                "",
            ],
        )

        training_started = "JOB NOT STARTED"
        application_errors_list_iteration = []
        application_errors_list = [
            "1167: [userbuffers.cu:kuserbuffers_pushrecv:2081] pushrecv [grank dst:1167 global src:1166][nvrank(GPU) dst: 7 src: 6] : expected 748926, observed 748925",
            "78: [userbuffers.cu:kuserbuffers_pushrecv:2084] pushrecv: CE deadlock DETECTED: 748925 (ce_start) != 748924 (ce_end)",
            "283: [userbuffers.cu:userbuffers_fp16_sum_inplace_gpu_mc_rs_oop:643] [3] Reduce-scatter: SM 8 [0]:expecting 1637141 got 1637140",
            "1355: [rank1355]:[E ProcessGroupNCCL.cpp:754] [Rank 3] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=77147, OpType=_ALLGATHER_BASE, NumelIn=16777216, NumelOut=67108864, Timeout(ms)=3600000) ran for 3600112 milliseconds before timing out.",
            "1355: [rank1355]:[E ProcessGroupNCCL.cpp:1282] [Rank 3] NCCL watchdog thread terminated with exception: [Rank 3] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=77147, OpType=_ALLGATHER_BASE, NumelIn=16777216, NumelOut=67108864, Timeout(ms)=3600000) ran for 3600112 milliseconds before timing out.",
            "1355: Exception raised from checkTimeout at /opt/pytorch/pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp:756 (most recent call first):",
            "1355: terminate called after throwing an instance of 'c10::DistBackendError'",
            "1355:   what():  [Rank 3] NCCL watchdog thread terminated with exception: [Rank 3] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=77147, OpType=_ALLGATHER_BASE, NumelIn=16777216, NumelOut=67108864, Timeout(ms)=3600000) ran for 3600112 milliseconds before timing out.",
        ]
        application_patterns_list = get_templating(application_errors_list)
        for i in range(len(application_errors_list)):
            application_errors_list_iteration.append((application_errors_list[i], application_patterns_list[i], i))

        app_data = ApplicationData(
            application_errors_list_full=[],
            application_errors_list_unique=[],
            tm_text_unique="",
            finished=False,
            application_errors_list_iteration=application_errors_list_iteration,
            traceback_dict={},
            training_started=training_started,
            iteration_patterns=[],
            checkpoint_saved=True,
        )

        result = get_proposed_solution_policies(
            fake_llm,
            POLICIES,
            app_data,
        )

        self.assertEqual("DONT RESTART" in result[0], False)
        self.assertEqual("RESTART" in result[0], True)

    def test_auto_resume_data_loader_segmentation_fault(self):
        """Test if the resume-policy for segmentation fault"""
        # Random responses sent by the LLM
        fake_llm = FakeListLLM(
            batch_responses=[],
            invoke_response=[
                """
            'RESTART THE JOB IMMEDIATELY': 100
            'NOT RESTART THE JOB IMMEDIATELY': 0
            """,
                "",
                "",
            ],
        )

        training_started = "JOB NOT STARTED"
        application_errors_list_iteration = []
        application_errors_list = [
            "ERROR: Unexpected segmentation fault encountered in worker.",
            "2025-03-13 02:23:37.081 | ERROR    | __main__:<module>:145 - An error has been caught in function '<module>', process 'MainProcess' (2832265), thread 'MainThread' (23456244167808):",
            "_error_if_any_worker_fails()",
            "RuntimeError: DataLoader worker (pid 2862596) is killed by signal: Segmentation fault.",
            "The above exception was the direct cause of the following exception:",
            "raise RuntimeError(",
            "RuntimeError: DataLoader worker (pid(s) 2862596) exited unexpectedly",
            "0: [rank0]: RuntimeError: DataLoader worker (pid 2862596) is killed by signal: Segmentation fault.",
            "0: [rank0]: The above exception was the direct cause of the following exception:",
            "0: [rank0]: RuntimeError: DataLoader worker (pid(s) 2862596) exited unexpectedly",
        ]
        application_patterns_list = get_templating(application_errors_list)
        for i in range(len(application_errors_list)):
            application_errors_list_iteration.append((application_errors_list[i], application_patterns_list[i], i))

        app_data = ApplicationData(
            application_errors_list_full=[],
            application_errors_list_unique=[],
            tm_text_unique="",
            finished=False,
            application_errors_list_iteration=application_errors_list_iteration,
            traceback_dict={},
            training_started=training_started,
            iteration_patterns=[],
            checkpoint_saved=True,
        )

        result = get_proposed_solution_policies(
            fake_llm,
            POLICIES,
            app_data,
        )

        self.assertEqual("DONT RESTART" in result[0], False)
        self.assertEqual("RESTART" in result[0], True)

        # -------------- SHUFFLE tests -------------- #

    def test_auto_resume_connection_timeout(self):
        """Test if the resume-policy for connection timeout"""
        fake_llm = FakeListLLM(
            batch_responses=[],
            invoke_response=[
                """
            'RESTART THE JOB IMMEDIATELY': 100
            'NOT RESTART THE JOB IMMEDIATELY': 0
            """,
                "",
                "",
            ],
        )

        training_started = "JOB NOT STARTED"
        application_errors_list_iteration = []
        application_errors_list = [
            "7: [02-28 01:35:52|WARNING|imaginaire/datasets/webdataset/utils/stream.py:97:read] [RANK 7][read] URLLib3ProtocolError: ('Connection broken: IncompleteRead(156226 bytes read, 17854 more expected)', IncompleteRead(156226 bytes read, 17854 more expected)) nv-cosmos-zu-videos-sensitive/pretrainvideo_202411/v0/resolution_720/aspect_ratio_1_1/frames_1024_inf/metas/part_000000/000054.tar retry: 0 / 10",
            "[02-28 01:36:43|WARNING|imaginaire/datasets/webdataset/utils/stream.py:97:read] [RANK 11][read] URLLib3ProtocolError: ('Connection broken: IncompleteRead(69187 bytes read, 22973 more expected)', IncompleteRead(69187 bytes read, 22973 more expected)) nv-cosmos-zu-videos-sensitive/largter: 122/200 | Loss: -13.0625 | Time: 6.36s",
            "[02-28 01:39:43|WARNING|imaginaire/datasets/webdataset/utils/stream.py:92:read] [RANK 15][read] URLLib3ReadTimeoutError: AWSHTTPSConnectionPool(host='s3.amazonaws.com', port=443): Read timed out. nv-cosmos-zu-videos-sensitive/pretrainvideo_202411/v0/resolution_720/aspect_ratio_16_9/frames_256_1023/metas/part_000017/000919.tar retry: 0 / 10",
            ":14|WARNING|imaginaire/datasets/webdataset/utils/stream.py:97:read] [RANK 9][read] URLLib3ProtocolError: ('Connection broken: IncompleteRead(69186 bytes read, 84414 more expected)', IncompleteRead(69186 bytes read, 84414 more expected)) nv-cosmos-zu-videos-sensitive/pretrainvideo_202411/v0/resolution_720/aspect_ratio_16_9/frames_256_1023/metas/part_000112/000312.tar retry: 0 / 10",
            "15: [02-28 01:39:43|WARNING|imaginaire/datasets/webdataset/utils/stream.py:92:read] [RANK 15][read] URLLib3ReadTimeoutError: AWSHTTPSConnectionPool(host='s3.amazonaws.com', port=443): Read timed out. nv-cosmos-zu-videos-sensitive/pretrainvideo_202411/v0/resolution_720/aspect_ratio_16_9/frames_256_1023/metas/part_000017/000919.tar retry: 0 / 10",
            "12: [02-28 01:45:04|WARNING|imaginaire/datasets/webdataset/utils/stream.py:92:read] [RANK 12][read] URLLib3ReadTimeoutError: AWSHTTPSConnectionPool(host='s3.amazonaws.c/usr/local/lib/python3.10/dist-packages/webdataset/handlers.py:34: UserWarning: ValueError('a must be greater than 0 unless no samples are taken')",
            "d, 129470 more expected)', IncompleteRead(382530 bytes read, 129470 more expected)) nv-cosmos-zu-videos-sensitive/pretrainvideo_202411/v0/resolution_720/aspect_ratio_4_3/frames_121_255/metas/part_000015/000013.tar retry: 0 / 10",
        ]
        application_patterns_list = get_templating(application_errors_list)
        for i in range(len(application_errors_list)):
            application_errors_list_iteration.append((application_errors_list[i], application_patterns_list[i], i))

        app_data = ApplicationData(
            application_errors_list_full=[],
            application_errors_list_unique=[],
            tm_text_unique="",
            finished=False,
            application_errors_list_iteration=application_errors_list_iteration,
            traceback_dict={},
            training_started=training_started,
            iteration_patterns=[],
            checkpoint_saved=True,
        )

        result = get_proposed_solution_policies(
            fake_llm,
            POLICIES,
            app_data,
        )

        self.assertEqual("DONT RESTART" in result[0], False)
        self.assertEqual("RESTART" in result[0], True)

    def test_auto_resume_ibv_modify_qp(self):
        """Test the shuffling for ibv_modify_qp"""
        fake_llm = FakeListLLM(
            batch_responses=[
                ["80", "80", "80", "0", "80", "20", "20", "80", "80", "20", "80", "80", "80", "30", "0", "0"],
                [],
            ],
            invoke_response=[
                """'compute: 0,
                networking: 100.'""",
                """Nodes: node52, Confidence: 100, Justification: Multiple NCCL hardware issues on the same node, including connection timed out, socket progress connection closed by remote peer, and socket recv failed, indicating a hardware problem with node52.""",
                """Based on the provided errors, I recommend cordoning node52.
                             Node: node52, Confidence: 100, Justification: The errors indicate a hardware issue related to the InfiniBand connection, specifically a connection timed out error, which is a common issue with InfiniBand hardware. The repeated errors on node52 suggest a hardware problem with this node.""",
            ],
        )

        training_started = "JOB NOT STARTED"
        application_errors_list_iteration = []
        application_errors_list = [
            "419: pool1-0281:115540:117448 [3] misc/ibvwrap.cc:206 NCCL WARN Call to ibv_modify_qp failed with error Connection timed out errno 110",
            "417: torch.distributed.DistBackendError: NCCL error in: /opt/pytorch/pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp:1727, unhandled system error (run with NCCL_DEBUG=INFO for details), NCCL version 2.19.4",
            "417: ncclSystemError: System call (e.g. socket, malloc) or external library call failed or device error.",
            "417: Last error:",
            "417: Call to ibv_modify_qp failed with error Connection timed out errno 110",
            "417: pool1-0281:115538:117450 [1] proxy.cc:1535 NCCL WARN [Proxy Service 417] Failed to execute operation Connect from rank 418, retcode 3",
            "418: pool1-0281:115539:117267 [2] misc/socket.cc:50 NCCL WARN socketProgress: Connection closed by remote peer pool1-0281.cm.cluster<51265>",
            "418: torch.distributed.DistBackendError: NCCL error in: /opt/pytorch/pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp:1727, remote process exited or there was a network error, NCCL version 2.19.4",
            "418: ncclRemoteError: A call failed possibly due to a network error or a remote process exiting prematurely.",
            "418: socketProgress: Connection closed by remote peer pool1-0281.cm.cluster<51265>",
            "419: pool1-0281:115540:117317 [3] proxy.cc:1150 NCCL WARN Socket recv failed while polling for opId=0x155160992520",
            "419: torch.distributed.DistBackendError: NCCL error in: /opt/pytorch/pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp:1727, internal error - please report this issue to the NCCL developers, NCCL version 2.19.4",
            "419: ncclInternalError: Internal check failed.",
            "419: Socket recv failed while polling for opId=0x155160992520",
            "425: pool1-0490:1054918:1056727 [1] misc/socket.cc:30 NCCL WARN socketProgressOpt: Call to recv from 10.49.195.99<39356> failed : Connection reset by peer",
            "425: socketProgressOpt: Call to recv from 10.49.195.99<39356> failed : Connection reset by peer",
        ]
        application_patterns_list = get_templating(application_errors_list)
        for i in range(len(application_errors_list)):
            application_errors_list_iteration.append((application_errors_list[i], application_patterns_list[i], i))
        uniques, patterns = get_first_strings(application_errors_list_iteration)
        # Find cordon nodes
        app_data = ApplicationData(
            application_errors_list_full=application_errors_list_iteration,
            application_errors_list_unique=uniques,
            tm_text_unique="",
            finished=False,
            application_errors_list_iteration=application_errors_list_iteration,
            traceback_dict={},
            training_started=training_started,
            iteration_patterns=[],
            checkpoint_saved=True,
        )

        result = get_cordon_nodes(
            fake_llm,
            app_data,
            uniques,
            patterns,
            True,
            True,
            False,
        )

        self.assertEqual("TEMPORAL ISOLATION + RESTART" in result, True)
        self.assertEqual("ranks416-423" in result, True)

    def test_auto_resume_cuda_error(self):
        """Test the shuffling for cuda error"""
        fake_llm = FakeListLLM(
            batch_responses=[["80", "10"], ["no"], ["Confidence: 0, Nodes:"]],
            invoke_response=[
                """'compute: 80,
                             networking: 20'""",
                """Nodes: node17, Confidence: 80, Justification: NCCL hardware issue, CUDA error, and NCCL watchdog thread terminated with exception, indicating a potential hardware problem on node17.""",
                """Based on the provided errors, I recommend cordoning node17.
                             Here is the output:
                             Node: node17, Confidence: 80, Justification: NCCL watchdog thread terminated with exception: CUDA error, indicating a potential hardware issue with the node's GPU.
                             Note: The confidence level is set to 80 because the error message specifically mentions a CUDA error, which is related to the GPU, and the NCCL watchdog thread termination, which could indicate a hardware issue. However, the error message does not provide a clear indication of a hardware failure, hence the confidence level is not 100.""",
            ],
        )

        training_started = "JOB NOT STARTED"
        application_errors_list_iteration = []
        application_errors_list = [
            "141: [E ProcessGroupNCCL.cpp:852] [Rank 0] NCCL watchdog thread terminated with exception: CUDA error: unknown error",
            "141: Exception raised from c10_cuda_check_implementation at /opt/pytorch/pytorch/c10/cuda/CUDAException.cpp:44 (most recent call first):",
            "141: terminate called after throwing an instance of 'std::runtime_error'",
            "141:   what():  [Rank 0] NCCL watchdog thread terminated with exception: CUDA error: unknown error",
            "142: cw-dfw-h100-002-078-012:616899:618150 [0] p2p_plugin.c:181 NCCL WARN NET/IB : Got async event : local catastrophic error",
        ]
        application_patterns_list = get_templating(application_errors_list)
        for i in range(len(application_errors_list)):
            application_errors_list_iteration.append((application_errors_list[i], application_patterns_list[i], i))
        uniques, patterns = get_first_strings(application_errors_list_iteration)
        # Find cordon nodes
        app_data = ApplicationData(
            application_errors_list_full=application_errors_list_iteration,
            application_errors_list_unique=uniques,
            tm_text_unique="",
            finished=False,
            application_errors_list_iteration=application_errors_list_iteration,
            traceback_dict={},
            training_started=training_started,
            iteration_patterns=[],
            checkpoint_saved=True,
        )

        result = get_cordon_nodes(
            fake_llm,
            app_data,
            uniques,
            patterns,
            True,
            True,
            False,
        )

        self.assertEqual("TEMPORAL ISOLATION + RESTART" in result, True)
        self.assertEqual("ranks136-143" in result, True)

    def test_error_not_found(self):
        """Test when the log doesn't contain errors - application_errors_list_unique have to be empty"""
        fake_llm = FakeListLLM(batch_responses=[["no"], []], invoke_response=[])

        cache_dict = LRUCache(1_000_000)
        log_lines = [
            "270: WARNING: Logging before InitGoogleLogging() is written to STDERR",
            "272: I1107 21:52:24.944722 1924344 ProcessGroupNCCL.cpp:1023] [Rank 34] ProcessGroupNCCL initialization options: NCCL version: 2.23.4, NCCL_ASYNC_ERROR_HANDLING: 3, NCCL_DESYNC_DEBUG: 0, NCCL_ENABLE_TIMING: 0, NCCL_BLOCKING_WAIT: 0, TIMEOUT(ms): 21600000, USE_HIGH_PRIORITY_STREAM: 0, TORCH_DISTRIBUTED_DEBUG: OFF, NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK: 0, NCCL_DEBUG: WARN, ID=93825109116544",
            "438: I1107 21:52:46.781896 2575044 ProcessGroupNCCL.cpp:1008] [Rank 0] NCCL_INSPECTOR_ENABLE: 0, NCCL_INSPECTOR_DUMP_INTERVAL_MICROSECONDS: 0, NCCL_INSPECTOR_DUMP_DIR:",
        ]
        app_data = return_application_errors(fake_llm, log_lines, cache_dict)

        self.assertEqual(len(app_data.application_errors_list_unique) == 0, True)

    def test_errors_found(self):
        """Test when the log contains errors - identifies all the errors"""
        fake_llm = FakeListLLM(
            batch_responses=[["no", "no"], ["yes"], ["yes", "yes", "yes", "yes", "yes", "yes", "yes", "yes"]],
            invoke_response="yes",
        )

        cache_dict = LRUCache(1_000_000)
        log_lines = [
            "51: pool1-0299:714596:722744 [3] transport/net_ib.cc:2174 NCCL WARN NET/IB: Got completion from peer 10.49.195.145<49876> with status=12 opcode=129 len=24000 vendor err 129 (Recv) localGid ::ffff:192.168.50.115 remoteGids::ffff:192.168.51.145 hca mlx5_7",
            "51: [rank51]:[E ProcessGroupNCCL.cpp:1385] [PG 2 Rank 6] NCCL watchdog thread terminated with exception: NCCL error: remote process exited or there was a network error, NCCL version 2.23.3",
            "0: AssertionError: One or both of the .idx and .bin files cannot be found at the path prefix None",
            "0: AttributeError: 'IndexedDataset' object has no attribute 'bin_buffer_mmap'",
            "280: [rank280]:[E ProcessGroupNCCL.cpp:754] [Rank 280] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=16, OpType=ALLREDUCE, NumelIn=1, NumelOut=1, Timeout(ms)=3600000) ran for 3600000 milliseconds before timing out.",
            "280: [rank280]:[E ProcessGroupNCCL.cpp:1282] [Rank 280] NCCL watchdog thread terminated with exception: [Rank 280] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=16, OpType=ALLREDUCE, NumelIn=1, NumelOut=1, Timeout(ms)=3600000) ran for 3600000 milliseconds before timing out.",
            "280: Exception raised from checkTimeout at /opt/pytorch/pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp:756 (most recent call first):",
            "722: pool1-0558:590823:591695 [0] inspector.cc:1158 NCCL WARN Cuda failure 'unknown error'",
            "255: wandb: ERROR Error while calling W&B API: project not found (<Response [404]>)",
            "369: [rank369]:     raise RuntimeError(Missing key in checkpoint state_dil_load_plan",
            "372: [rank372]: RuntimeError: Missingta = map_fun()",
            "368: [rank368]: RuntimeError: Missing key in checkpoint state_dict: embeddin[rank373]: Traceback (most recent call last):",
        ]
        app_data = return_application_errors(fake_llm, log_lines, cache_dict, True)

        self.assertEqual(len(app_data.application_errors_list_unique) == 12, True)

    def test_batches_split(self):
        """Test the batching function"""
        log_lines = [
            "51: pool1-0299:714596:722744 [3] transport/net_ib.cc:2174 NCCL WARN NET/IB: Got completion from peer 10.49.195.145<49876> with status=12 opcode=129 len=24000 vendor err 129 (Recv) localGid ::ffff:192.168.50.115 remoteGids::ffff:192.168.51.145 hca mlx5_7",
            "51: [rank51]:[E ProcessGroupNCCL.cpp:1385] [PG 2 Rank 6] NCCL watchdog thread terminated with exception: NCCL error: remote process exited or there was a network error, NCCL version 2.23.3",
            "0: AssertionError: One or both of the .idx and .bin files cannot be found at the path prefix None",
            "0: AttributeError: 'IndexedDataset' object has no attribute 'bin_buffer_mmap'",
            "280: [rank280]:[E ProcessGroupNCCL.cpp:754] [Rank 280] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=16, OpType=ALLREDUCE, NumelIn=1, NumelOut=1, Timeout(ms)=3600000) ran for 3600000 milliseconds before timing out.",
            "280: [rank280]:[E ProcessGroupNCCL.cpp:1282] [Rank 280] NCCL watchdog thread terminated with exception: [Rank 280] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=16, OpType=ALLREDUCE, NumelIn=1, NumelOut=1, Timeout(ms)=3600000) ran for 3600000 milliseconds before timing out.",
            "280: Exception raised from checkTimeout at /opt/pytorch/pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp:756 (most recent call first):",
            "722: pool1-0558:590823:591695 [0] inspector.cc:1158 NCCL WARN Cuda failure 'unknown error'",
            "255: wandb: ERROR Error while calling W&B API: project not found (<Response [404]>)",
            "369: [rank369]:     raise RuntimeError(Missing key in checkpoint state_dil_load_plan",
            "372: [rank372]: RuntimeError: Missingta = map_fun()",
            "368: [rank368]: RuntimeError: Missing key in checkpoint state_dict: embeddin[rank373]: Traceback (most recent call last):",
        ]
        log_patterns = get_templating(log_lines)

        batch_list, batch_list_pattern, batch_list_long = create_batches_long(
            log_lines, log_patterns, max_batch_length=BATCH_WIDTH
        )
        max_len = max(len(batch) for batch in batch_list)

        self.assertEqual(max_len <= BATCH_WIDTH, True)
        self.assertEqual(len(batch_list) == 2, True)

    def test_hardware(self):
        """Test the ambiguous hardware lines"""
        fake_llm = FakeListLLM(batch_responses=[["80", "80", "80", "80"]], invoke_response=["""80"""])

        log_lines = [
            "153: [rank153]: AssertionError: Rank 153: found NaN in local grad norm in backward pass before data-parallel communication collective. Device: 1, node: cw-dfw-h100-004-198-003",
            "233: pool1-0213:2210642:2212499 [0] transport/net_ib.cc:95 NCCL WARN NET/IB : Got async event : local catastrophic error",
            "232: Jan 03 21:32:51.470803 2210577 acctg        0x1555518aa700: error: NVML: Failed to get usage(15): GPU is lost",
            "9: cw-dfw-h100-001-016-003:1993091:1995185 [1] misc/strongstream.cc:343 NCCL WARN Cuda failure 'unspecified launch failure'",
            "406:   what():  CUDA error: uncorrectable ECC error encountered",
            "337: RuntimeError: CUDA error: CUDA-capable device(s) is/are busy or unavailable",
            "29: [rank29]: RuntimeError: cuDNN error: CUDNN_STATUS_INTERNAL_ERROR",
        ]
        confs = categorize_errors(fake_llm, log_lines)
        min_conf = min(confs)
        self.assertEqual(min_conf >= 80, True)

    def test_not_hardware(self):
        """Test not hardware lines"""
        fake_llm = FakeListLLM(batch_responses=[["0", "0", "0", "0", "0", "0", "0", "0", "0"]], invoke_response=[])

        log_lines = [
            "126: [rank126]: torch.distributed.checkpoint.api.CheckpointException: CheckpointException ranks:dict_keys([50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73])",
            "167: [rank167]: KeyError: Caught KeyError in DataLoader worker process 0.",
            "172: ModuleNotFoundError: No module named 'torch.torch_version'",
            "0: AssertionError: One or both of the .idx and .bin files cannot be found at the path prefix None",
            "0: AttributeError: 'IndexedDataset' object has no attribute 'bin_buffer_mmap'",
            "280: [rank280]:[E ProcessGroupNCCL.cpp:754] [Rank 280] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=16, OpType=ALLREDUCE, NumelIn=1, NumelOut=1, Timeout(ms)=3600000) ran for 3600000 milliseconds before timing out.",
            "280: [rank280]:[E ProcessGroupNCCL.cpp:1282] [Rank 280] NCCL watchdog thread terminated with exception: [Rank 280] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=16, OpType=ALLREDUCE, NumelIn=1, NumelOut=1, Timeout(ms)=3600000) ran for 3600000 milliseconds before timing out.",
            "255: wandb: ERROR Error while calling W&B API: project not found (<Response [404]>)",
            "369: [rank369]:     raise RuntimeError(Missing key in checkpoint state_dil_load_plan",
            "372: [rank372]: RuntimeError: Missingta = map_fun()",
            "368: [rank368]: RuntimeError: Missing key in checkpoint state_dict: embeddin[rank373]: Traceback (most recent call last):",
        ]
        confs = categorize_errors(fake_llm, log_lines)
        max_conf = max(confs)
        self.assertEqual(max_conf < 80, True)

    def test_utils(self):
        """Test utils function regarding the templating"""
        text = "24: [rank24]:[E ProcessGroupNCCL.cpp:1414] [PG 18 Rank 24] Process group watchdog thread terminated with exception: CUDA error: uncorrectable ECC error encountered"
        result = convert_numbers_to_token(text, token="<NUMBER>")
        expected = "<NUMBER>: [rank<NUMBER>]:[E ProcessGroupNCCL.cpp:<NUMBER>] [PG <NUMBER> Rank <NUMBER>] Process group watchdog thread terminated with exception: CUDA error: uncorrectable ECC error encountered"
        self.assertEqual(result, expected)

        text = "43: torch.distributed.DistBackendError: [43] is setting up NCCL communicator and retrieving ncclUniqueId from [0] via c10d key-value store by key '0', but store->get('0') got error: Socket Timeout"
        result = convert_numbers_to_token(text, token="<NUMBER>")
        expected = "<NUMBER>: torch.distributed.DistBackendError: [<NUMBER>] is setting up NCCL communicator and retrieving ncclUniqueId from [<NUMBER>] via c<NUMBER>d key-value store by key '<NUMBER>', but store->get('<NUMBER>') got error: Socket Timeout"
        self.assertEqual(result, expected)

        text = "24: [rank24]:[E ProcessGroupNCCL.cpp:1414] [PG 18 Rank 24] Process group watchdog thread terminated with exception: CUDA error: uncorrectable ECC error encountered"
        result = convert_only_numbers_to_token(text, token="<NUMBER>")
        expected = "<NUMBER>: [rank24]:[E ProcessGroupNCCL.cpp:<NUMBER>] [PG <NUMBER> Rank <NUMBER>] Process group watchdog thread terminated with exception: CUDA error: uncorrectable ECC error encountered"
        self.assertEqual(result, expected)

        text = "43: torch.distributed.DistBackendError: [43] is setting up NCCL communicator and retrieving ncclUniqueId from [0] via c10d key-value store by key '0', but store->get('0') got error: Socket Timeout"
        result = convert_numbers_to_token(text, token="<NUMBER>")
        expected = "<NUMBER>: torch.distributed.DistBackendError: [<NUMBER>] is setting up NCCL communicator and retrieving ncclUniqueId from [<NUMBER>] via c<NUMBER>d key-value store by key '<NUMBER>', but store->get('<NUMBER>') got error: Socket Timeout"
        self.assertEqual(result, expected)

        text = "24: [rank24]:[E ProcessGroupNCCL.cpp:1414] [PG 18 Rank 24] Process group watchdog thread terminated with exception: CUDA error: uncorrectable ECC error encountered"
        result = add_spaces_around_punctuation(text)
        expected = "24 : [ rank24 ] : [ E ProcessGroupNCCL . cpp : 1414 ] [ PG 18 Rank 24 ] Process group watchdog thread terminated with exception : CUDA error : uncorrectable ECC error encountered"
        self.assertEqual(result, expected)

        text = "43: torch.distributed.DistBackendError: [43] is setting up NCCL communicator and retrieving ncclUniqueId from [0] via c10d key-value store by key '0', but store->get('0') got error: Socket Timeout"
        result = add_spaces_around_punctuation(text)
        expected = "43 : torch . distributed . DistBackendError : [ 43 ] is setting up NCCL communicator and retrieving ncclUniqueId from [ 0 ] via c10d key - value store by key ' 0 ' , but store - > get ( ' 0 ' ) got error : Socket Timeout"
        self.assertEqual(result, expected)

        text = "24: [rank24]:[E ProcessGroupNCCL.cpp:1414] [PG 18 Rank 24] Process group watchdog thread terminated with exception: CUDA error: uncorrectable ECC error encountered"
        result = convert_long_words_to_special_token(text, special_token="[LONG]")
        expected = "24: [rank24]:[E [LONG] [PG 18 Rank 24] Process group watchdog thread terminated with exception: CUDA error: uncorrectable ECC error encountered"
        self.assertEqual(result, expected)

        text = "43: torch.distributed.DistBackendError: [43] is setting up NCCL communicator and retrieving ncclUniqueId from [0] via c10d key-value store by key '0', but store->get('0') got error: Socket Timeout"
        result = convert_long_words_to_special_token(text, special_token="[LONG]")
        expected = "43: [LONG] [43] is setting up NCCL communicator and retrieving ncclUniqueId from [0] via c10d key-value store by key '0', but [LONG] got error: Socket Timeout"
        self.assertEqual(result, expected)

        text = "444: frame #12: <unknown function> + 0x126a40 (0x1555552d2a40 in /usr/lib/x86_64-linux-gnu/libc.so.6)"
        result = convert_hex_to_special_token(text, special_token="[HEX]")
        expected = "444: frame #12: <unknown function> + [HEX] ([HEX] in /usr/lib/x86_64-linux-gnu/libc.so.6)"
        self.assertEqual(result, expected)

        text = "0: Apr 24 08:13:24.583526 108991 slurmstepd   0x1555519bf640: error: *** STEP 826631.0 ON cw-dfw-h100-001-004-003 CANCELLED AT 2024-04-24T08:13:24 ***"
        result = convert_hex_to_special_token(text, special_token="[HEX]")
        expected = "0: Apr 24 08:13:24.583526 108991 slurmstepd   [HEX]: error: *** STEP 826631.0 ON cw-dfw-h100-001-004-003 CANCELLED AT 2024-04-24T08:13:24 ***"
        self.assertEqual(result, expected)

    def test_e2e_stop(self):
        """Test e2e a stop case - jobid: 332148"""
        fake_llm = FakeListLLM(
            batch_responses=[["yes"], ["yes", "yes", "yes"]],
            invoke_response=[
                """yes""",
                """yes""",
                """Based on the provided application errors, I would categorize them as follows:
                             'HARDWARE': 30,
                             'NUMERICAL INSTABILITY': 0,
                             'MISCONFIGURATION': 40,
                             'COMMUNICATION CONFIGURATION': 15,
                             'COMPUTE COMMUNICATION': 10,
                             'LACK OF RESOURCE': 0,
                             'DATA LOADING': 5.
                             Justification: The errors indicate a mix of configuration and communication issues. The first error, "Could not open XML topology file", suggests a configuration issue, which is why I've given 'MISCONFIGURATION' a confidence level of 30. The subsequent errors, such as "ConfigAttributeError" and "recvValue failed on SocketImpl", point to communication issues, which is why I've given 'COMMUNICATION CONFIGURATION' and 'COMPUTE COMMUNICATION' confidence levels of 15 and 10, respectively. The "NCCL WARN" messages also suggest a possible hardware issue, which is why I've given 'HARDWARE' a confidence level of 40. However, since the errors occurred before the job training started, it's possible that the issues are related to the setup or configuration rather than actual hardware failures. The "DATA LOADING" category has a low confidence level of 5, as there is no clear indication of a data loading issue.""",
                """'RESTART THE JOB IMMEDIATELY': 0
                             'NOT RESTART THE JOB IMMEDIATELY': 100
                             'Justification: The errors indicate a configuration issue with missing parameters (Key 'tpep_mesh' is not in struct) and a communication issue between the nodes (recvValue failed on SocketImpl). These issues have higher priority and suggest that restarting the job immediately will not solve the problem. Additionally, the job training didn't start, which further supports the decision to not restart the job immediately. The NCCL warning about the missing XML topology file is a minor issue and can be ignored in this case.'""",
                """Based on the provided application errors, the main issue is a configuration error, specifically a missing parameter `tpep_mesh` in the struct. This error is indicated by the `ConfigAttributeError` exception raised in multiple processes.

                            To resolve this issue, you should review your configuration file or code to ensure that the `tpep_mesh` parameter is properly defined and included in the struct. Verify that the configuration is correct and complete before restarting the job.

                            Additionally, there is a communication issue between the nodes, indicated by the `recvValue failed on SocketImpl` error. This error suggests that there is a problem with the communication between the nodes, which may be related to the configuration issue mentioned earlier.

                            To resolve this issue, you should investigate the communication setup and configuration to ensure that it is correct and properly configured. This may involve reviewing the network configuration, firewall settings, and other communication-related parameters.

                            The NCCL warning about the missing XML topology file can be ignored in this case, as it is a minor issue and not the primary cause of the job failure.

                            In terms of configuration parameters, you may want to review the following:

                            * Verify that the `tpep_mesh` parameter is properly defined and included in the struct.
                            * Review the communication configuration to ensure that it is correct and properly configured.
                            * Check the network configuration, firewall settings, and other communication-related parameters to ensure that they are correct and properly configured.

                            It is not recommended to restart the job immediately, as the underlying issues need to be addressed first.""",
                "",
                "",
            ],
        )

        tm_text = [
            "pool0-0755:340429:341726 [6] graph/xml.cc:378 NCCL WARN Could not open XML topology file /opt/aws-ofi-nccl/install/share/aws-ofi-nccl/xml/p5.48xl-topo.xml : No such file or directory",
            "2025-03-22 03:53:02.289 | ERROR    | __main__:<module>:167 - An error has been caught in function '<module>', process 'MainProcess' (340429), thread 'MainThread' (23456244282688):",
            "ConfigAttributeError(Key tpep_mesh is not in struct)",
            "omegaconf.errors.ConfigAttributeError: Key 'tpep_mesh' is not in struct",
            "1238: [rank1238]: omegaconf.errors.ConfigAttributeError: Key tpep_mesh is not in struct",
            "2001: [rank2001]:[W322 03:53:05.868375345 TCPStore.cpp:125] [c10d] recvValue failed on SocketImpl(fd=98, addr=[pool0-1326.cm.cluster]:48250, remote=[pool0-0005.cm.cluster]:53620): failed to recv, got 0 bytes",
            "Exception raised from recvBytes at /opt/pytorch/pytorch/torch/csrc/distributed/c10d/Utils.hpp:671 (most recent call first):",
            "2001: [rank2001]:[W322 03:53:05.871006040 ProcessGroupNCCL.cpp:1671] [PG ID 0 PG GUID 0(default_pg) Rank 2001] Failed to check the should dump flag on TCPStore, (maybe TCPStore server has shut down too early), with error: failed to recv, got 0 bytes",
            "7: pool0-0005:2836709:2837738 [7] graph/xml.cc:378 NCCL WARN Could not open XML topology file /opt/aws-ofi-nccl/install/share/aws-ofi-nccl/xml/p5.48xl-topo.xml : No such file or directory",
        ]

        app_logs = AppLogs()
        app_logs.lines = tm_text

        result = get_attribution_from_logs(fake_llm, app_logs.lines, [], [])

        self.assertEqual("DONT RESTART" in result.auto_resume, True)
        self.assertEqual(len(result.application_errors_unique) == 9, True)

    def test_e2e_restart(self):
        """Test e2e a restart case - jobid: 258966"""
        fake_llm = FakeListLLM(
            batch_responses=[["20", "20"]],
            invoke_response=[
                """yes""",
                """yes""",
                """Based on the provided errors, I would categorize them as follows:
                             'HARDWARE': 60,
                             'NUMERICAL INSTABILITY': 0,
                             'MISCONFIGURATION': 10,
                             'COMMUNICATION CONFIGURATION': 10,
                             'COMPUTE COMMUNICATION': 10,
                             'LACK OF RESOURCE': 0,
                             'DATA LOADING': 0.

                             'Justification: The errors indicate a heartbeat monitor timeout, which suggests a hardware issue, specifically a problem with the communication between nodes. The fact that multiple ranks are experiencing the same issue at the same time suggests a hardware failure, possibly related to the network or interconnect. The errors occurred before the job training started, which further supports the idea that it's a hardware issue rather than a software or configuration problem. The lack of any other error messages or indications of numerical instability, misconfiguration, or data loading issues also supports this conclusion.'""",
                """Please go ahead and provide the log errors. I'll analyze them and provide the confidence levels for compute and networking errors.

                             (Note: I'll respond in the format you specified once I receive the log errors)""",
                """'RESTART THE JOB IMMEDIATELY': 100
                             'NOT RESTART THE JOB IMMEDIATELY': 0

                             Justification: The errors indicate NCCL watchdog errors, specifically heartbeat monitor timeouts, which are minor issues and intermittent. According to instruction 1, if the issues are just related to NCCL watchdog errors, suggest to 'RESTART THE JOB IMMEDIATELY'. Additionally, instruction 8 states that NCCL watchdog has lower importance than other errors when suggesting, but in this case, there are no other errors indicating a more critical issue. The job training didn't start, and these errors may be the reason for preventing the job training, so restarting the job immediately is the best course of action.""",
                "",
                "",
            ],
        )

        tm_text = [
            "411: [rank411]:[E304 14:12:59.212261249 ProcessGroupNCCL.cpp:1416] [PG 0 (default_pg) Rank 411] First PG on this rank that detected no heartbeat of its watchdog.",
            "411: [rank411]:[E304 14:12:59.212324205 ProcessGroupNCCL.cpp:1454] [PG 0 (default_pg) Rank 411] Heartbeat monitor timed out! Process will be terminated after dumping debug info. workMetaList_.size()=2",
            "474: [rank474]:[E304 14:12:59.633075992 ProcessGroupNCCL.cpp:1416] [PG 0 (default_pg) Rank 474] First PG on this rank that detected no heartbeat of its watchdog.",
            "474: [rank474]:[E304 14:12:59.633132516 ProcessGroupNCCL.cpp:1454] [PG 0 (default_pg) Rank 474] Heartbeat monitor timed out! Process will be terminated after dumping debug info. workMetaList_.size()=2",
            "135: [rank135]:[E304 14:12:59.001217278 ProcessGroupNCCL.cpp:1416] [PG 0 (default_pg) Rank 135] First PG on this rank that detected no heartbeat of its watchdog.",
            "135: [rank135]:[E304 14:12:59.001296692 ProcessGroupNCCL.cpp:1454] [PG 0 (default_pg) Rank 135] Heartbeat monitor timed out! Process will be terminated after dumping debug info. workMetaList_.size()=2",
            "479: [rank479]:[E304 14:12:59.640441835 ProcessGroupNCCL.cpp:1416] [PG 0 (default_pg) Rank 479] First PG on this rank that detected no heartbeat of its watchdog.",
        ]

        app_logs = AppLogs()
        app_logs.lines = tm_text

        result = get_attribution_from_logs(fake_llm, app_logs.lines, [], [])

        self.assertEqual("DONT RESTART" in result.auto_resume, False)
        self.assertEqual("RESTART" in result.auto_resume, True)
        self.assertEqual(len(result.application_errors_unique) == 2, True)

    def test_e2e_shuffling_completion_error(self):
        """Test e2e a restart case - jobid: 1520670"""
        fake_llm = FakeListLLM(
            batch_responses=[
                ["yes"],
                ["yes", "yes", "yes", "yes"],
                [20, 20, 20],
                [
                    "Confidence: 100, Nodes: node322, 100.126.14.113",
                    "Confidence: 100, Nodes: node322, 100.126.14.113",
                    "Confidence: 100, Nodes: node322, 100.126.14.113",
                ],
            ],
            invoke_response=[
                """yes""",
                """yes""",
                """Based on the provided errors, I would categorize them as follows:

'HARDWARE': 80,
'NUMERICAL INSTABILITY': 0,
'MISCONFIGURATION': 5,
'COMMUNICATION CONFIGURATION': 5,
'COMPUTE COMMUNICATION': 5,
'LACK OF RESOURCE': 0,
'DATA LOADING': 5.

Justification: The errors indicate a clear hardware issue, specifically with the InfiniBand (IB) network. The repeated "Got completion from peer" warnings with status codes 12 and 5, and vendor error codes 129 and 249, suggest a problem with the IB connection. Additionally, the watchdog timeout errors and collective operation timeouts point to a hardware-related issue. The fact that these errors occurred before the job training started running suggests that the issue is not related to the job itself, but rather with the underlying hardware or network. The high confidence in the HARDWARE category is due to the specific error messages and the fact that "Got completion from peer" is a strong indication of a hardware issue. The low confidence in the other categories is due to the lack of evidence pointing to those specific issues.""",
                """'compute: 20,
networking: 80'""",
                """Nodes: None, Confidence: 0, Justification: The errors are related to NCCL warnings, which are software-related issues, and do not indicate hardware failures. The errors are also not related to NaN, inf, or -inf values, node failure, or other hardware issues. Additionally, the errors occurred before the job training running, which suggests that they may not be directly related to the job.""",
                "",
                "",
            ],
        )

        tm_text = [
            "2582: cw-dfw-h100-002-087-026:641317:643216 [6] ib_plugin.c:1615 NCCL WARN NET/IB : Got completion from peer 100.126.14.113<32983> with status=12 opcode=5458 len=0 vendor err 129 (Send)",
            "2582: cw-dfw-h100-002-087-026:641317:643216 [6] ib_plugin.c:1615 NCCL WARN NET/IB : Got completion from peer 100.126.14.113<32983> with status=5 opcode=5458 len=0 vendor err 249 (Send)",
            "2582: cw-dfw-h100-002-087-026:641317:643216 [6] ib_plugin.c:1615 NCCL WARN NET/IB : Got completion from peer 100.126.14.113<32983> with status=5 opcode=5458 len=0 vendor err 249 (Send)",
            "5011: [rank5011]:[E202 20:17:24.813796063 ProcessGroupNCCL.cpp:603] [Rank 5011] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=13, OpType=ALLGATHER, NumelIn=162984, NumelOut=1001373696, Timeout(ms)=600000) ran for 601363 milliseconds before timing out.",
            "5011: [rank5011]:[E202 20:17:24.813887748 ProcessGroupNCCL.cpp:1709] [PG 0 (default_pg) Rank 5011] Exception (either an error or timeout) detected by watchdog at work: 13, last enqueued NCCL work: 13, last completed NCCL work: 12.",
            "5011: [rank5011]:[E202 20:17:24.813892209 ProcessGroupNCCL.cpp:1756] [PG 0 (default_pg) Rank 5011] Timeout at NCCL work: 13, last enqueued NCCL work: 13, last completed NCCL work: 12.",
            "5011: [rank5011]:[E202 20:17:24.813895313 ProcessGroupNCCL.cpp:617] [Rank 5011] Some NCCL operations have failed or timed out. Due to the asynchronous nature of CUDA kernels, subsequent GPU operations might run on corrupted/incomplete data.",
            "5011: [rank5011]:[E202 20:17:24.813897886 ProcessGroupNCCL.cpp:623] [Rank 5011] To avoid data inconsistency, we are taking the entire process down.",
            "5011: [rank5011]:[E202 20:17:24.815240115 ProcessGroupNCCL.cpp:1560] [PG 0 (default_pg) Rank 5011] Process group watchdog thread terminated with exception: [Rank 5011] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=13, OpType=ALLGATHER, NumelIn=162984, NumelOut=1001373696, Timeout(ms)=600000) ran for 601363 milliseconds before timing out.",
        ]

        app_logs = AppLogs()
        app_logs.lines = tm_text

        result = get_attribution_from_logs(fake_llm, app_logs.lines, [], [])

        self.assertEqual("RESTART IMMEDIATE" in result.auto_resume, True)
        self.assertEqual(len(result.application_errors_unique) == 7, True)

    def test_e2e_not_errors(self):
        """Test e2e a log without errors - return 'Errors not found' as attribution"""
        fake_llm = FakeListLLM(batch_responses=[["no"], []], invoke_response=[])

        tm_text = [
            " 66: pool1-0508:675317:682482 [2] NCCL INFO Channel 10/32 : 0",
            "125: pool1-0804:667380:674680 [5] NCCL INFO comm 0x5555701fee30 rank 0 nRanks 1 nNodes 1 localRanks 1 localRank 0 MNNVL 0",
            "141: pool1-0063:3622767:3631225 [5] NCCL INFO [Proxy Service UDS] Device 5 CPU core 174",
            "255:  [2024-12-12 09:03:43] iteration   485500/ 1049041 | consumed samples:    124288000 | elapsed time per iteration (ms): 602.0 | throughput per GPU (TFLOP/s/GPU): 87.2 | learning rate: 1.042052E-04 | global batch size:   256 | lm loss: ",
        ]

        app_logs = AppLogs()
        app_logs.lines = tm_text

        result = get_attribution_from_logs(fake_llm, app_logs.lines, [], [])

        self.assertEqual("Errors not found" in result.auto_resume, True)
        self.assertEqual(result.application_errors_full, [])

    def test_cache_full(self):
        """Test the caching mechanism"""
        cache_dict = LRUCache(1_000_000)
        for i in range(1_000_002):
            cache_dict.put(i, i)
        self.assertEqual(2, cache_dict.get(2))
        self.assertEqual(222, cache_dict.get(222))
        self.assertEqual(1_000_001, cache_dict.get(1_000_001))
        self.assertEqual(-1, cache_dict.get(0))
        self.assertEqual(-1, cache_dict.get(1))

        for i in range(5):
            cache_dict.put(i, i)
        self.assertEqual(0, cache_dict.get(0))
        self.assertEqual(4, cache_dict.get(4))
        self.assertEqual(-1, cache_dict.get(5))
        self.assertEqual(-1, cache_dict.get(6))

    def test_uuid_generation(self):
        jobid = "1"
        uuid = generate_attribution_id(jobid)
        self.assertEqual(len(uuid.attribution_id) > 30, True)

    def test_attribution_uuid_e2e_stop(self):
        jobid = "1"
        uuid = generate_attribution_id(jobid)

        tm_text = [
            "pool0-0755:340429:341726 [6] graph/xml.cc:378 NCCL WARN Could not open XML topology file /opt/aws-ofi-nccl/install/share/aws-ofi-nccl/xml/p5.48xl-topo.xml : No such file or directory",
            "2025-03-22 03:53:02.289 | ERROR    | __main__:<module>:167 - An error has been caught in function '<module>', process 'MainProcess' (340429), thread 'MainThread' (23456244282688):",
            "ConfigAttributeError(Key tpep_mesh is not in struct)",
            "omegaconf.errors.ConfigAttributeError: Key 'tpep_mesh' is not in struct",
            "1238: [rank1238]: omegaconf.errors.ConfigAttributeError: Key tpep_mesh is not in struct",
            "2001: [rank2001]:[W322 03:53:05.868375345 TCPStore.cpp:125] [c10d] recvValue failed on SocketImpl(fd=98, addr=[pool0-1326.cm.cluster]:48250, remote=[pool0-0005.cm.cluster]:53620): failed to recv, got 0 bytes",
            "Exception raised from recvBytes at /opt/pytorch/pytorch/torch/csrc/distributed/c10d/Utils.hpp:671 (most recent call first):",
            "2001: [rank2001]:[W322 03:53:05.871006040 ProcessGroupNCCL.cpp:1671] [PG ID 0 PG GUID 0(default_pg) Rank 2001] Failed to check the should dump flag on TCPStore, (maybe TCPStore server has shut down too early), with error: failed to recv, got 0 bytes",
            "7: pool0-0005:2836709:2837738 [7] graph/xml.cc:378 NCCL WARN Could not open XML topology file /opt/aws-ofi-nccl/install/share/aws-ofi-nccl/xml/p5.48xl-topo.xml : No such file or directory",
        ]
        for text in tm_text:
            app_logs = AppLogs()
            app_logs.lines = [text]
            append_logs(uuid.attribution_id, app_logs)

        fake_llm = FakeListLLM(
            batch_responses=[["yes"], ["yes", "yes", "yes", "yes", "yes", "yes", "yes"]],
            invoke_response=[
                """yes""",
                """yes""",
                """Based on the provided application errors, I would categorize them as follows:
                             'HARDWARE': 30,
                             'NUMERICAL INSTABILITY': 0,
                             'MISCONFIGURATION': 30,
                             'COMMUNICATION CONFIGURATION': 25,
                             'COMPUTE COMMUNICATION': 10,
                             'LACK OF RESOURCE': 0,
                             'DATA LOADING': 5.
                             Justification: The errors indicate a mix of configuration and communication issues. The first error, "Could not open XML topology file", suggests a configuration issue, which is why I've given 'MISCONFIGURATION' a confidence level of 30. The subsequent errors, such as "ConfigAttributeError" and "recvValue failed on SocketImpl", point to communication issues, which is why I've given 'COMMUNICATION CONFIGURATION' and 'COMPUTE COMMUNICATION' confidence levels of 15 and 10, respectively. The "NCCL WARN" messages also suggest a possible hardware issue, which is why I've given 'HARDWARE' a confidence level of 40. However, since the errors occurred before the job training started, it's possible that the issues are related to the setup or configuration rather than actual hardware failures. The "DATA LOADING" category has a low confidence level of 5, as there is no clear indication of a data loading issue.""",
                """'RESTART THE JOB IMMEDIATELY': 0
                             'NOT RESTART THE JOB IMMEDIATELY': 100
                             'Justification: The errors indicate a configuration issue with missing parameters (Key 'tpep_mesh' is not in struct) and a communication issue between the nodes (recvValue failed on SocketImpl). These issues have higher priority and suggest that restarting the job immediately will not solve the problem. Additionally, the job training didn't start, which further supports the decision to not restart the job immediately. The NCCL warning about the missing XML topology file is a minor issue and can be ignored in this case.'""",
                """Based on the provided application errors, the main issue is a configuration error, specifically a missing parameter `tpep_mesh` in the struct. This error is indicated by the `ConfigAttributeError` exception raised in multiple processes.

                            To resolve this issue, you should review your configuration file or code to ensure that the `tpep_mesh` parameter is properly defined and included in the struct. Verify that the configuration is correct and complete before restarting the job.

                            Additionally, there is a communication issue between the nodes, indicated by the `recvValue failed on SocketImpl` error. This error suggests that there is a problem with the communication between the nodes, which may be related to the configuration issue mentioned earlier.

                            To resolve this issue, you should investigate the communication setup and configuration to ensure that it is correct and properly configured. This may involve reviewing the network configuration, firewall settings, and other communication-related parameters.

                            The NCCL warning about the missing XML topology file can be ignored in this case, as it is a minor issue and not the primary cause of the job failure.

                            In terms of configuration parameters, you may want to review the following:

                            * Verify that the `tpep_mesh` parameter is properly defined and included in the struct.
                            * Review the communication configuration to ensure that it is correct and properly configured.
                            * Check the network configuration, firewall settings, and other communication-related parameters to ensure that they are correct and properly configured.

                            It is not recommended to restart the job immediately, as the underlying issues need to be addressed first.""",
                "",
                "",
            ],
        )

        result = get_attribution_from_attribution_id(fake_llm, uuid.attribution_id)

        self.assertEqual("DONT RESTART" in result.auto_resume, True)
        self.assertEqual(len(result.application_errors_unique) == 9, True)
        self.assertEqual("1", result.job_id)

    def test_attribution_uuid_e2e_restart(self):
        jobid = "1"
        uuid = generate_attribution_id(jobid)

        tm_text = [
            "411: [rank411]:[E304 14:12:59.212261249 ProcessGroupNCCL.cpp:1416] [PG 0 (default_pg) Rank 411] First PG on this rank that detected no heartbeat of its watchdog.",
            "411: [rank411]:[E304 14:12:59.212324205 ProcessGroupNCCL.cpp:1454] [PG 0 (default_pg) Rank 411] Heartbeat monitor timed out! Process will be terminated after dumping debug info. workMetaList_.size()=2",
            "474: [rank474]:[E304 14:12:59.633075992 ProcessGroupNCCL.cpp:1416] [PG 0 (default_pg) Rank 474] First PG on this rank that detected no heartbeat of its watchdog.",
            "474: [rank474]:[E304 14:12:59.633132516 ProcessGroupNCCL.cpp:1454] [PG 0 (default_pg) Rank 474] Heartbeat monitor timed out! Process will be terminated after dumping debug info. workMetaList_.size()=2",
        ]
        app_logs = AppLogs()
        app_logs.lines = tm_text
        append_logs(uuid.attribution_id, app_logs)

        tm_text = [
            "135: [rank135]:[E304 14:12:59.001217278 ProcessGroupNCCL.cpp:1416] [PG 0 (default_pg) Rank 135] First PG on this rank that detected no heartbeat of its watchdog.",
            "135: [rank135]:[E304 14:12:59.001296692 ProcessGroupNCCL.cpp:1454] [PG 0 (default_pg) Rank 135] Heartbeat monitor timed out! Process will be terminated after dumping debug info. workMetaList_.size()=2",
            "479: [rank479]:[E304 14:12:59.640441835 ProcessGroupNCCL.cpp:1416] [PG 0 (default_pg) Rank 479] First PG on this rank that detected no heartbeat of its watchdog.",
        ]
        app_logs = AppLogs()
        app_logs.lines = tm_text
        append_logs(uuid.attribution_id, app_logs)

        fake_llm = FakeListLLM(
            batch_responses=[["yes"], ["yes", "yes"], ["20", "20"]],
            invoke_response=[
                """yes""",
                """yes""",
                """Based on the provided errors, I would categorize them as follows:
                             'HARDWARE': 30,
                             'NUMERICAL INSTABILITY': 0,
                             'MISCONFIGURATION': 10,
                             'COMMUNICATION CONFIGURATION': 10,
                             'COMPUTE COMMUNICATION': 40,
                             'LACK OF RESOURCE': 0,
                             'DATA LOADING': 0.

                             'Justification: The errors indicate a heartbeat monitor timeout, which suggests a hardware issue, specifically a problem with the communication between nodes. The fact that multiple ranks are experiencing the same issue at the same time suggests a hardware failure, possibly related to the network or interconnect. The errors occurred before the job training started, which further supports the idea that it's a hardware issue rather than a software or configuration problem. The lack of any other error messages or indications of numerical instability, misconfiguration, or data loading issues also supports this conclusion.'""",
                """'RESTART THE JOB IMMEDIATELY': 100
                             'NOT RESTART THE JOB IMMEDIATELY': 0

                             Justification: The errors indicate NCCL watchdog errors, specifically heartbeat monitor timeouts, which are minor issues and intermittent. According to instruction 1, if the issues are just related to NCCL watchdog errors, suggest to 'RESTART THE JOB IMMEDIATELY'. Additionally, instruction 8 states that NCCL watchdog has lower importance than other errors when suggesting, but in this case, there are no other errors indicating a more critical issue. The job training didn't start, and these errors may be the reason for preventing the job training, so restarting the job immediately is the best course of action.""",
                "",
                "",
            ],
        )

        result = get_attribution_from_attribution_id(fake_llm, uuid.attribution_id)

        self.assertEqual("DONT RESTART" in result.auto_resume, False)
        self.assertEqual("RESTART" in result.auto_resume, True)
        self.assertEqual(len(result.application_errors_unique) == 2, True)
        self.assertEqual("1", result.job_id)

    def test_attribution_uuid_e2e_node_shuffling(self):
        jobid = "1"
        uuid = generate_attribution_id(jobid)

        tm_text = [
            "2582: cw-dfw-h100-002-087-026:641317:643216 [6] ib_plugin.c:1615 NCCL WARN NET/IB : Got completion from peer 100.126.14.113<32983> with status=12 opcode=5458 len=0 vendor err 129 (Send)",
            "2582: cw-dfw-h100-002-087-026:641317:643216 [6] ib_plugin.c:1615 NCCL WARN NET/IB : Got completion from peer 100.126.14.113<32983> with status=5 opcode=5458 len=0 vendor err 249 (Send)",
            "2582: cw-dfw-h100-002-087-026:641317:643216 [6] ib_plugin.c:1615 NCCL WARN NET/IB : Got completion from peer 100.126.14.113<32983> with status=5 opcode=5458 len=0 vendor err 249 (Send)",
            "5011: [rank5011]:[E202 20:17:24.813796063 ProcessGroupNCCL.cpp:603] [Rank 5011] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=13, OpType=ALLGATHER, NumelIn=162984, NumelOut=1001373696, Timeout(ms)=600000) ran for 601363 milliseconds before timing out.",
            "5011: [rank5011]:[E202 20:17:24.813887748 ProcessGroupNCCL.cpp:1709] [PG 0 (default_pg) Rank 5011] Exception (either an error or timeout) detected by watchdog at work: 13, last enqueued NCCL work: 13, last completed NCCL work: 12.",
            "5011: [rank5011]:[E202 20:17:24.813892209 ProcessGroupNCCL.cpp:1756] [PG 0 (default_pg) Rank 5011] Timeout at NCCL work: 13, last enqueued NCCL work: 13, last completed NCCL work: 12.",
        ]
        app_logs = AppLogs()
        app_logs.lines = tm_text
        append_logs(uuid.attribution_id, app_logs)

        tm_text = [
            "5011: [rank5011]:[E202 20:17:24.813895313 ProcessGroupNCCL.cpp:617] [Rank 5011] Some NCCL operations have failed or timed out. Due to the asynchronous nature of CUDA kernels, subsequent GPU operations might run on corrupted/incomplete data.",
            "5011: [rank5011]:[E202 20:17:24.813897886 ProcessGroupNCCL.cpp:623] [Rank 5011] To avoid data inconsistency, we are taking the entire process down.",
            "5011: [rank5011]:[E202 20:17:24.815240115 ProcessGroupNCCL.cpp:1560] [PG 0 (default_pg) Rank 5011] Process group watchdog thread terminated with exception: [Rank 5011] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=13, OpType=ALLGATHER, NumelIn=162984, NumelOut=1001373696, Timeout(ms)=600000) ran for 601363 milliseconds before timing out.",
        ]
        app_logs = AppLogs()
        app_logs.lines = tm_text
        append_logs(uuid.attribution_id, app_logs)

        fake_llm = FakeListLLM(
            batch_responses=[
                ["yes"],
                ["yes", "yes", "yes", "yes"],
                [20, 20, 20],
                [
                    "Confidence: 100, Nodes: node322, 100.126.14.113",
                    "Confidence: 100, Nodes: node322, 100.126.14.113",
                    "Confidence: 100, Nodes: node322, 100.126.14.113",
                ],
            ],
            invoke_response=[
                """yes""",
                """yes""",
                """Based on the provided errors, I would categorize them as follows:

'HARDWARE': 80,
'NUMERICAL INSTABILITY': 0,
'MISCONFIGURATION': 5,
'COMMUNICATION CONFIGURATION': 5,
'COMPUTE COMMUNICATION': 5,
'LACK OF RESOURCE': 0,
'DATA LOADING': 5.

Justification: The errors indicate a clear hardware issue, specifically with the InfiniBand (IB) network. The repeated "Got completion from peer" warnings with status codes 12 and 5, and vendor error codes 129 and 249, suggest a problem with the IB connection. Additionally, the watchdog timeout errors and collective operation timeouts point to a hardware-related issue. The fact that these errors occurred before the job training started running suggests that the issue is not related to the job itself, but rather with the underlying hardware or network. The high confidence in the HARDWARE category is due to the specific error messages and the fact that "Got completion from peer" is a strong indication of a hardware issue. The low confidence in the other categories is due to the lack of evidence pointing to those specific issues.""",
                """'compute: 20,
networking: 80'""",
                """Nodes: None, Confidence: 0, Justification: The errors are related to NCCL warnings, which are software-related issues, and do not indicate hardware failures. The errors are also not related to NaN, inf, or -inf values, node failure, or other hardware issues. Additionally, the errors occurred before the job training running, which suggests that they may not be directly related to the job.""",
                "",
                "",
            ],
        )

        result = get_attribution_from_attribution_id(fake_llm, uuid.attribution_id)

        self.assertEqual("RESTART IMMEDIATE" in result.auto_resume, True)
        self.assertEqual(len(result.application_errors_unique) == 7, True)
        self.assertEqual("1", result.job_id)

    def test_attribution_uuid_e2e_not_errors(self):
        jobid = "1"
        uuid = generate_attribution_id(jobid)

        tm_text = [
            " 66: pool1-0508:675317:682482 [2] NCCL INFO Channel 10/32 : 0",
            "125: pool1-0804:667380:674680 [5] NCCL INFO comm 0x5555701fee30 rank 0 nRanks 1 nNodes 1 localRanks 1 localRank 0 MNNVL 0",
        ]
        app_logs = AppLogs()
        app_logs.lines = tm_text
        append_logs(uuid.attribution_id, app_logs)

        tm_text = [
            "141: pool1-0063:3622767:3631225 [5] NCCL INFO [Proxy Service UDS] Device 5 CPU core 174",
            "255:  [2024-12-12 09:03:43] iteration   485500/ 1049041 | consumed samples:    124288000 | elapsed time per iteration (ms): 602.0 | throughput per GPU (TFLOP/s/GPU): 87.2 | learning rate: 1.042052E-04 | global batch size:   256 | lm loss: ",
        ]
        app_logs = AppLogs()
        app_logs.lines = tm_text
        append_logs(uuid.attribution_id, app_logs)

        fake_llm = FakeListLLM(batch_responses=[["no"], []], invoke_response=[])

        result = get_attribution_from_attribution_id(fake_llm, uuid.attribution_id)
        self.assertEqual("1", result.job_id)
        self.assertEqual("Errors not found" in result.auto_resume, True)
        self.assertEqual(result.application_errors_full, [])

    def test_caching_e2e(self):
        jobid = "1"
        uuid = generate_attribution_id(jobid)

        tm_text = [
            "2582: cw-dfw-h100-002-087-026:641317:643216 [6] ib_plugin.c:1615 NCCL WARN NET/IB : Got completion from peer 100.126.14.113<32983> with status=12 opcode=5458 len=0 vendor err 129 (Send)",
            "2582: cw-dfw-h100-002-087-026:641317:643216 [6] ib_plugin.c:1615 NCCL WARN NET/IB : Got completion from peer 100.126.14.113<32983> with status=5 opcode=5458 len=0 vendor err 249 (Send)",
            "2582: cw-dfw-h100-002-087-026:641317:643216 [6] ib_plugin.c:1615 NCCL WARN NET/IB : Got completion from peer 100.126.14.113<32983> with status=5 opcode=5458 len=0 vendor err 249 (Send)",
            "5011: [rank5011]:[E202 20:17:24.813796063 ProcessGroupNCCL.cpp:603] [Rank 5011] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=13, OpType=ALLGATHER, NumelIn=162984, NumelOut=1001373696, Timeout(ms)=600000) ran for 601363 milliseconds before timing out.",
            "5011: [rank5011]:[E202 20:17:24.813887748 ProcessGroupNCCL.cpp:1709] [PG 0 (default_pg) Rank 5011] Exception (either an error or timeout) detected by watchdog at work: 13, last enqueued NCCL work: 13, last completed NCCL work: 12.",
            "5011: [rank5011]:[E202 20:17:24.813892209 ProcessGroupNCCL.cpp:1756] [PG 0 (default_pg) Rank 5011] Timeout at NCCL work: 13, last enqueued NCCL work: 13, last completed NCCL work: 12.",
        ]
        app_logs = AppLogs()
        app_logs.lines = tm_text
        append_logs(uuid.attribution_id, app_logs)

        tm_text = [
            "5011: [rank5011]:[E202 20:17:24.813895313 ProcessGroupNCCL.cpp:617] [Rank 5011] Some NCCL operations have failed or timed out. Due to the asynchronous nature of CUDA kernels, subsequent GPU operations might run on corrupted/incomplete data.",
            "5011: [rank5011]:[E202 20:17:24.813897886 ProcessGroupNCCL.cpp:623] [Rank 5011] To avoid data inconsistency, we are taking the entire process down.",
            "5011: [rank5011]:[E202 20:17:24.815240115 ProcessGroupNCCL.cpp:1560] [PG 0 (default_pg) Rank 5011] Process group watchdog thread terminated with exception: [Rank 5011] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=13, OpType=ALLGATHER, NumelIn=162984, NumelOut=1001373696, Timeout(ms)=600000) ran for 601363 milliseconds before timing out.",
        ]
        app_logs = AppLogs()
        app_logs.lines = tm_text
        append_logs(uuid.attribution_id, app_logs)

        fake_llm = FakeListLLM(
            batch_responses=[
                ["yes"],
                ["yes", "yes", "yes", "yes"],
                [20, 20, 20],
                [
                    "Confidence: 100, Nodes: node322, 100.126.14.113",
                    "Confidence: 100, Nodes: node322, 100.126.14.113",
                    "Confidence: 100, Nodes: node322, 100.126.14.113",
                ],
            ],
            invoke_response=[
                """yes""",
                """yes""",
                """Based on the provided errors, I would categorize them as follows:

'HARDWARE': 80,
'NUMERICAL INSTABILITY': 0,
'MISCONFIGURATION': 5,
'COMMUNICATION CONFIGURATION': 5,
'COMPUTE COMMUNICATION': 5,
'LACK OF RESOURCE': 0,
'DATA LOADING': 5.

Justification: The errors indicate a clear hardware issue, specifically with the InfiniBand (IB) network. The repeated "Got completion from peer" warnings with status codes 12 and 5, and vendor error codes 129 and 249, suggest a problem with the IB connection. Additionally, the watchdog timeout errors and collective operation timeouts point to a hardware-related issue. The fact that these errors occurred before the job training started running suggests that the issue is not related to the job itself, but rather with the underlying hardware or network. The high confidence in the HARDWARE category is due to the specific error messages and the fact that "Got completion from peer" is a strong indication of a hardware issue. The low confidence in the other categories is due to the lack of evidence pointing to those specific issues.""",
                """'compute: 20,
networking: 80'""",
                """'RESTART THE JOB IMMEDIATELY': 100
                             'NOT RESTART THE JOB IMMEDIATELY': 0

                             Justification: IB issue""",
                "",
                "",
            ],
        )

        result = get_attribution_from_attribution_id(fake_llm, uuid.attribution_id)

        self.assertEqual("RESTART IMMEDIATE" in result.auto_resume, True)
        self.assertEqual(len(result.application_errors_unique) == 7, True)
        self.assertEqual("1", result.job_id)

        jobid = "2"
        uuid = generate_attribution_id(jobid)

        tm_text = [
            "2582: cw-dfw-h100-002-087-026:641317:643216 [6] ib_plugin.c:1615 NCCL WARN NET/IB : Got completion from peer 100.126.14.113<32983> with status=12 opcode=5458 len=0 vendor err 129 (Send)",
            "2582: cw-dfw-h100-002-087-026:641317:643216 [6] ib_plugin.c:1615 NCCL WARN NET/IB : Got completion from peer 100.126.14.113<32983> with status=5 opcode=5458 len=0 vendor err 249 (Send)",
            "2582: cw-dfw-h100-002-087-026:641317:643216 [6] ib_plugin.c:1615 NCCL WARN NET/IB : Got completion from peer 100.126.14.113<32983> with status=5 opcode=5458 len=0 vendor err 249 (Send)",
            "5011: [rank5011]:[E202 20:17:24.813796063 ProcessGroupNCCL.cpp:603] [Rank 5011] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=13, OpType=ALLGATHER, NumelIn=162984, NumelOut=1001373696, Timeout(ms)=600000) ran for 601363 milliseconds before timing out.",
            "5011: [rank5011]:[E202 20:17:24.813887748 ProcessGroupNCCL.cpp:1709] [PG 0 (default_pg) Rank 5011] Exception (either an error or timeout) detected by watchdog at work: 13, last enqueued NCCL work: 13, last completed NCCL work: 12.",
            "5011: [rank5011]:[E202 20:17:24.813892209 ProcessGroupNCCL.cpp:1756] [PG 0 (default_pg) Rank 5011] Timeout at NCCL work: 13, last enqueued NCCL work: 13, last completed NCCL work: 12.",
        ]
        app_logs = AppLogs()
        app_logs.lines = tm_text
        append_logs(uuid.attribution_id, app_logs)

        tm_text = [
            "5011: [rank5011]:[E202 20:17:24.813895313 ProcessGroupNCCL.cpp:617] [Rank 5011] Some NCCL operations have failed or timed out. Due to the asynchronous nature of CUDA kernels, subsequent GPU operations might run on corrupted/incomplete data.",
            "5011: [rank5011]:[E202 20:17:24.813897886 ProcessGroupNCCL.cpp:623] [Rank 5011] To avoid data inconsistency, we are taking the entire process down.",
            "5011: [rank5011]:[E202 20:17:24.815240115 ProcessGroupNCCL.cpp:1560] [PG 0 (default_pg) Rank 5011] Process group watchdog thread terminated with exception: [Rank 5011] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=13, OpType=ALLGATHER, NumelIn=162984, NumelOut=1001373696, Timeout(ms)=600000) ran for 601363 milliseconds before timing out.",
        ]
        app_logs = AppLogs()
        app_logs.lines = tm_text
        append_logs(uuid.attribution_id, app_logs)

        fake_llm = FakeListLLM(
            batch_responses=[
                ["yes"],
                ["yes", "yes", "yes", "yes"],
                [20, 20, 20],
                [
                    "Confidence: 100, Nodes: node322, 100.126.14.113",
                    "Confidence: 100, Nodes: node322, 100.126.14.113",
                    "Confidence: 100, Nodes: node322, 100.126.14.113",
                ],
            ],
            invoke_response=[
                """yes""",
                """yes""",
                """Based on the provided errors, I would categorize them as follows:

'HARDWARE': 80,
'NUMERICAL INSTABILITY': 0,
'MISCONFIGURATION': 5,
'COMMUNICATION CONFIGURATION': 5,
'COMPUTE COMMUNICATION': 5,
'LACK OF RESOURCE': 0,
'DATA LOADING': 5.

Justification: The errors indicate a clear hardware issue, specifically with the InfiniBand (IB) network. The repeated "Got completion from peer" warnings with status codes 12 and 5, and vendor error codes 129 and 249, suggest a problem with the IB connection. Additionally, the watchdog timeout errors and collective operation timeouts point to a hardware-related issue. The fact that these errors occurred before the job training started running suggests that the issue is not related to the job itself, but rather with the underlying hardware or network. The high confidence in the HARDWARE category is due to the specific error messages and the fact that "Got completion from peer" is a strong indication of a hardware issue. The low confidence in the other categories is due to the lack of evidence pointing to those specific issues.""",
                """'compute: 20,
networking: 80'""",
                """Nodes: None, Confidence: 0, Justification: The errors are related to NCCL warnings, which are software-related issues, and do not indicate hardware failures. The errors are also not related to NaN, inf, or -inf values, node failure, or other hardware issues. Additionally, the errors occurred before the job training running, which suggests that they may not be directly related to the job.""",
                "",
                "",
            ],
        )

        result = get_attribution_from_attribution_id(fake_llm, uuid.attribution_id)

        self.assertEqual("RESTART IMMEDIATE" in result.auto_resume, True)
        self.assertEqual(len(result.application_errors_unique) == 7, True)
        self.assertEqual("2", result.job_id)


# Run tests
if __name__ == "__main__":
    unittest.main()
