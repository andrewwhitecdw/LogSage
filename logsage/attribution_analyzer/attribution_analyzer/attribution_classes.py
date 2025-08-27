from collections import OrderedDict

from langchain_core.runnables import Runnable
from pydantic import BaseModel


class LRUCache:

    def __init__(self, capacity):
        self.cache = OrderedDict()
        self.capacity = capacity

    def get(self, key):
        if key not in self.cache:
            return -1
        else:
            self.cache.move_to_end(key)
            return self.cache[key]

    def put(self, key, value):
        self.cache[key] = value
        self.cache.move_to_end(key)
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)

    def length(self):
        return len(self.cache)

    def print(self):
        for key, value in self.cache.items():
            print(f"{key}: {value}")


class ErrorAttribution(BaseModel):
    application_errors_full: list = []
    application_errors_unique: list = []
    syslogs_errors_full: list = []
    syslogs_errors_unique: list = []
    attribution: str


class ErrorAttributionWithJobId(BaseModel):
    application_errors_full: list = []
    application_errors_unique: list = []
    syslogs_errors_full: list = []
    syslogs_errors_unique: list = []
    attribution: str
    job_id: str


class JobLogsResult(BaseModel):
    job_id: str
    cluster_name: str
    log_lines: list = []


class AppLogs(BaseModel):
    lines: list = []


class ADILog(BaseModel):
    data: list = []


class AttributionID(BaseModel):
    attribution_id: str


class AttributionRequest(BaseModel):
    attribution_id: str


class AppLogsLen(BaseModel):
    lines_len: int


class LogsRequest(BaseModel):
    attribution_id: str
    log_stream: str


class NewAttributionRequest(BaseModel):
    job_id: str


class FakeListLLM(Runnable):
    def __init__(self, batch_responses, invoke_response):
        self._batch_responses = batch_responses
        self._invoke_response = invoke_response
        self._batch_stage = 0
        self._invoke_stage = 0

    def batch(self, inputs, config=None, return_exceptions=False):
        """Simulates a batch() call — returns fixed responses."""
        response = self._batch_responses[self._batch_stage]
        self._batch_stage += 1
        return response

    def invoke(self, input=None, config=None):
        """Simulates a single LLM call after batch() has been called."""
        response = self._invoke_response[self._invoke_stage]
        self._invoke_stage += 1
        return response
