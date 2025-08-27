import os, ast
from math import factorial

import uvicorn
from fastapi import FastAPI, Query, Request
from fastapi.responses import PlainTextResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from fastapi.openapi.docs import get_swagger_ui_html
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIARerank
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from attribution_classes import AppLogs
from log_sage import get_attribution_from_file

import pandas as pd

# setup FastAPI app
app = FastAPI(
    title="Heimdall Assistant",
    summary="LLM Assistant",
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Setup Jinja2 templates
templates = Jinja2Templates(directory="templates")

from langchain.prompts import PromptTemplate
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory, ConversationSummaryMemory

custom_prompt = PromptTemplate(
    input_variables=["history", "input"],
    template=(
        "You are an expert for NVIDIA data center assistant\n"
        "Conversation History:\n{history}\n\n"
        "Question:\n{input}\n"
        "Response:"
    ),
)

MODEL_EXTRACTION = "nvdev/meta/llama-3.1-70b-instruct"  # "nvdev/meta/llama-3.1-70b-instruct" #"nvdev/meta/llama-4-scout-17b-16e-instruct"
MODEL_LARGE = "nvdev/meta/llama-4-maverick-17b-128e-instruct"  # "nvdev/meta/llama-3.1-70b-instruct"

# Initialize memory and model
memory = ConversationBufferMemory()
llm = ChatNVIDIA(model=MODEL_EXTRACTION, temperature=0.0, max_tokens=100_000)
chat_model = llm

# Create the conversation chain with the custom prompt
conversation = ConversationChain(llm=ChatNVIDIA(model=MODEL_LARGE, temperature=0.0, max_tokens=100_000), memory=memory,
                                 prompt=custom_prompt)

query_history = []

# memory_query = ConversationBufferMemory()
# llm = ChatNVIDIA(model=MODEL_EXTRACTION, temperature=0.0)
# chat_model = llm

# Create the conversation chain with the custom prompt
# query_gen = ConversationChain(llm=chat_model, memory=memory_query, prompt=custom_prompt)

from langchain_nvidia import register_model, Model

register_model(Model(
    id="nvdev/nvidia/llama-3.2-nv-rerankqa-1b-v2",
    model_type="ranking",
    client="NVIDIARerank",
    endpoint="https://ai.api.nvidia.com/v1/nvdev/retrieval/nvidia/llama-3_2-nv-rerankqa-1b-v2/reranking",
)
)

ranker = NVIDIARerank(
    model="nvdev/nvidia/llama-3.2-nv-rerankqa-1b-v2",
    endpoint="https://ai.api.nvidia.com/v1/nvdev/retrieval/nvidia/llama-3_2-nv-rerankqa-1b-v2/reranking",
    top_n=100
)


class QAResult(BaseModel):
    answer: str


@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=app.title + " - Swagger UI",
        swagger_favicon_url="/static/favicon.ico",
        swagger_ui_parameters={"layout": "BaseLayout"},
        swagger_ui_css_url="custom.css"  # Link to the custom CSS
    )

"""
@app.get("/whisper", response_class=PlainTextResponse)
def init_conversation(query: str = Query(..., title="QA",
                                          description="Enter your query text here")):

    log_path = "/Users/helisha/Documents/nvidia_projects/LogSageX/aps286979.log"

    with open(log_path, encoding='latin-1') as f:
        tm_text = f.readlines()

    app_logs = AppLogs()
    app_logs.lines = tm_text

    error_attribution = extract_errors_attribution_from_logs(app_logs)

    print()

    return ""
"""

Flag_init = False

@app.get("/whisper", response_class=PlainTextResponse)
def ask_testing_ranker(query: str = Query(..., title="QA",
                                          description="Enter your query text here                                                        ")) -> str:
    global Flag_init
    if Flag_init==False:
        log_path = query+".log"

        error_attribution = get_attribution_from_file(log_path)

        template_heimdall_queries_answer = "Errors in application logs:\n"
        template_heimdall_queries_answer+= "\n".join([error for error in error_attribution.application_errors_full])
        template_heimdall_queries_answer+= "\n You recommended to:"
        template_heimdall_queries_answer+= error_attribution.attribution
        template_heimdall_queries_answer = template_heimdall_queries_answer.replace("{", "[").replace("}", "]")
        question = template_heimdall_queries_answer

        print(question)

        answer = conversation.run(question)

        Flag_init = True

    else:
        template_heimdall_queries_answer = query
        template_heimdall_queries_answer = template_heimdall_queries_answer.replace("{", "[").replace("}", "]")
        question = template_heimdall_queries_answer

        print(question)

        answer = conversation.run(question)

    return answer

@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7000)
