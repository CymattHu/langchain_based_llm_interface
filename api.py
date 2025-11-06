import yaml
from fastapi import FastAPI
from llm_engine import LLMEngine
from retriever import RetrieverFactory
from agent_tools import create_tools_from_config, TOOL_LIST
from rag_app import RAGApp
from agent_app import AgentApp

# 加载配置
with open("config/llm_config.yaml") as f:
    llm_config = yaml.safe_load(f)
with open("config/app_config.yaml") as f:
    app_config = yaml.safe_load(f)

llm = LLMEngine(llm_config)

current_llm_config = None
current_app_config = None
current_llm = None
current_app_instance = None

app = FastAPI()

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/query")
async def query(input_text: str):
    if current_app_instance is None:
        return {"error": "config not loaded"}
    app_type = current_app_config.get("app_type", "rag")
    if app_type == "rag":
        result = await current_app_instance.query(input_text)
    else:
        result = await current_app_instance.run(input_text)
    return {"result": result}

    
@app.post("/reload_config")
async def reload_config():
    global current_llm_config, current_app_config, current_llm, current_app_instance
    with open("config/llm_config.yaml") as f:
        current_llm_config = yaml.safe_load(f)
    with open("config/app_config.yaml") as f:
        current_app_config = yaml.safe_load(f)

    current_llm = LLMEngine(current_llm_config)
    app_type = current_app_config.get("app_type", "rag")
    if app_type == "rag":
        retriever = RetrieverFactory.create(current_app_config)
        current_app_instance = RAGApp(current_llm, retriever)
    else:
        tools = create_tools_from_config(current_app_config.get("tools", TOOL_LIST))
        current_app_instance = AgentApp(current_llm, tools)

    return {"status": "config reloaded"}
