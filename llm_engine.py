import asyncio
from langchain.chat_models import ChatOpenAI, AzureChatOpenAI, ChatAnthropic,ChatGoogleGemini
from langchain.llms import LlamaCpp
from langchain.schema import HumanMessage

class LLMEngine:
    def __init__(self, config: dict):
        self.llm_type = config.get("llm_type", "openai")
        self.model_name = config.get("model_name", "gpt-3.5-turbo")
        self.temperature = config.get("temperature", 0)
        self.local_model_path = config.get("local_model_path", None)
        self.model = self._init_model()

    def _init_model(self):
        if self.llm_type == "openai":
            return ChatOpenAI(model_name=self.model_name, temperature=self.temperature)
        elif self.llm_type == "azure":
            return AzureChatOpenAI(deployment_name=self.model_name, temperature=self.temperature)
        elif self.llm_type == "claude":
            return ChatAnthropic(model="claude-v1", temperature=self.temperature)
        elif self.llm_type == "local":
            return LlamaCpp(model_path=self.local_model_path, temperature=self.temperature)
        elif self.llm_type == "gemini":
            return ChatGoogleGemini(model_name=self.model_name, temperature=self.temperature)
        else:
            raise ValueError(f"Unsupported LLM type: {self.llm_type}")

    def chat(self, prompt: str) -> str:
        return self.model([HumanMessage(content=prompt)]).content

    async def achat(self, prompt: str) -> str:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.chat, prompt)
