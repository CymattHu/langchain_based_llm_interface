from langchain.agents import initialize_agent, AgentType

class AgentApp:
    def __init__(self, llm_engine, tools):
        self.agent = initialize_agent(
            tools=tools,
            llm=llm_engine.model,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True
        )

    def run(self, input_text: str):
        return self.agent.run(input_text)
