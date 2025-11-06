from langchain.agents import Tool

TOOL_LIST = [
    Tool(name="calculator", func=lambda x: str(eval(x)), description="Can perform math calculations"),
    Tool(name="web_search", func=lambda query: f"Fake search result for {query}", description="Can search web for current info")
]

def create_tools_from_config(config_tools):
    tools = []
    for t in config_tools:
        tools.append(Tool(name=t["name"], func=lambda x: f"Executed {t['name']}", description=t["description"]))
    return tools
