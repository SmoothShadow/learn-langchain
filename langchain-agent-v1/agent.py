from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from dotenv import load_dotenv
import os
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()
load_dotenv()


@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


model = ChatAnthropic(
    model=os.getenv("MODEL_ID"),
    base_url=os.getenv("ANTHROPIC_BASE_URL"),
    api_key=os.getenv("ANTHROPIC_API_KEY"),
    temperature=0.7,  # 适度创意
    timeout=30,  # 30秒超时
    max_retries=3,  # 最多重试3次
    max_tokens=1000,  # 最大token数
    checkpointer=checkpointer,
)

agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)
result = agent.invoke(
    {"messages": [{"role": "user", "content": "what's the weather in sf"}]}
)
print(result["messages"][-1].content)
