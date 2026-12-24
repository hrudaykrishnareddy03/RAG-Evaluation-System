from langchain.agents import create_agent
from langchain_ollama import ChatOllama

from . import tools as tl
from .objects import Answer
from .prompt import system_agent_prompt

MODEL = "qwen3:4b"  # must match a name shown by `ollama list`

llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)

agent = create_agent(
    model=llm,
    tools=[tl.collection_info],
    system_prompt=system_agent_prompt,
)


def ask_question(question: str) -> str:
    """Answer one question and return JSON with 'answer' and 'context'."""
    tl.last_retrieved_context.clear()

    result = agent.invoke({"messages": [{"role": "user", "content": question}]})

    return Answer(
        answer=result["messages"][-1].content,
        context=list(tl.last_retrieved_context),
    ).model_dump_json()