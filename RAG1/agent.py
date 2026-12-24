import RAG1.tools as tl
from .prompt import system_agent_prompt
from langchain_google_genai import ChatGoogleGenerativeAI
from .tools import collection_info
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from .objects import Answer
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0
)
agent = create_agent(
    model=llm,
    tools=[collection_info],
    system_prompt=system_agent_prompt,
    response_format=Answer
)

def ask(question) -> dict:
    """ Answer the user's question about the pdf"""

    tl.last_retrieved_context = []

    result = agent.invoke(
        {"messages": [HumanMessage(content=question)]}
    )

    structured_response = result["structured_response"]

    return {
        "answer" : structured_response.answer,
        "context": structured_response.context
    } 

#print(ask("what is the diet of Penguins"))