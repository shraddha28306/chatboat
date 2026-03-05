"""
Task 5: DAG Router with LangGraph
Routes math questions to Calculator Node, others to LLM Node
Uses: Google Gemini API (gemini-1.5-flash)
"""

from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict, List
from dotenv import load_dotenv
import os
import re

load_dotenv()



class RouterState(TypedDict):
    user_input: str
    memory: List[dict]
    route: str
    output: str



def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.7
    )



MATH_KEYWORDS = [
    'calculate', 'compute', 'add', 'subtract', 'multiply', 'divide',
    'sum', 'difference', 'product', 'quotient', 'percent', 'percentage',
    'square', 'root', 'power', 'average', 'mean', 'how much is',
    'solve', 'mod', 'remainder'
]

MATH_PATTERN = re.compile(r'\d+\s*[\+\-\*\/\%\^]\s*\d+')



def router_node(state: RouterState) -> RouterState:
    """Decide which route to take based on the user input."""
    text = state['user_input'].lower()

    is_math = (
        bool(MATH_PATTERN.search(state['user_input'])) or
        any(kw in text for kw in MATH_KEYWORDS)
    )

    state['route'] = 'calculator' if is_math else 'llm'
    print(f"[Router] '{state['user_input']}' --> {state['route']}")
    return state


def calculator_node(state: RouterState) -> RouterState:
    """Handle math questions using Gemini."""
    llm = get_llm()
    try:
        extract_prompt = (
            f"Extract the mathematical expression from this text and calculate the answer. "
            f"Reply with ONLY the numeric result, nothing else.\n"
            f"Text: '{state['user_input']}'"
        )
        result = llm.invoke(extract_prompt)
        state['output'] = f"Result: {result.content.strip()}"
    except Exception as e:
        state['output'] = f"Could not compute: {e}"
    return state


def llm_node(state: RouterState) -> RouterState:
    """Handle general questions using Gemini with memory."""
    llm = get_llm()

    messages = [
        ("system", "You are a helpful AI assistant. Be concise and friendly.")
    ]

    # Add memory
    for msg in state['memory']:
        messages.append((msg['role'], msg['content']))

    # Add current message
    messages.append(("human", state['user_input']))

    response = llm.invoke(messages)
    state['output'] = response.content
    return state


def memory_node(state: RouterState) -> RouterState:
    """Save this exchange to memory."""
    state['memory'].append({"role": "human", "content": state['user_input']})
    state['memory'].append({"role": "assistant", "content": state['output']})
    return state




def build_dag():
    graph = StateGraph(RouterState)

    graph.add_node("router", router_node)
    graph.add_node("calculator", calculator_node)
    graph.add_node("llm", llm_node)
    graph.add_node("memory", memory_node)

    graph.set_entry_point("router")

    # Conditional edges — router decides the path
    graph.add_conditional_edges(
        "router",
        lambda s: s['route'],
        {
            "calculator": "calculator",
            "llm": "llm"
        }
    )

    graph.add_edge("calculator", "memory")
    graph.add_edge("llm", "memory")
    graph.add_edge("memory", END)

    return graph.compile()


dag_app = build_dag()


def run_dag(user_input: str, memory: list) -> dict:
    """Run the DAG router and return the result."""
    result = dag_app.invoke({
        "user_input": user_input,
        "memory": memory,
        "route": "",
        "output": ""
    })
    return {
        "output": result["output"],
        "memory": result["memory"],
        "route": result["route"]
    }




if __name__ == "__main__":
    memory = []
    tests = [
        "Calculate 25 + 37",
        "What is the capital of France?",
        "What is 15% of 200?",
        "Explain what Docker is in simple terms."
    ]

    print("=== DAG Router Test ===\n")
    for t in tests:
        result = run_dag(t, memory)
        memory = result["memory"]
        print(f"Input : {t}")
        print(f"Route : {result['route']}")
        print(f"Output: {result['output']}\n")
