"""
Task 3: Chatbot with Memory using LangGraph
Nodes: User Input -> LLM -> Memory -> Output
Uses: Google Gemini API (gemini-1.5-flash)
"""

from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict, List
from dotenv import load_dotenv
import os

load_dotenv()




class ChatState(TypedDict):
    user_input: str
    memory: List[dict]
    response: str



def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.7
    )




def user_input_node(state: ChatState) -> ChatState:
    """Node 1: Receive the user input."""
    print(f"[UserInput] Received: {state['user_input']}")
    return state


def llm_node(state: ChatState) -> ChatState:
    """Node 2: Call Gemini LLM with full conversation history."""
    llm = get_llm()

    # Build message list with system instruction + memory + current message
    messages = []

    # Add memory (past conversation turns)
    for msg in state['memory']:
        messages.append((msg['role'], msg['content']))

    # Add current user message
    messages.append(("human", state['user_input']))

    # System prompt as first message
    system_msg = (
        "You are a helpful AI assistant. "
        "Remember everything the user tells you and refer back to it naturally."
    )

    response = llm.invoke(
        [("system", system_msg)] + messages
    )

    state['response'] = response.content
    print(f"[LLM] Response: {state['response'][:80]}...")
    return state


def memory_node(state: ChatState) -> ChatState:
    """Node 3: Save this conversation turn to memory."""
    state['memory'].append({"role": "human", "content": state['user_input']})
    state['memory'].append({"role": "assistant", "content": state['response']})
    print(f"[Memory] Total turns stored: {len(state['memory']) // 2}")
    return state


def output_node(state: ChatState) -> ChatState:
    """Node 4: Return the final output."""
    print(f"[Output] Sending response back.")
    return state




def build_chatbot_graph():
    graph = StateGraph(ChatState)

    graph.add_node("user_input", user_input_node)
    graph.add_node("llm", llm_node)
    graph.add_node("memory", memory_node)
    graph.add_node("output", output_node)

    graph.set_entry_point("user_input")
    graph.add_edge("user_input", "llm")
    graph.add_edge("llm", "memory")
    graph.add_edge("memory", "output")
    graph.add_edge("output", END)

    return graph.compile()


chatbot_app = build_chatbot_graph()


def run_chatbot(user_input: str, memory: list) -> dict:
    """Run the chatbot and return response + updated memory."""
    result = chatbot_app.invoke({
        "user_input": user_input,
        "memory": memory,
        "response": ""
    })
    return {
        "response": result["response"],
        "memory": result["memory"]
    }



if __name__ == "__main__":
    memory = []
    test_messages = [
        "Hi! My name is Alex.",
        "What is machine learning?",
        "Can you give me a simple example?",
        "What is my name?",
        "Thank you, goodbye!"
    ]

    print("=== Chatbot Memory Test ===\n")
    for msg in test_messages:
        result = run_chatbot(msg, memory)
        memory = result["memory"]
        print(f"User: {msg}")
        print(f"Bot:  {result['response']}\n")
