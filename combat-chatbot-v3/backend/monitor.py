"""
Task 1: MLOps Monitoring
Tracks latency, throughput, and token usage for LLM endpoint calls.
Uses: Google Gemini API (gemini-1.5-flash)
"""

import time
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()


def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.5
    )


def monitor_call(prompt: str) -> dict:
    """
    Call the Gemini endpoint and capture monitoring metrics.
    Returns: response text, latency in seconds, token count.
    """
    llm = get_llm()

    start_time = time.time()
    response = llm.invoke(prompt)
    latency = round(time.time() - start_time, 3)

    # Get token usage if available
    tokens = 0
    if hasattr(response, 'response_metadata'):
        usage = response.response_metadata.get('usage_metadata', {})
        tokens = usage.get('total_token_count', 0)

    print(f"[Monitor] Latency: {latency}s | Tokens: {tokens}")

    return {
        "response": response.content,
        "latency_seconds": latency,
        "tokens_used": tokens
    }



if __name__ == "__main__":
    test_prompts = [
        "What is machine learning?",
        "Explain Python in one sentence.",
        "What is Docker used for?",
        "Define LangChain briefly.",
        "What is a REST API?"
    ]

    print("=== MLOps Monitoring Results ===\n")
    latencies = []

    for i, prompt in enumerate(test_prompts, 1):
        print(f"Test {i}: {prompt}")
        result = monitor_call(prompt)
        latencies.append(result["latency_seconds"])
        print(f"  Response : {result['response'][:100]}...")
        print(f"  Latency  : {result['latency_seconds']}s")
        print(f"  Tokens   : {result['tokens_used']}\n")

    avg = sum(latencies) / len(latencies)
    print(f"--- Summary ---")
    print(f"Average latency : {avg:.3f}s")
    print(f"Min latency     : {min(latencies)}s")
    print(f"Max latency     : {max(latencies)}s")
    print(f"Throughput      : ~{round(1/avg, 2)} requests/sec")
