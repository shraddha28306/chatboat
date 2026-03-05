"""
Task 6: Prompt Engineering
Compares 3 prompt variations and documents which works best.
Uses: Google Gemini API (gemini-1.5-flash)
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()


def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.7
    )


TOPIC = "machine learning"

PROMPTS = {
    "Version 1 - Vague": (
        f"Tell me about {TOPIC}."
    ),
    "Version 2 - Specific": (
        f"Explain {TOPIC} in simple terms for a complete beginner in 3 sentences."
    ),
    "Version 3 - Structured (BEST)": (
        f"You are a patient teacher explaining to a curious 15-year-old student.\n"
        f"Explain {TOPIC} by:\n"
        f"1. Starting with a real-world analogy\n"
        f"2. Giving the definition in one sentence\n"
        f"3. Giving one concrete example\n"
        f"Keep your response under 120 words."
    )
}

ANALYSIS = """
============================================================
ANALYSIS
============================================================
Version 1 (Vague):
  - Too open-ended, produces long unfocused answers
  - No guidance on audience or format

Version 2 (Specific):
  - Better — adds audience context and length constraint
  - Still lacks structure

Version 3 (Structured) — WINNER:
  - Assigns a clear role (patient teacher)
  - Gives numbered format (analogy, definition, example)
  - Hard word limit keeps it concise
  - Produces the clearest, most beginner-friendly output

KEY LESSON: Role + Format + Constraint = Best results
============================================================
"""


if __name__ == "__main__":
    llm = get_llm()

    print("=== Prompt Engineering Comparison ===\n")

    for name, prompt in PROMPTS.items():
        print(f"{'='*50}")
        print(f"  {name}")
        print(f"{'='*50}")
        print(f"Prompt:\n{prompt}\n")
        response = llm.invoke(prompt)
        print(f"Response ({len(response.content)} chars):\n{response.content}\n")

    print(ANALYSIS)
