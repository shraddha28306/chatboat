"""
Task 2: LangChain Pipeline
PromptTemplate + ChatGoogleGenerativeAI + ConversationBufferMemory
Uses: Google Gemini API (gemini-1.5-flash)
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.chains import LLMChain
from dotenv import load_dotenv
import os

load_dotenv()


def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.7
    )


def build_langchain_pipeline():
    """Build a LangChain pipeline with prompt template and memory."""
    llm = get_llm()

    prompt = PromptTemplate(
        input_variables=["history", "question"],
        template="You are a helpful assistant.\n\nHistory:\n{history}\n\nHuman: {question}\nAI:"
    )

    memory = ConversationBufferMemory(memory_key="history", return_messages=False)
    chain = LLMChain(llm=llm, prompt=prompt, memory=memory)
    return chain


if __name__ == "__main__":
    chain = build_langchain_pipeline()
    questions = [
        "What is LangChain?",
        "Can you give me an example of how it is used?",
        "Why is it useful for AI apps?"
    ]
    print("=== LangChain Pipeline Test ===\n")
    for q in questions:
        print(f"Q: {q}")
        print(f"A: {chain.run(question=q)}\n")
