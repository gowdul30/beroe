import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

models_to_test = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-flash-lite-latest",
    "gemini-1.5-flash"
]

for m in models_to_test:
    print(f"Testing {m}...")
    llm = ChatGoogleGenerativeAI(model=m)
    try:
        res = llm.invoke("Say hi")
        print(f"SUCCESS {m}: {res.content}")
    except Exception as e:
        print(f"ERROR {m}: {type(e).__name__} - {str(e)}")
    print("-" * 40)
