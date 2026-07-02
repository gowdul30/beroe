import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
response = llm.invoke([HumanMessage(content="Hello")])
print("TYPE:", type(response.content))
print("CONTENT:", response.content)
