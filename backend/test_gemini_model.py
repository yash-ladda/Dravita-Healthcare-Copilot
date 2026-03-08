import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()  # load your .env file
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

print("🔍 Checking available Gemini models...\n")

for m in genai.list_models():
    if "generateContent" in m.supported_generation_methods:
        print(m.name)
