import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

try:
    models = genai.list_models()
    for model in models:
        if "generateContent" in model.supported_generation_methods:
            print(model.name)
except Exception as e:
    print("ERROR:", e)
