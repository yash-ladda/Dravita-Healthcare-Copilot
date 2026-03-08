import google.generativeai as genai
import json
import os
from dotenv import load_dotenv

load_dotenv()

# Configure Gemini API
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def parse_user_query(user_query: str):
    """
    Extract structured insurance-related entities using Gemini API.
    """

    prompt = f"""
    You are an AI system that extracts structured information from user queries
    about health insurance. Be smart and infer details when possible
    (for example, “I’m 30” → age=30, “for my parents” → dependents=parents).

    User Query:
    "{user_query}"

    Extract ALL relevant details and output strictly as JSON with this format:
    {{
      "age": [],
      "gender": [],
      "conditions": [],
      "coverage": [],
      "policy_type": [],
      "benefits": [],
      "duration": [],
      "sum_insured": [],
      "dependents": [],
      "location": [],
      "provider": [],
      "plan_category": [],
      "other_relevant_info": []
    }}
    """

    try:
        # Use Gemini-1.5-flash for fast entity extraction
        model = genai.GenerativeModel("models/gemini-2.5-flash")
        response = model.generate_content(prompt)

        # Get model output text
        text = response.text.strip()

        # Find JSON structure inside the response
        json_start = text.find("{")
        json_end = text.rfind("}")
        json_part = text[json_start:json_end + 1]

        # Parse as JSON
        entities = json.loads(json_part)
        return entities

    except Exception as e:
        print(f"⚠️ Gemini entity extraction failed: {e}")
        # Return empty entity structure on failure
        return {
            "age": [], "gender": [], "conditions": [], "coverage": [],
            "policy_type": [], "benefits": [], "duration": [], "sum_insured": [],
            "dependents": [], "location": [], "provider": [], "plan_category": [],
            "other_relevant_info": []
        }
