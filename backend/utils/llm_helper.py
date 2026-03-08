import os
import json
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def generate_llm_reply(user_message, results=None, context=None):
    """
    Generate a professional, structured, and context-aware chatbot reply.
    Uses Groq’s Llama-3.3-70B model and includes knowledge graph relationships.
    """
     # === 1. Detect user intent ===
    small_talk = ["hi", "hello", "hey", "how are you", "good morning", "good evening", "what's up"]
    general_info = ["health insurance", "insurance policy", "insurance meaning", "what is health insurance"]
    wants_details = ["feature", "benefit", "coverage", "details", "comparison", "plan details"]

    lower_msg = user_message.lower()

    # Detect whether the user is asking for an explanation or detailed info
    detailed_query = any(word in lower_msg for word in [
        "what is", "explain", "meaning", "health insurance", "coverage", "benefits"
    ])

    # 1️⃣ Small Talk (greetings or casual chat)
    if any(word in lower_msg for word in small_talk):
        prompt = (
            "You are Dravita — a smart, friendly, and interactive healthcare co-pilot. "
            "The user wants to understand health insurance. "
            "Explain it naturally, as if you’re personally guiding them through it. "
            "Use clear section titles with emojis (🩺 💡 🏥 🇮🇳 💰). "
            "Use '-' for bullet points to list subpoints clearly (like benefits, types, or examples). "
            "Avoid markdown (** or #) or symbols other than '-'. "
            "Keep each paragraph short (2–4 lines) and conversational. "
            "Always end with one polite, engaging question to keep the conversation going. "
            "Do not give static replies — make the explanation dynamic and human every time."
            f"\n\nUser: {user_message}"
        )

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=700,
            temperature=0.7
        )

        return response.choices[0].message.content.strip()

    # 2️⃣ General Info Request (user asks “what is health insurance”)
    elif any(word in lower_msg for word in general_info):
        prompt = (
            "You are Dravita — a professional but friendly health insurance co-pilot. "
            "Explain health insurance clearly and simply in 3 sections: What It Means, Why It Matters, and Types of Plans. "
            "Within sections, use '•' for bullet points to list key ideas clearly. "
            "Leave one blank line inside a section and two blank lines between sections for readability. "
            "Avoid markdown (** or #) or symbols other than '-'. "
            "Avoid using too many bullet points or long paragraphs. "
            "Keep the tone professional yet approachable. "
            "At the end, ask one clear next question like: "
            "'Would you like me to explain family coverage or government schemes next?' "
            f"\n\nUser: {user_message}"
        )

        response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=700,
        temperature=0.7
        )

        # 🧩 Return result here
        return response.choices[0].message.content.strip()
    
    # 3️⃣ If user asks about lowest or cheap premium
    elif any(word in lower_msg for word in ["lowest premium", "cheap plan", "low cost", "affordable plan", "budget policy"]):
        prompt = (
            "You are Dravita — a professional healthcare insurance co-pilot. "
            "The user wants to find the most affordable or lowest-premium health insurance policy. "
            "Explain clearly how premiums depend on factors like age, location, and coverage. "
            "If you have access to policies, briefly mention 1–2 example policies that are known for low premiums (like Acko or Sarvah). "
            "Write in a concise, structured way — 2–4 lines per paragraph. "
            "End with a 'Next Step:' question that politely asks for age or family type to refine the recommendation."
            f"\n\nUser: {user_message}"
        )

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=700,
            temperature=0.7
        )

        return response.choices[0].message.content.strip()

    base_prompt = (
        "You are Dravita — a smart and friendly healthcare insurance co-pilot. "
        "Your role is to have a natural back-and-forth conversation with users to guide them toward the best health insurance policy. "

        "Speak like a professional healthcare advisor — confident, calm, and clear. "
        "Keep the tone formal and respectful, not overly friendly or casual. "

        "Avoid repeating details the user has already provided. "
        "Use short, clear sentences (2–4 lines per paragraph) and natural flow. "
        "Always format responses with clear visual separation between sections. "
        "Use emojis (🩺, 💡, 🏥, 💰, 🇮🇳) only when explaining or presenting detailed information. "
        "Do NOT use emojis for short or conversational replies — keep those simple and professional. "
        "When emojis are used, start each major section with one (e.g., 🩺 What It Means, 💡 Why It Matters). "
        "Within sections, use '•' for bullet points to list key ideas clearly. "
        "Leave one blank line inside a section and two blank lines between sections for readability. "
        "Ensure no paragraph exceeds 3 lines. "
        "Do not use markdown symbols (*, #, etc.) — only plain text. "

        "If describing topics like 'What It Means', 'Why It Matters', or 'Policy Details', always format them clearly with short bullet points underneath and proper spacing. "
        "Always use bullet points (•) for key ideas inside each section, and add one blank line between sections for readability. "
        "When referring to policy information: "
        "- If the user does NOT ask for specific details, provide a general overview only (for example: “the coverage and benefits depend on the plan type”). "
        "- If the user explicitly asks for details, such as ‘coverage’, ‘benefits’, ‘features’, or ‘sum insured’, include full information (like coverage points, waiting period, and sum insured range). "
        "Maintain a clean, structured, easy-to-read style that feels natural and conversational. Avoid overwhelming the user with data unless it’s requested. "

        "When showing multiple policies, summarize briefly with clarity — avoid overwhelming the user with too much data at once. "
        "Only use '•' for bullet points if the user explicitly asks for 'details', 'features', or 'comparison'. "
        "Use line spacing properly so the reply is easy to read. "
        "When giving explanations, sound confident and human — not like a report. "
        "If needed, structure information in sections (like What It Means, Why It Matters, and Suggested Policies), "
        "but write in plain text without markdown or special characters. "
        "Always end your response with a clearly separated 'Next Step:' line that asks one thoughtful, guiding question to keep the conversation going. "
        "Avoid robotic phrases like 'Based on your query' or 'I have identified'. Instead, speak naturally — for example, 'Here are a few options you might consider' or 'Let’s explore this further together.' "
    )

    # Dynamically adjust emoji usage based on query type
    if detailed_query:
        base_prompt = base_prompt.replace(
            "Do NOT use emojis for short or conversational replies — keep those simple and professional.",
            "This is an informative query — use emojis to make sections visually clear."
        )
    else:
        base_prompt = base_prompt.replace(
            "Use emojis (🩺, 💡, 🏥, 💰, 🇮🇳) only when explaining or presenting detailed information.",
            "Avoid emojis for this response — keep it professional and simple."
        )


    # Extract knowledge graph and explanation context
    graph_summary = ""
    explanations_text = ""

    if context:
        if "graph_summary" in context:
            graph_summary = context["graph_summary"]
        if "explanations" in context:
            explanations_list = context["explanations"]
            if isinstance(explanations_list, list):
                explanations_text = "\n".join(
                    f"- {e.get('explanation', '')}" for e in explanations_list
                )

    # Build policy details from metadata
    policy_context = ""
    if results and len(results) > 0:
        for r in results:
            name = r.get("policy_name", "Unnamed Policy")
            provider = r.get("provider", "Unknown Provider")
            policy_type = r.get("type", "N/A")

            meta_file = f"metadata_extraction/outputs/metadata/{name.replace(' ', '_')}.json"
            if os.path.exists(meta_file):
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                sum_insured = meta.get("sum_insured", "Not mentioned")
                waiting_period = meta.get("waiting_period", "Usually 2–4 years")
                coverage = ", ".join(meta.get("coverage", [])) or "General coverage"
                benefits = ", ".join(meta.get("benefits", [])) or "Basic benefits"
            else:
                sum_insured = "Typically ₹3L–₹10L"
                waiting_period = "2–4 years"
                coverage = "Covers hospitalization and diagnostics"
                benefits = "Cashless treatment and preventive check-ups"

            if any(word in lower_msg for word in wants_details):
                policy_context += (
                    f"\n{name} ({provider})\n"
                    f"- Type: {policy_type}\n"
                    f"- Coverage: {coverage}\n"
                    f"- Benefits: {benefits}\n"
                    f"- Sum Insured: {sum_insured}\n"
                    f"- Waiting Period: {waiting_period}\n"
                )
            else:
                policy_context += (
                    f"\n{name} ({provider})\n"
                    f"- Type: {policy_type}\n"
                    f"- Coverage and benefits vary depending on plan type.\n"
                )

    else:
        policy_context = "No directly matching policies were found."

    # === Final Prompt for LLM ===
    prompt = f"""{base_prompt}

User Message:
{user_message}

Extracted Entities:
{context.get('entities', {}) if context else 'N/A'}

Knowledge Graph Summary:
{graph_summary or 'No relationship graph available.'}

Policy Context:
{policy_context}

Explanations (from rule-based logic):
{explanations_text or 'None provided.'}

Generate a professional, natural-language response with:
- Clear structure and short paragraphs
- Policies summarized neatly
- Graph insights used where relevant
- One 'Next Step:' question to continue the conversation
"""

    # === Call Groq LLM ===
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=400,
        temperature=0.6
    )

    reply = response.choices[0].message.content.strip()

    # Cleanup for readability (preserve spacing and visual formatting)
    cleaned_lines = []
    for line in reply.splitlines():
        line = line.rstrip()
        line = line.replace("**", "").replace("#", "").replace("* ", "• ")
        cleaned_lines.append(line)

    reply = "\n".join(cleaned_lines)
    reply = reply.replace("\n\n\n", "\n\n")

    # === Clean spacing and handle emojis ===
    emoji_headers = ["🩺", "💡", "🏥", "💰", "🇮🇳"]

    # Add line breaks only before emojis that are NOT at the start
    for emoji in emoji_headers:
        reply = reply.replace(f"\n{emoji}", f"<br><br>{emoji}")
        reply = reply.replace(f" {emoji}", f"<br><br>{emoji}")

    # If emojis are used, don't add <br> globally before text
    if any(e in reply for e in emoji_headers):
        reply = reply.replace("\n", "<br>")
    else:
        # For text-only responses, keep clean formatting (no top gap)
        reply = reply.strip().replace("\n", "<br>")

    return reply