import os
from typing import Iterator, List, Dict


def stream_reply(messages: List[Dict[str, str]], system_prompt: str) -> Iterator[str]:
    groq_key = os.getenv("GROQ_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")

    # 1) Try Groq if GROQ_API_KEY is set
    if groq_key:
        try:
            from groq import Groq

            client = Groq(api_key=groq_key)
            chat_messages = [{"role": "system", "content": system_prompt}] + [
                {"role": m["role"], "content": m["content"]}
                for m in messages
                if m.get("role") in ("user", "assistant") and m.get("content")
            ]
            stream = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=chat_messages,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield delta
            return
        except Exception as e:
            yield f"\n[Groq fallback notice: {e}]\n"

    # 2) Try Gemini if GEMINI_API_KEY is set
    if gemini_key:
        try:
            from google import genai

            client = genai.Client(api_key=gemini_key)
            formatted = []
            for m in messages:
                role = "model" if m.get("role") == "assistant" else "user"
                if m.get("content"):
                    formatted.append({"role": role, "parts": [{"text": m["content"]}]})

            response = client.models.generate_content_stream(
                model="gemini-2.5-flash",
                contents=formatted or "Hello",
                config={"system_instruction": system_prompt},
            )
            for chunk in response:
                if getattr(chunk, "text", None):
                    yield chunk.text
            return
        except Exception as e:
            yield f"\n[Gemini notice: {e}]\n"

    last_user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    yield (
        "API key (`GROQ_API_KEY` அல்லது `GEMINI_API_KEY`) இன்னும் Secrets-இல் அமைக்கப்படவில்லை. "
        f"நீங்கள் கேட்டது: \"{last_user}\""
    )
