"""One place to call the LLM, so switching providers is a one-line change.

Pick a provider with the LLM_PROVIDER env var: "gemini" (default) or "groq".
  Gemini: get a free key at https://aistudio.google.com  -> set GEMINI_API_KEY
  Groq:   get a free key at https://console.groq.com     -> set GROQ_API_KEY

Free-tier model names and limits change often. If you get a "model not found"
error, open the provider's model list and update the names below.
"""
import os
from dotenv import load_dotenv
load_dotenv()

PROVIDER = os.environ.get("LLM_PROVIDER", "gemini").lower()

GEMINI_MODEL = "gemini-2.5-flash"
GROQ_MODEL = "openai/gpt-oss-120b"


def generate(prompt: str) -> str:
    if PROVIDER == "gemini":
        from google import genai
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        return resp.text
    if PROVIDER == "groq":
        from groq import Groq
        client = Groq(api_key=os.environ["GROQ_API_KEY"])
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content
    raise ValueError(f"Unknown LLM_PROVIDER: {PROVIDER}")


if __name__ == "__main__":
    print(generate("Say hello in five words."))
