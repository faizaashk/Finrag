"""All LLM calls live here: text generation (Groq or Gemini) and chart captioning (Gemini vision)."""
import os
import time

from . import config

VISION_PROMPT = """You are indexing a figure from a financial report so it can be found by search.
Write plain text with these parts:
1. One sentence: what kind of figure this is and its title.
2. Axes, units and legend entries.
3. Every data value you can read, one per line as "label: value".
Use exactly the values printed on the figure. If a value is NOT printed and you are
estimating it from bar heights or positions, mark it "(approx.)". Never invent anything
that is not visible.
Caption from the document (may be empty): {hint}"""


def _key(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Add it to your .env file (see .env.example).")
    return value


def _retry(fn, attempts: int = 3):
    """Retry on rate-limit errors (429) with a growing pause; other errors are raised at once."""
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - provider SDKs raise many error types
            limited = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) or "rate limit" in str(e).lower()
            if i == attempts or not limited:
                raise
            time.sleep(10 * i)


def generate(prompt: str) -> str:
    """Send a prompt to the configured provider and return the text of the reply."""
    if config.LLM_PROVIDER == "groq":
        from groq import Groq

        client = Groq(api_key=_key("GROQ_API_KEY"))
        return _retry(lambda: client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
        ).choices[0].message.content)
    if config.LLM_PROVIDER == "gemini":
        from google import genai

        client = genai.Client(api_key=_key("GEMINI_API_KEY"))
        return _retry(lambda: client.models.generate_content(model=config.GEMINI_MODEL, contents=prompt).text)
    raise ValueError(f"Unknown LLM_PROVIDER '{config.LLM_PROVIDER}' (use 'groq' or 'gemini')")


def describe_image(png_bytes: bytes, hint: str = "") -> str:
    """Describe a chart with a vision model. Always uses Gemini (needs GEMINI_API_KEY)."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=_key("GEMINI_API_KEY"))
    contents = [types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                VISION_PROMPT.format(hint=hint or "none")]
    return _retry(lambda: client.models.generate_content(
        model=config.GEMINI_VISION_MODEL, contents=contents).text.strip())
