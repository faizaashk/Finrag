"""Describe an image with a vision model (Gemini free tier).
Needs GEMINI_API_KEY (get one free at https://aistudio.google.com), in .env or the terminal.
"""
import os
import time
from dotenv import load_dotenv

load_dotenv()
GEMINI_VISION_MODEL = "gemini-3.5-flash-lite" # if "model not found", pick a current one in AI Studio

PROMPT = """You are indexing a figure from a financial report so it can be found by search.
Write plain text with these parts:
1. One sentence: what kind of figure this is and its title.
2. Axes, units and legend entries.
3. Every data value you can read, one per line as "label: value".
Use exactly the values printed on the figure. If a value is NOT printed and you are
estimating it from bar heights or positions, mark it "(approx.)". Never invent anything
that is not visible.
Caption from the document (may be empty): {hint}"""


def describe_image(png_bytes: bytes, hint: str = "") -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    contents = [types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                PROMPT.format(hint=hint or "none")]
    for attempt in range(1, 5):
        try:
            return client.models.generate_content(model=GEMINI_VISION_MODEL, contents=contents).text.strip()
        except Exception as e:  # free tier rate limits (429) -> wait and retry
            if attempt == 4 or not ("429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)):
                raise
            time.sleep(20 * attempt)
