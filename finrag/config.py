"""All settings in one place. Any of them can be overridden in a .env file (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("FINRAG_DATA_DIR", ROOT / "data"))
DB_DIR = Path(os.getenv("FINRAG_DB_DIR", ROOT / "chroma_db"))
PARSED_DIR = DATA_DIR / "parsed"    # structured JSON for each processed document
IMAGES_DIR = DATA_DIR / "images"    # extracted charts + cached captions
UPLOADS_DIR = DATA_DIR / "uploads"  # PDFs uploaded through the app

EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")

# Free-tier model names get retired often: change them in .env, not in the code.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()  # "groq" or "gemini"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", GEMINI_MODEL)

CHUNK_SIZE = 800        # characters per text chunk
CHUNK_OVERLAP = 100
TABLE_MAX_CHARS = 1500  # bigger tables are split by rows (header repeated)


def rel(path) -> str:
    """Path relative to the project root with forward slashes (what we store in JSON / Chroma)."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def resolve(path) -> Path:
    """Inverse of rel(): turn a stored path back into a usable one."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
