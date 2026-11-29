import json
import os

from .settings import PROJECT_ROOT


def load_credentials(config_file: str = "config.json") -> None:
    """Put the API key and base URL in the environment (LangChain reads them from there)."""
    key = os.environ.get("OPENAI_API_KEY")
    base = os.environ.get("OPENAI_BASE_URL")
    if not key:
        path = PROJECT_ROOT / config_file
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Create it with API_KEY and OPENAI_API_BASE.")
        cfg = json.loads(path.read_text(encoding="utf-8"))
        key = cfg.get("API_KEY")
        base = base or cfg.get("OPENAI_API_BASE")
    if not key:
        raise ValueError("API_KEY is missing in config.json")
    os.environ["OPENAI_API_KEY"] = key
    if base:
        os.environ["OPENAI_BASE_URL"] = base