import json
import os
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    temp.replace(path)


def load_environment():
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass


def configured(name):
    return bool(os.getenv(name, "").strip())


def artifact_path(relative):
    """Registry entries created on Windows must also work on Linux runners."""
    path = ROOT / Path(str(relative).replace("\\", "/"))
    if not path.resolve().is_relative_to((ROOT/"models").resolve()):
        raise ValueError("Artifact must stay within the models directory")
    return path
