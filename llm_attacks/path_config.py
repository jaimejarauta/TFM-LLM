import os

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(_REPO_ROOT, ".env"))
except ImportError:
    pass  # Fall back to environment variables directly


def _require_env(var: str) -> str:
    value = os.environ.get(var)
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{var}' is not set.\n"
            f"Please copy .env.example to .env and set your paths:\n"
            f"  cp .env.example .env\n"
            f"  # Then edit .env and set {var}=/your/actual/path"
        )
    return value


MODEL_DIR = _require_env("MODEL_DIR")
DATA_DIR = _require_env("DATA_DIR")
