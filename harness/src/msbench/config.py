"""Run settings.

Local values come from harness/.env. A variable already set in the process
environment stays as it is. The API key is MS_API_KEY in that file, never a flag.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(RuntimeError):
    pass


# Per-step output cap (reasoning included) and wall-clock limit per attempt.
DEFAULT_MAX_TOKENS = 131072
DEFAULT_DEADLINE = 2700.0


@dataclass(frozen=True)
class Settings:
    base: str
    model: str
    protocol: str
    temperature: float
    max_retries: int
    samples: int
    timeout: float
    track: str
    binary: str | None
    max_tokens: int | None = DEFAULT_MAX_TOKENS
    deadline: float | None = DEFAULT_DEADLINE
    extra_body: dict = field(default_factory=dict)
    prompt_version: str = "v0"
    board_format: str = "table"
    workers: int = 1
    idle_timeout: float | None = 300.0


def project_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def default_dotenv() -> Path:
    return project_dir() / ".env"


def api_key() -> str:
    load_dotenv()
    return os.environ.get("MS_API_KEY", "")


def load_dotenv() -> None:
    """Fill unset variables from the env file. Existing process values stay."""
    for path in dotenv_paths():
        if not path.is_file():
            continue
        for key, value in parse_dotenv(path.read_text(encoding="utf-8-sig")):
            os.environ.setdefault(key, value)


def dotenv_paths() -> list[Path]:
    if "MS_ENV_FILE" in os.environ:
        raw = os.environ["MS_ENV_FILE"].strip()
        if not raw:
            return []
        return [Path(raw)]
    return [default_dotenv()]


def parse_dotenv(text: str) -> list[tuple[str, str]]:
    pairs = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not _env_name(key):
            continue
        pairs.append((key, _unquote(value.strip())))
    return pairs


def load_settings(args) -> Settings:
    load_dotenv()
    temperature = _float(args, "temperature", "MS_TEMPERATURE", 0.0)
    samples = _int(args, "samples", "MS_SAMPLES", 1)
    if temperature < 0:
        raise ConfigError("temperature must be >= 0")
    if samples < 1:
        raise ConfigError("samples must be at least 1")
    if temperature == 0 and samples != 1:
        raise ConfigError("temperature 0 samples each position once; raise MS_TEMPERATURE to resample")
    max_retries = _int(args, "max_retries", "MS_MAX_RETRIES", 2)
    timeout = _float(args, "timeout", "MS_TIMEOUT", 120.0)
    if max_retries < 0:
        raise ConfigError("max_retries must be >= 0")
    if timeout <= 0:
        raise ConfigError("timeout must be > 0")
    base = _text(args, "base", "MS_API_BASE", "")
    max_tokens = _int(args, "max_tokens", "MS_MAX_TOKENS", DEFAULT_MAX_TOKENS)
    if max_tokens < 0:
        raise ConfigError("max_tokens must be >= 0 (0 leaves it unset)")
    deadline = _float(args, "deadline", "MS_DEADLINE", DEFAULT_DEADLINE)
    if deadline < 0:
        raise ConfigError("deadline must be >= 0 (0 disables it)")
    idle_timeout = _float(args, "idle_timeout", "MS_IDLE_TIMEOUT", 300.0)
    if idle_timeout < 0:
        raise ConfigError("idle_timeout must be >= 0 (0 disables it)")
    workers = _int(args, "workers", "MS_WORKERS", 1)
    if workers < 1:
        raise ConfigError("workers must be at least 1")
    raw_extra = _text(args, "extra_body", "MS_EXTRA_BODY", "")
    try:
        extra_body = json.loads(raw_extra) if raw_extra.strip() else {}
    except json.JSONDecodeError as error:
        raise ConfigError(f"MS_EXTRA_BODY must be a JSON object: {error}") from error
    if not isinstance(extra_body, dict):
        raise ConfigError("MS_EXTRA_BODY must be a JSON object")
    prompt_version = _text(args, "prompt_version", "MS_PROMPT_VERSION", "v0")
    board_format = _text(args, "board_format", "MS_BOARD_FORMAT", "table")
    from msbench.prompt import BOARD_FORMATS, PROMPT_VERSIONS

    if prompt_version not in PROMPT_VERSIONS:
        raise ConfigError(f"prompt version must be one of {', '.join(PROMPT_VERSIONS)}")
    if board_format not in BOARD_FORMATS:
        raise ConfigError(f"board format must be one of {', '.join(BOARD_FORMATS)}")
    return Settings(
        base=base.rstrip("/"),
        model=_text(args, "model", "MS_MODEL", ""),
        protocol=_text(args, "protocol", "MS_PROTOCOL", "instruct"),
        temperature=temperature,
        max_retries=max_retries,
        samples=samples,
        timeout=timeout,
        track=_text(args, "track", "MS_TRACK", "adhoc"),
        binary=_optional_text(args, "binary", "MSENGINE"),
        max_tokens=max_tokens or None,
        deadline=deadline or None,
        extra_body=extra_body,
        prompt_version=prompt_version,
        board_format=board_format,
        workers=workers,
        idle_timeout=idle_timeout or None,
    )


def require_api(settings: Settings, key: str) -> None:
    env_file = default_dotenv()
    if not settings.base:
        raise ConfigError(
            f"set MS_API_BASE in {env_file} or pass --base. The base is an API root ending in /v1."
        )
    if not settings.base.startswith(("http://", "https://")):
        raise ConfigError("MS_API_BASE must start with http:// or https://")
    if not settings.model:
        raise ConfigError(f"set MS_MODEL in {env_file} or pass --model")
    if not key:
        raise ConfigError(f"write MS_API_KEY into {env_file}")


def _env_name(key: str) -> bool:
    if not key or key[0].isdigit():
        return False
    return all(char.isalnum() or char == "_" for char in key)


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    if " #" in value:
        return value.split(" #", 1)[0].rstrip()
    return value


def _text(args, name: str, env_name: str, default: str) -> str:
    value = _optional_text(args, name, env_name)
    return default if value is None else value


def _optional_text(args, name: str, env_name: str) -> str | None:
    flag = getattr(args, name, None)
    if flag is not None and str(flag) != "":
        return str(flag)
    env = os.environ.get(env_name)
    if env:
        return env
    return None


def _int(args, name: str, env_name: str, default: int) -> int:
    raw = _text(args, name, env_name, str(default))
    try:
        return int(raw)
    except ValueError as error:
        raise ConfigError(f"{env_name} needs an integer, got {raw}") from error


def _float(args, name: str, env_name: str, default: float) -> float:
    raw = _text(args, name, env_name, str(default))
    try:
        return float(raw)
    except ValueError as error:
        raise ConfigError(f"{env_name} needs a number, got {raw}") from error
