import json
import os


def credential(name: str) -> str:
    return os.environ.get(name, "").strip()


def configured_secrets() -> tuple[str, ...]:
    return tuple(value for name in ("CONTEXT7_API_KEY", "GITHUB_PERSONAL_ACCESS_TOKEN") if (value := credential(name)))


def variants(secrets: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(sorted({item for value in secrets if value for item in (value, json.dumps(value)[1:-1])},
                        key=len, reverse=True))


def redact(value, secrets: tuple[str, ...]):
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[REDACTED]")
    elif isinstance(value, list):
        return [redact(item, secrets) for item in value]
    elif isinstance(value, dict):
        return {redact(key, secrets): redact(item, secrets) for key, item in value.items()}
    return value
