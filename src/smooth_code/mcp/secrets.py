import json
import os

from smooth_code.config import GITHUB_TOKEN_ENV, AuthSettings


def credential(name: str) -> str:
    return os.environ.get(name, "").strip()


def configured_secrets(auth: AuthSettings | None = None) -> tuple[str, ...]:
    values = [credential("CONTEXT7_API_KEY"), credential(GITHUB_TOKEN_ENV)]
    if auth is not None:
        values.append(auth.github_token.get_secret_value())
    return tuple(value for value in dict.fromkeys(values) if value)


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
