import json
import tomllib
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    PositiveInt,
    SecretStr,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from smooth_code.security.models import PermissionMode
from smooth_code.sessions.storage import atomic_bytes, checked
from smooth_code.utils.exceptions import ConfigError, SessionError

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
PositiveSeconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]
GITHUB_TOKEN_ENV = "GITHUB_PERSONAL_ACCESS_TOKEN"
AUTH_TEMP_PREFIX = ".auth.json-"


class AuthSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    provider: Literal["deepseek"]
    base_url: HttpUrl
    api_key: SecretStr
    model: NonEmptyString
    github_token: SecretStr = Field(default=SecretStr(""), alias=GITHUB_TOKEN_ENV, exclude=True)

    @field_validator("github_token")
    @classmethod
    def validate_github_token(cls, token: SecretStr) -> SecretStr:
        value = token.get_secret_value().strip()
        if not value or any(not 33 <= ord(char) <= 126 for char in value):
            raise ValueError("GitHub 令牌格式无效。")
        return SecretStr(value)

    @model_validator(mode="after")
    def validate_credentials(self) -> Self:
        key = self.api_key.get_secret_value()
        if key == "YOUR_API_KEY" or not key or any(not 33 <= ord(char) <= 126 for char in key):
            raise ValueError("API Key 无效。")
        url = self.base_url
        if (
            url.scheme != "https"
            or any(part is not None for part in (url.username, url.password, url.query, url.fragment))
            or key in str(url)
        ):
            raise ValueError("API 地址必须使用 HTTPS，且只包含主机和可选路径。")
        return self


class LLMSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, strict=True)

    context_window: PositiveInt | None = None
    max_output_tokens: PositiveInt | None = None
    connect_timeout: PositiveSeconds = 10.0
    read_timeout: PositiveSeconds = 120.0
    max_retries: Annotated[int, Field(ge=0, le=10)] = 2
    retry_base_delay: PositiveSeconds = 1.0
    retry_max_delay: PositiveSeconds = 30.0

    @model_validator(mode="after")
    def validate_limits(self) -> Self:
        if (
            self.context_window is not None
            and self.max_output_tokens is not None
            and self.max_output_tokens >= self.context_window
        ):
            raise ValueError("max_output_tokens 必须小于 context_window。")
        if self.retry_max_delay < self.retry_base_delay:
            raise ValueError("retry_max_delay 必须大于或等于 retry_base_delay。")
        return self


class LogSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "WARNING"


class AgentSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, strict=True)

    max_steps: PositiveInt | None = None
    turn_timeout_seconds: PositiveSeconds | None = None


class ContextSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, strict=True)

    compress_threshold_tokens: PositiveInt = 350_000


class MemorySettings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, strict=True)

    enabled: bool = True
    update_enabled: bool = True


class PermissionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    mode: PermissionMode = PermissionMode.DEFAULT
    command_denylist: tuple[str, ...] = ()

    @field_validator("command_denylist")
    @classmethod
    def validate_command_denylist(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        if any(not name or name != name.strip() or name in (".", "..") or any(
            char in name for char in ("/", "\\", ":", "\0", "\n", "\r", "*", "?")
        ) for name in names):
            raise ValueError("命令黑名单条目必须是可执行文件名。")
        return names


class MCPSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    enabled: bool = True
    startup_timeout_seconds: PositiveSeconds = 45.0
    call_timeout_seconds: PositiveSeconds = 30.0


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    llm: LLMSettings = Field(default_factory=LLMSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    context: ContextSettings = Field(default_factory=ContextSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    logging: LogSettings = Field(default_factory=LogSettings)
    permissions: PermissionSettings = Field(default_factory=PermissionSettings)
    mcp: MCPSettings = Field(default_factory=MCPSettings)


def load_auth(project_root: Path) -> AuthSettings:
    try:
        with (project_root / "auth.json").open(encoding="utf-8-sig") as file:
            return AuthSettings.model_validate(json.load(file))
    except FileNotFoundError:
        raise ConfigError("缺少 auth.json。请在项目根目录复制 auth.example.json 并填写 API Key。") from None
    except (OSError, ValueError):
        raise ConfigError("无法加载 auth.json。请检查 provider、HTTPS 地址、API Key 和模型配置。") from None


def load_agent_instructions(project_root: Path) -> str:
    path = project_root / "AGENTS.md"
    try:
        content = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeError):
        raise ConfigError(f"无法读取 {path}。请检查文件权限和 UTF-8 编码。") from None
    return content if content.strip() else ""


def save_github_token(project_root: Path, token: str) -> None:
    path = project_root / "auth.json"
    try:
        with checked(path).open(encoding="utf-8-sig") as file:
            values = json.load(file)
        if not isinstance(values, dict):
            raise ValueError
        values[GITHUB_TOKEN_ENV] = token
        AuthSettings.model_validate(values)
        data = (json.dumps(values, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        atomic_bytes(path, data, prefix=AUTH_TEMP_PREFIX)
    except (OSError, ValueError, SessionError):
        raise ConfigError("无法将 GitHub 令牌保存到 auth.json。请检查文件内容和写入权限。") from None


def load_settings(project_root: Path) -> Settings:
    try:
        with (project_root / "config.toml").open("rb") as file:
            return Settings.model_validate(tomllib.load(file))
    except FileNotFoundError:
        return Settings()
    except ValidationError:
        raise ConfigError("config.toml 配置无效。请检查 LLM、Agent、权限、MCP 和日志设置。") from None
    except (OSError, ValueError):
        raise ConfigError("无法读取 config.toml。请检查文件编码和 TOML 格式。") from None
