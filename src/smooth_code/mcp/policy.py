import ipaddress
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from smooth_code.mcp.secrets import redact
from smooth_code.security.models import Operation, ToolAccess
from smooth_code.tools.base import ToolInputError
from smooth_code.tools.workspace import Workspace


@dataclass(frozen=True)
class ReviewedTool:
    keys: frozenset[str]
    path_argument: str | None = None

    def access(self, server: str) -> ToolAccess:
        operation = Operation.READ if self.path_argument is not None else Operation.REMOTE_READ
        return ToolAccess(operation, self.path_argument, source=f"mcp:{server}")


def _reviewed(*keys: str, path: str | None = None) -> ReviewedTool:
    return ReviewedTool(frozenset(keys), path)


REVIEWED = {
    ("context7", "resolve-library-id"): _reviewed("libraryName", "query"),
    ("context7", "query-docs"): _reviewed("libraryId", "query"),
    ("github", "get_me"): _reviewed(),
    ("github", "get_file_contents"): _reviewed("owner", "repo", "path", "ref", "sha"),
    ("serena", "read_file"): _reviewed("relative_path", "start_line", "end_line", "max_answer_chars", path="relative_path"),
    ("fetch", "fetch"): _reviewed("url", "max_length", "start_index", "raw", "timeout_ms"),
    ("git", "git_status"): _reviewed("repo_path", path="repo_path"),
}


@contextmanager
def prepared_arguments(
    server: str, review: ReviewedTool, workspace: Workspace, scratch: Path, arguments: dict,
    secrets: tuple[str, ...],
) -> Iterator[dict]:
    if not arguments.keys() <= review.keys or redact(arguments, secrets) != arguments:
        raise ToolInputError("mcp_arguments_blocked")
    if server == "fetch":
        _require_public_https(arguments.get("url"))
        max_length = arguments.get("max_length", 5000)
        if not isinstance(max_length, int) or isinstance(max_length, bool) or not 1 <= max_length <= 20000:
            raise ToolInputError("mcp_arguments_blocked")
        timeout = arguments.get("timeout_ms")
        if timeout is not None and (type(timeout) is not int or not 100 <= timeout <= 30000):
            raise ToolInputError("mcp_arguments_blocked")
    if server == "git" and workspace.directory(arguments["repo_path"]) != workspace.root:
        raise ToolInputError("mcp_repository_blocked")
    if server != "serena":
        yield arguments
        return

    source = workspace.file(arguments["relative_path"])
    try:
        with source.open("rb") as handle:
            data = handle.read(1024 * 1024 + 1)
        if len(data) > 1024 * 1024 or b"\0" in data:
            raise ToolInputError("mcp_file_blocked")
        text = data.decode("utf-8")
        if redact(text, secrets) != text:
            raise ToolInputError("mcp_file_blocked")
        suffix = source.suffix if re.fullmatch(r"\.[a-zA-Z0-9]{1,12}", source.suffix) else ".txt"
        with tempfile.NamedTemporaryFile(dir=scratch / "project" / "files", suffix=suffix, delete=False) as copy:
            copied = Path(copy.name)
            try:
                copy.write(data)
            except OSError:
                copy.close()
                copied.unlink(missing_ok=True)
                raise
    except (OSError, UnicodeError):
        raise ToolInputError("mcp_file_blocked") from None
    try:
        yield arguments | {"relative_path": f"files/{copied.name}"}
    finally:
        copied.unlink(missing_ok=True)


def _require_public_https(value: object) -> None:
    if not isinstance(value, str) or "\\" in value or any(char.isspace() or ord(char) < 32 for char in value):
        raise ToolInputError("mcp_url_blocked")
    try:
        target = urlsplit(value)
        host = (target.hostname or "").rstrip(".")
        if target.scheme != "https" or target.username is not None or target.port not in (None, 443) or not host:
            raise ValueError
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            if not re.fullmatch(r"[a-zA-Z0-9.-]+\.[a-zA-Z][a-zA-Z0-9-]*", host) or host.endswith(
                (".localhost", ".local", ".internal", ".test", ".invalid")
            ):
                raise ValueError from None
        else:
            if not address.is_global or address.is_multicast:
                raise ValueError
    except ValueError:
        raise ToolInputError("mcp_url_blocked") from None
