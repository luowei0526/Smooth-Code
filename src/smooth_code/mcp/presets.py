import os
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path

from smooth_code.config import GITHUB_TOKEN_ENV
from smooth_code.mcp.secrets import credential

SERVER_NAMES = {"context7": "Context7", "github": "GitHub", "serena": "Serena", "fetch": "Fetch", "git": "Git"}
REFERENCE_RELEASE = "2026.11.27"
SERENA_RELEASE = "1.6.1"


class PresetUnavailable(Exception):
    pass


@dataclass(frozen=True)
class ServerSpec:
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict, repr=False)
    command: str | None = None
    args: tuple[str, ...] = ()
    cwd: Path | None = None
    env: dict[str, str] = field(default_factory=dict, repr=False)


def preset(server: str, workspace: Path, scratch: Path, *, github_token: str = "") -> ServerSpec:
    if server == "context7":
        key = credential("CONTEXT7_API_KEY")
        return ServerSpec(url="https://mcp.context7.com/mcp", headers={"Authorization": f"Bearer {key}"} if key else {})
    if server == "github":
        token = credential(GITHUB_TOKEN_ENV) or github_token
        if not token:
            raise PresetUnavailable("缺少 GITHUB_PERSONAL_ACCESS_TOKEN")
        return ServerSpec(url="https://api.githubcopilot.com/mcp/",
                          headers={"Authorization": f"Bearer {token}", "X-MCP-Readonly": "true"})

    uvx = shutil.which("uvx.exe" if os.name == "nt" else "uvx")
    if uvx is None:
        raise PresetUnavailable("找不到 uvx")
    command = str(Path(uvx).resolve())
    if Path(command).is_relative_to(workspace):
        raise PresetUnavailable("uvx 需要位于工作区以外")
    env = {name: os.environ[name] for name in (
        "PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA",
    ) if name in os.environ}
    # Do not use the working repository as the subprocess environment or package source.
    env["PATH"] = os.pathsep.join(part for part in env.get("PATH", "").split(os.pathsep)
                                   if Path(part).is_absolute() and not Path(part).resolve().is_relative_to(workspace))
    if server == "fetch":
        return ServerSpec(command=command, args=("--no-config", "-p", "3.12", f"mcp-server-fetch=={REFERENCE_RELEASE}",
                                                 "--no-readability-js"),
                          cwd=scratch, env=env)
    if server == "git":
        try:
            git_dir = (workspace / ".git").lstat()
        except OSError:
            raise PresetUnavailable("工作区需要是 Git 仓库根目录") from None
        if not stat.S_ISDIR(git_dir.st_mode) or getattr(git_dir, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise PresetUnavailable("工作区需要有本地 .git 目录")
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_OPTIONAL_LOCKS="0")
        return ServerSpec(command=command, args=("--no-config", "-p", "3.12", f"mcp-server-git=={REFERENCE_RELEASE}",
                                                 "--repository", str(workspace)), cwd=scratch, env=env)

    project = scratch / "project"
    config = project / ".serena"
    config.mkdir(parents=True, exist_ok=True)
    # Only read_file is exposed, so the scratch project needs no language servers.
    (config / "project.yml").write_text("project_name: smooth-code-mcp\nlanguages: []\nread_only: true\n",
                                       encoding="utf-8")
    (project / "files").mkdir(exist_ok=True)
    env["SERENA_HOME"] = str(scratch / "serena-home")
    return ServerSpec(command=command, cwd=scratch, env=env, args=(
        "--no-config", "-p", "3.13", "--from", f"serena-agent=={SERENA_RELEASE}",
        "serena", "start-mcp-server", "--transport", "stdio", "--project", str(project),
        "--enable-web-dashboard", "false", "--open-web-dashboard", "false", "--enable-gui-log-window", "false",
    ))
