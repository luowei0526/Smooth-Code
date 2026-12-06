import json
import logging
import re
from pathlib import Path, PureWindowsPath

import yaml
from pydantic import JsonValue

from smooth_code.security.models import Operation, ToolAccess
from smooth_code.tools.base import Tool, ToolInputError
from smooth_code.tools.schemas import Arguments, RelativePath, make_tool
from smooth_code.tools.workspace import Workspace
from smooth_code.utils.exceptions import AgentError

_ROOT = Path(__file__).resolve().parent
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_LOG = logging.getLogger(__name__)
_READ = ToolAccess(Operation.PURE, parallel_safe=True)


class LoadSkill(Arguments):
    name: str


class ReadSkillResource(LoadSkill):
    relative_path: RelativePath


def _metadata(path: Path) -> tuple[str, str]:
    with path.open(encoding="utf-8-sig") as file:
        if file.readline().rstrip("\n") != "---":
            raise ValueError
        header = []
        for line in file:
            if line.rstrip("\n") == "---":
                break
            header.append(line)
        else:
            raise ValueError
    data = yaml.safe_load("".join(header))
    if not isinstance(data, dict):
        raise ValueError
    name = data.get("name")
    description = data.get("description")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError
    if not isinstance(description, str) or not description.strip():
        raise ValueError
    return name, " ".join(description.split())


class SkillCatalog:
    def __init__(self, root: Path | None = None) -> None:
        root = _ROOT if root is None else root
        self._workspace: Workspace | None = None
        self._skills: dict[str, tuple[str, str]] = {}
        try:
            directories = sorted(root.iterdir())
            self._workspace = Workspace(root)
        except FileNotFoundError:
            return
        except (OSError, AgentError):
            _LOG.warning("无法读取技能目录 %r。", str(root))
            return
        duplicates = set()
        for directory in directories:
            manifest = f"{directory.name}/SKILL.md"
            try:
                if not (directory / "SKILL.md").is_file():
                    continue
                path = self._workspace.file(manifest)
                name, description = _metadata(path)
            except ToolInputError as error:
                if error.code != "not_found":
                    _LOG.warning("无法加载技能 %r（%s）。", manifest, error.code)
                continue
            except (OSError, ValueError, yaml.YAMLError):
                _LOG.warning("无法读取技能 %r 的 YAML 元数据。", manifest)
                continue
            if name in duplicates:
                continue
            if name in self._skills:
                del self._skills[name]
                duplicates.add(name)
                _LOG.warning("技能名称 %r 重复，已跳过同名技能。", name)
                continue
            self._skills[name] = directory.name, description

    def prompt(self) -> str:
        if not self._skills:
            return ""
        entries = [{"name": name, "description": self._skills[name][1]} for name in sorted(self._skills)]
        return (
            "可用技能目录。根据简介选择相关技能，用 LoadSkill 按名称加载说明。"
            "用 ReadSkillResource 读取技能引用的相对路径。\n"
            + json.dumps(entries, ensure_ascii=False, separators=(",", ":"))
        )

    def tools(self) -> tuple[Tool, ...]:
        if not self._skills:
            return ()
        return (
            make_tool("LoadSkill", "按名称读取技能的完整 SKILL.md。", LoadSkill, self._load, access=_READ),
            make_tool("ReadSkillResource", "读取技能目录中的 UTF-8 文本文件。", ReadSkillResource,
                      self._read_resource, access=_READ),
        )

    async def _load(self, args: LoadSkill) -> JsonValue:
        return self._read(args.name, "SKILL.md")

    async def _read_resource(self, args: ReadSkillResource) -> JsonValue:
        return self._read(args.name, args.relative_path)

    def _read(self, name: str, relative_path: str) -> JsonValue:
        if name not in self._skills:
            raise ToolInputError("unknown_skill", result={"available": sorted(self._skills)})
        if Path(relative_path).is_absolute() or PureWindowsPath(relative_path).anchor:
            raise ToolInputError("invalid_path")
        assert self._workspace is not None
        directory, _ = self._skills[name]
        path = self._workspace.file(f"{directory}/{relative_path}")
        try:
            content = path.read_text(encoding="utf-8-sig")
        except UnicodeError:
            raise ToolInputError("invalid_encoding") from None
        if "\x00" in content:
            raise ToolInputError("invalid_encoding")
        return {"name": name, "relative_path": relative_path, "content": content}
