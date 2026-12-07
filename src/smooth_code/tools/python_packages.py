import asyncio
import re
import stat
import sysconfig
from collections.abc import Callable, Iterator
from email.parser import BytesHeaderParser
from pathlib import Path
from typing import Annotated, Literal

from pydantic import StringConstraints

from smooth_code.security.models import Operation, ToolAccess
from smooth_code.tools.base import Tool, ToolInputError
from smooth_code.tools.schemas import Arguments, make_tool
from smooth_code.tools.workspace import Workspace

_NAME = r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,126}[A-Za-z0-9])?$"
_VERSION = re.compile(r"[0-9][A-Za-z0-9_.!+\-]{0,127}")
_METADATA_BYTES = 64 * 1024


class PackageVersionArguments(Arguments):
    package: Annotated[str, StringConstraints(pattern=_NAME)]
    environment: Literal["current", "workspace"] = "current"


def python_package_tool(workspace: Workspace) -> Tool:
    async def version(args: PackageVersionArguments) -> dict[str, str]:
        name = _normalize(args.package)
        if args.environment == "current":
            paths = sysconfig.get_paths()
            sites = dict.fromkeys(Path(paths[key]) for key in ("purelib", "platlib"))
        else:
            sites = _workspace_sites(workspace.root / ".venv")
        found_site = False
        for site in sites:
            if not _safe_kind(site, stat.S_ISDIR):
                continue
            found_site = True
            for index, directory in enumerate(site.iterdir()):
                if index % 128 == 0:
                    await asyncio.sleep(0)
                stem, suffix = directory.stem, directory.suffix
                if suffix != ".dist-info" or _normalize(stem.rpartition("-")[0]) != name:
                    continue
                version = _read_version(directory, name)
                if version is not None:
                    return {"package": name, "version": version, "environment": args.environment}
        if not found_site:
            raise ToolInputError("python_environment_unavailable")
        raise ToolInputError("python_package_not_found")

    return make_tool(
        "GetPythonPackageVersion",
        "Read an installed Python package version without importing or running it. Use this instead of commands "
        "such as python -m pytest --version. Environment current is Smooth Code's Python, workspace is .venv.",
        PackageVersionArguments, version, access=ToolAccess(Operation.PURE, parallel_safe=True),
    )


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _workspace_sites(environment: Path) -> Iterator[Path]:
    if not _safe_kind(environment, stat.S_ISDIR):
        return
    library = environment / "Lib"
    if _safe_kind(library, stat.S_ISDIR):
        yield library / "site-packages"
    library = environment / "lib"
    if _safe_kind(library, stat.S_ISDIR):
        for directory in library.iterdir():
            if re.fullmatch(r"python[0-9]+\.[0-9]+[a-z]*", directory.name) and _safe_kind(directory, stat.S_ISDIR):
                yield directory / "site-packages"


def _safe_kind(path: Path, kind: Callable[[int], bool]) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    return not reparse and kind(info.st_mode) and (kind is not stat.S_ISREG or info.st_nlink == 1)


def _read_version(directory: Path, name: str) -> str | None:
    metadata = directory / "METADATA"
    if not _safe_kind(directory, stat.S_ISDIR) or not _safe_kind(metadata, stat.S_ISREG):
        return None
    with metadata.open("rb") as source:
        headers = BytesHeaderParser().parsebytes(source.read(_METADATA_BYTES))
    package, version = headers.get("Name"), headers.get("Version")
    if (isinstance(package, str) and _normalize(package) == name
            and isinstance(version, str) and _VERSION.fullmatch(version)):
        return version
    return None
