import json
import os
import stat
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from smooth_code.utils.exceptions import SessionError


def checked(path: Path, *, directory: bool = False, missing: bool = False) -> Path:
    try:
        info = path.lstat()
    except FileNotFoundError:
        if missing:
            return path
        raise SessionError("会话记录不存在。") from None
    reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    valid = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    if reparse or not valid:
        raise SessionError("会话存储包含不安全的文件路径。")
    return path


def encode(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def append(path: Path, value: object) -> None:
    with checked(path).open("ab") as handle:
        handle.write(encode(value))
        handle.flush()
        os.fsync(handle.fileno())


def atomic_bytes(path: Path, data: bytes, *, replace: bool = True, prefix: str = ".session-") -> None:
    checked(path, missing=True)
    fd, temporary = tempfile.mkstemp(prefix=prefix, dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    sync_directory(path.parent)


def sync_directory(path: Path) -> None:
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def read_json(path: Path) -> dict:
    try:
        result = json.loads(checked(path).read_bytes())
        if not isinstance(result, dict):
            raise ValueError
        return result
    except (ValueError, RecursionError):
        raise SessionError("会话 JSON 文件损坏。") from None


def read_lines(path: Path, *, repair: bool = False) -> Iterator[dict]:
    with checked(path).open("r+b" if repair else "rb") as handle:
        while True:
            offset = handle.tell()
            raw = handle.readline()
            if not raw:
                return
            if not raw.endswith(b"\n"):
                if repair:
                    handle.truncate(offset)
                    handle.flush()
                    os.fsync(handle.fileno())
                return
            try:
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise ValueError
            except (ValueError, RecursionError):
                raise SessionError("会话日志包含损坏的完整记录，已保留原件。") from None
            yield value


@contextmanager
def exclusive_lock(path: Path, *, wait: float = 0) -> Iterator[None]:
    with checked(path, missing=True).open("a+b") as handle:
        handle.seek(0)
        deadline = time.monotonic() + wait
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise SessionError("会话正在使用，请稍后重试。") from None
                time.sleep(0.02)
        yield  # Closing the descriptor releases the lock, including on process exit.
