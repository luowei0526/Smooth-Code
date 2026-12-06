"""Build a platform wheel with the corresponding upstream ripgrep release."""

import argparse
import hashlib
import io
import os
import subprocess
import tarfile
import zipfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlopen

VERSION = "15.2.0"
ASSETS = {
    "win_amd64": ("x86_64-pc-windows-msvc.zip", "71b2fef860abe467217a538ff31de02f5258807c0129f771846f87bd029aafc5"),
    "win_arm64": ("aarch64-pc-windows-msvc.zip", "e4abca10c3a64ebea742667dd7009449d49403db5460dd6873e389fa2945360f"),
    "linux_x86_64": ("x86_64-unknown-linux-musl.tar.gz", "33e15bcf1624b25cdd2a55813a47a2f95dbe126268203e76aa6a585d1e7b149c"),
    "linux_aarch64": ("aarch64-unknown-linux-musl.tar.gz", "800b1e7206afe799dfb5a6901f23147cfaabe0e52210538100f61e86e1740915"),
    "macosx_11_0_x86_64": ("x86_64-apple-darwin.tar.gz", "af7825fcc69a2afc7a7aea55fc9af90e26421d8f20fe59df32e233c0b8a231c1"),
    "macosx_11_0_arm64": ("aarch64-apple-darwin.tar.gz", "3750b2e93f37e0c692657da574d7019a101c0084da05a790c83fd335bad973e4"),
}


def stage(data: bytes, directory: Path, windows: bool) -> None:
    executable = "rg.exe" if windows else "rg"
    wanted = {executable, "COPYING", "LICENSE-MIT", "UNLICENSE"}
    if windows:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            files = {PurePosixPath(name).name: archive.read(name) for name in archive.namelist()
                     if PurePosixPath(name).name in wanted}
    else:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            files = {}
            for member in archive:
                name = PurePosixPath(member.name).name
                if name in wanted and member.isfile():
                    with archive.extractfile(member) as source:
                        files[name] = source.read()
    if not {executable, "COPYING"} <= files.keys():
        raise ValueError("ripgrep archive is missing its executable or license")
    for name, contents in files.items():
        destination = directory / name
        destination.write_bytes(contents)
        if name == executable:
            destination.chmod(0o755)
    (directory / "ripgrep-version.txt").write_text(VERSION + "\n", encoding="ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=ASSETS)
    parser.add_argument("--out-dir", type=Path, default=Path("dist"))
    parser.add_argument("--archive", type=Path, help="Use a local copy of the pinned upstream archive")
    args = parser.parse_args()
    asset, digest = ASSETS[args.platform]
    windows = args.platform.startswith("win_")
    if args.archive is None:
        url = f"https://github.com/BurntSushi/ripgrep/releases/download/{VERSION}/ripgrep-{VERSION}-{asset}"
        with urlopen(url, timeout=30) as source:
            data = source.read(8 * 1024 * 1024 + 1)
    else:
        data = args.archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        parser.error("ripgrep archive failed SHA-256 verification")
    project = Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix="smooth-code-rg-build-") as folder:
        stage(data, Path(folder), windows)
        env = os.environ | {"SMOOTH_CODE_RG_BUNDLE": folder, "SMOOTH_CODE_WHEEL_PLATFORM": args.platform}
        subprocess.run(["uv", "build", "--wheel", "--out-dir", str(args.out_dir.resolve())],
                       cwd=project, env=env, check=True)


if __name__ == "__main__":
    main()
