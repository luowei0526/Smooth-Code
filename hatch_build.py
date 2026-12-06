import os
import zipfile
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        bundle = os.environ.get("SMOOTH_CODE_RG_BUNDLE")
        platform = os.environ.get("SMOOTH_CODE_WHEEL_PLATFORM")
        if self.target_name != "wheel" or not bundle or not platform:
            return
        directory = Path(bundle)
        build_data["force_include"].update({
            str(file): f"smooth_code/_vendor/{file.name}" for file in directory.iterdir()
        })
        build_data["tag"] = f"py3-none-{platform}"
        build_data["pure_python"] = False

    def finalize(self, version, build_data, artifact_path):
        platform = os.environ.get("SMOOTH_CODE_WHEEL_PLATFORM", "")
        if (self.target_name != "wheel" or not os.environ.get("SMOOTH_CODE_RG_BUNDLE")
                or not platform or platform.startswith("win_") or os.name != "nt"):
            return
        # Windows cannot record the Unix execute bit in the staging directory.
        # Set it in the ZIP entry metadata without changing wheel RECORD contents.
        artifact = Path(artifact_path)
        replacement = artifact.with_suffix(".tmp")
        try:
            with zipfile.ZipFile(artifact) as source, zipfile.ZipFile(replacement, "w") as target:
                for entry in source.infolist():
                    data = source.read(entry)
                    if entry.filename == "smooth_code/_vendor/rg":
                        entry.create_system = 3
                        entry.external_attr = (0o100755 << 16) | (entry.external_attr & 0xFFFF)
                    target.writestr(entry, data)
            os.replace(replacement, artifact)
        finally:
            replacement.unlink(missing_ok=True)
