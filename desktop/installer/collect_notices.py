"""Preserve installed dependency notices and identify the bundled FFmpeg build."""
from importlib import metadata
from pathlib import Path
import subprocess
import sys

import imageio_ffmpeg


def main():
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    versions = []
    for dist in sorted(metadata.distributions(), key=lambda d: d.metadata["Name"].lower()):
        name = dist.metadata["Name"]
        versions.append(f"{name}=={dist.version}")
        for item in dist.files or ():
            relative = Path(str(item))
            filename = relative.name.lower()
            # Copy declared package license/notice files only, never arbitrary paths.
            is_notice = (
                filename.startswith(("license", "licence", "copying", "notice", "copyright"))
                or "licenses" in [p.lower() for p in relative.parts]
            )
            if not is_notice or relative.is_absolute() or ".." in relative.parts:
                continue
            source = Path(dist.locate_file(item))
            if not source.is_file():
                continue
            target = output / name / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
    (output / "package-versions.txt").write_text("\n".join(versions) + "\n", encoding="utf-8")
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    for flag, filename in [("-version", "ffmpeg-version.txt"), ("-buildconf", "ffmpeg-buildconf.txt"), ("-L", "ffmpeg-license.txt")]:
        result = subprocess.run([exe, flag], capture_output=True, check=True)
        (output / filename).write_bytes(result.stdout + result.stderr)


if __name__ == "__main__":
    main()
