"""Copy ffmpeg/ffprobe plus their non-system dylibs into a self-contained folder.

Needed for the macOS app bundle: users must not need Homebrew. Every dependency
outside /usr/lib and /System is copied next to the binary and its install name is
rewritten to @loader_path, so the bundle runs on a machine without Homebrew.

Only copies are modified; the originals on the build machine are untouched.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

SYSTEM_PREFIXES = ("/usr/lib/", "/System/", "/Library/Apple/")


def load_commands(binary: Path) -> list[str]:
    out = subprocess.run(
        ["otool", "-L", str(binary)],
        check=True, capture_output=True, text=True,
    ).stdout.splitlines()[1:]
    deps = []
    for line in out:
        line = line.strip()
        if not line:
            continue
        deps.append(line.split(" (compatibility")[0].strip())
    return deps


def is_system(path: str) -> bool:
    return path.startswith(SYSTEM_PREFIXES)


def bundle(binary: Path, libdir: Path, seen: dict[str, bool], prefix: str) -> None:
    for dep in load_commands(binary):
        if is_system(dep) or dep.startswith("@loader_path"):
            continue
        source = Path(dep)
        if not source.is_file():
            print(f"  warning: missing dependency {dep}", file=sys.stderr)
            continue
        name = source.name
        target = libdir / name
        if name not in seen:
            if not target.exists():
                shutil.copy2(source, target)
            subprocess.run(["install_name_tool", "-id", f"@loader_path/{name}", str(target)], check=True)
            seen[name] = True
            bundle(target, libdir, seen, "@loader_path/")
        # Each referrer needs its own relative path: top-level binaries sit one
        # directory above lib/, dylibs sit inside it.
        subprocess.run(["install_name_tool", "-change", dep, f"{prefix}{name}", str(binary)], check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="Folder that will hold ffmpeg, ffprobe and lib/")
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--ffprobe", type=Path, required=True)
    args = parser.parse_args()

    destination: Path = args.destination.resolve()
    libdir = destination / "lib"
    if libdir.exists():
        shutil.rmtree(libdir)
    libdir.mkdir(parents=True, exist_ok=True)

    seen: dict[str, str] = {}
    for src, name in ((args.ffmpeg, "ffmpeg"), (args.ffprobe, "ffprobe")):
        target = destination / name
        shutil.copy2(src, target)
        target.chmod(0o755)
        print(f"bundling {name} from {src}")
        bundle(target, libdir, seen, "@loader_path/lib/")
        subprocess.run(["install_name_tool", "-add_rpath", "@loader_path/lib", str(target)],
                       check=False, capture_output=True)

    print(f"copied {len(seen)} dylibs into {libdir}")

    # install_name_tool invalidates signatures, and Apple Silicon kills unsigned
    # arm64 binaries. Re-sign ad-hoc so they run; the app bundle is signed properly
    # later with the Developer ID identity.
    for path in [destination / "ffmpeg", destination / "ffprobe", *sorted(libdir.glob("*.dylib"))]:
        subprocess.run(["codesign", "--force", "--sign", "-", "--timestamp=none", str(path)],
                       check=True, capture_output=True)
    print("re-signed bundled binaries ad-hoc")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
