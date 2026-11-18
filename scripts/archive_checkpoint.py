"""Copy an original checkpoint, verify every byte, and publish a read-only archive."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    source, destination = args.source.resolve(), args.destination.absolute()
    manifest_path = destination.with_name(destination.name + ".archive.json")
    if destination.exists() or manifest_path.exists():
        raise FileExistsError("destination/archive manifest already exists; refusing to overwrite")
    source_paths = sorted(source.rglob("*"))
    if any(p.is_symlink() for p in source_paths):
        raise ValueError("source contains symlinks; archive requires explicit regular files")
    files = [p for p in source_paths if p.is_file()]
    if not files or not (source / "_CHECKPOINT_METADATA").is_file():
        raise ValueError("not a completed Orbax checkpoint directory")
    snapshot = {str(p.relative_to(source)): (p.stat().st_size, p.stat().st_mtime_ns) for p in files}
    staging = destination.with_name(destination.name + ".copying-" + uuid.uuid4().hex[:8])
    staging.mkdir(parents=True)
    manifest = {"source": str(source), "destination": str(destination),
                "started_utc": datetime.now(timezone.utc).isoformat(), "files": []}
    total_bytes = sum(v[0] for v in snapshot.values())
    copied = 0
    print(json.dumps({"stage": "copy", "files": len(files), "total_bytes": total_bytes}), flush=True)
    for path in files:
        relative = str(path.relative_to(source))
        target = staging / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        checksum = hashlib.sha256()
        with path.open("rb") as reader, target.open("xb") as writer:
            for block in iter(lambda: reader.read(8 * 1024 * 1024), b""):
                writer.write(block)
                checksum.update(block)
            writer.flush()
            os.fsync(writer.fileno())
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != snapshot[relative]:
            raise RuntimeError(f"source changed while copying: {path}")
        if digest(target) != checksum.hexdigest():
            raise RuntimeError(f"SHA-256 mismatch: {target}")
        shutil.copystat(path, target)
        target.chmod(0o444)
        manifest["files"].append({"path": relative, "bytes": stat.st_size,
                                  "source_mtime_ns": stat.st_mtime_ns, "sha256": checksum.hexdigest()})
        copied += stat.st_size
        if stat.st_size > 100_000_000:
            print(json.dumps({"stage": "verified", "file": relative, "copied_bytes": copied,
                              "total_bytes": total_bytes}), flush=True)
    for relative, expected in snapshot.items():
        stat = (source / relative).stat()
        if (stat.st_size, stat.st_mtime_ns) != expected:
            raise RuntimeError(f"source changed before publication: {relative}")
    if set(snapshot) != {str(p.relative_to(source)) for p in source.rglob("*") if p.is_file()}:
        raise RuntimeError("source file inventory changed")
    for directory in sorted((p for p in staging.rglob("*") if p.is_dir()), reverse=True):
        directory.chmod(0o555)
    staging.chmod(0o555)
    staging.rename(destination)
    manifest.update(completed_utc=datetime.now(timezone.utc).isoformat(), total_bytes=total_bytes,
                    verification="source streamed SHA-256 equals independently reread destination SHA-256",
                    readonly=True)
    with manifest_path.open("x") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    manifest_path.chmod(0o444)
    print(json.dumps({"stage": "complete", "destination": str(destination),
                      "manifest": str(manifest_path), "total_bytes": total_bytes}), flush=True)


if __name__ == "__main__":
    main()
