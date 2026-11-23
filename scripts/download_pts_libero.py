"""Download the pinned public paper checkpoint without changing any environment."""
import hashlib
import json
from pathlib import Path
import time

from huggingface_hub import HfApi, snapshot_download

REPO = 'lerobot/pi05_libero_finetuned_v044'
REVISION = '7152f13e34c6c115d808aea0e5d08aca74eac14b'
DEST = Path('/mnt/ntfs_p4/noe_tmp123/shidong_workspace/weights/lerobot/pi05_libero_finetuned_v044')


if __name__ == '__main__':
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = DEST.parent / 'pi05_libero_finetuned_v044.download.json'
    def status(**kw):
        manifest.write_text(json.dumps(dict(repo=REPO, revision=REVISION, path=str(DEST), time=time.time(), **kw), indent=2))
    status(status='downloading')
    try:
        info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True)
        snapshot_download(REPO, revision=REVISION, local_dir=DEST, max_workers=4)
        files = []
        for f in info.siblings:
            p = DEST / f.rfilename
            if p.stat().st_size != f.size:
                raise ValueError(f'size mismatch: {f.rfilename}')
            h = hashlib.sha256()
            with p.open('rb') as stream:
                for block in iter(lambda: stream.read(8*1024**2), b''): h.update(block)
            actual = h.hexdigest()
            expected = f.lfs.sha256 if f.lfs else None
            if expected and actual != expected:
                raise ValueError(f'LFS checksum mismatch: {f.rfilename}')
            files.append(dict(path=f.rfilename, bytes=f.size, sha256=actual, official_lfs_sha256=expected))
        status(status='verified', files=files)
    except Exception as e:
        status(status='failed', error=f'{type(e).__name__}: {e}')
        raise
