import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ARCHIVE_URL = "https://github.com/Syed-SS/research-intelligence-rag/releases/download/v1.0.0/rag_storage_deploy.zip"
EXPECTED_SHA256 = "684757E68FB46BDF855E8331FB71DC90CCAB6C1940483BC133E6F7EAC2D20A6D"

EXPECTED_FILES = {
    "graph_chunk_entity_relation.graphml",
    "kv_store_doc_status.json",
    "kv_store_entity_chunks.json",
    "kv_store_full_docs.json",
    "kv_store_full_entities.json",
    "kv_store_full_relations.json",
    "kv_store_relation_chunks.json",
    "kv_store_text_chunks.json",
    "vdb_chunks.json",
    "vdb_entities.json",
    "vdb_relationships.json",
}

def ensure_storage():
    target = Path(tempfile.gettempdir()) / "research_intelligence_rag_storage"
    marker = target / ".verified"

    if marker.exists() and all((target / name).is_file() for name in EXPECTED_FILES):
        return str(target)

    staging = target.with_name(target.name + "_staging")
    archive_path = staging.with_suffix(".zip")

    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)

    try:
        digest = hashlib.sha256()
        with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as response:
            with archive_path.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    digest.update(chunk)

        if digest.hexdigest().upper() != EXPECTED_SHA256:
            raise RuntimeError("Knowledge-base archive checksum mismatch.")

        found = set()
        total_size = 0

        with zipfile.ZipFile(archive_path) as archive:
            for item in archive.infolist():
                if item.is_dir():
                    continue
                path = PurePosixPath(item.filename)
                parts = tuple(part for part in path.parts if part not in ("", "."))
                if path.is_absolute() or ".." in parts or len(parts) != 1:
                    raise RuntimeError("Unsafe archive path detected.")
                name = parts[0]
                if name not in EXPECTED_FILES:
                    raise RuntimeError("Unexpected file in knowledge-base archive.")
                found.add(name)
                total_size += item.file_size
                if total_size > 200 * 1024 * 1024:
                    raise RuntimeError("Knowledge-base archive exceeds extraction limit.")
                with archive.open(item) as source, (staging / name).open("wb") as output:
                    shutil.copyfileobj(source, output)

        if found != EXPECTED_FILES:
            raise RuntimeError("Knowledge-base archive is incomplete.")

        (staging / ".verified").write_text(EXPECTED_SHA256, encoding="utf-8")
        shutil.rmtree(target, ignore_errors=True)
        staging.rename(target)
        return str(target)

    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        archive_path.unlink(missing_ok=True)
