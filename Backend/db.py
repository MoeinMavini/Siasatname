import logging
import os
import shutil
import stat
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

# Repo-backed seed copy of the Chroma database (committed to Git, read-only).
# It ships with every deploy/restart and is the persistent source for recovery.
SEED_DIR = BASE_DIR / "Resource" / "VDB"

# Writable runtime copy that Chroma actually opens. It is recreated from the
# seed on every cold start, so it is safe on ephemeral filesystems
# (Hugging Face Spaces, Render deploys) and never mutates the repo copy.
RUNTIME_DIR = Path(
    os.getenv("VDB_RUNTIME_DIR", str(BASE_DIR / "Resource" / "VDB_runtime"))
)

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_CACHE_DIR = BASE_DIR / "Resource" / "Embedding"


def make_seed_read_only(seed_dir: Path) -> None:
    """Remove write permission from the repo-backed database files so the
    runtime can never modify them. No-op (with a warning) on filesystems
    that do not support POSIX permissions; the seed copy is still never
    opened by Chroma because it runs against the runtime copy."""
    try:
        for dirpath, _dirnames, filenames in os.walk(seed_dir):
            for name in filenames:
                path = Path(dirpath) / name
                os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.chmod(
            seed_dir,
            stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP
            | stat.S_IROTH | stat.S_IXOTH,
        )
        sample = next(seed_dir.rglob("*"))
        if stat.S_IMODE(sample.stat().st_mode) & stat.S_IWUSR:
            logger.warning(
                "Seed database is still writable: filesystem does not "
                "support POSIX permissions"
            )
    except OSError:
        logger.warning("Could not make seed database read-only")


def get_vectorstore() -> Chroma:
    """
    Return a Chroma vectorstore backed by a writable runtime copy of the
    repo-backed seed database, so the app recovers its data after a restart
    on an ephemeral filesystem without regenerating embeddings.
    """
    if not SEED_DIR.is_dir() or not any(SEED_DIR.iterdir()):
        raise RuntimeError(
            f"Seed vector database not found at {SEED_DIR}. "
            "Regenerate it locally with embedding.py and commit Resource/VDB."
        )

    if not RUNTIME_DIR.exists() or not any(RUNTIME_DIR.iterdir()):
        logger.info("Restoring vector database %s -> %s", SEED_DIR, RUNTIME_DIR)
        shutil.copytree(SEED_DIR, RUNTIME_DIR, dirs_exist_ok=True)

    if os.getenv("LOCK_SEED_DB", "1") == "1":
        make_seed_read_only(SEED_DIR)

    embeddings = FastEmbedEmbeddings(
        model_name=EMBEDDING_MODEL,
        cache_dir=str(EMBEDDING_CACHE_DIR),
    )

    vectorstore = Chroma(
        embedding_function=embeddings,
        persist_directory=str(RUNTIME_DIR),
    )

    if vectorstore._collection.count() == 0:
        raise RuntimeError("Restored vector database is empty.")

    return vectorstore