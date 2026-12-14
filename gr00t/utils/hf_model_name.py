from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError


def hf_model_repo_id(model_name: str) -> str:
    """Identify the repo encoded in a Hugging Face cache snapshot path."""
    path = Path(model_name)
    if path.is_absolute() and path.parent.name == "snapshots":
        component = path.parent.parent.name
        if component.startswith("models--"):
            repo_parts = component.removeprefix("models--").split("--")
            if len(repo_parts) == 2 and all(repo_parts):
                return f"{repo_parts[0]}/{repo_parts[1]}"
    return model_name


def normalize_hf_model_name(model_name: str) -> str:
    """Relocate a missing HF snapshot using the same revision in the local cache."""
    path = Path(model_name)
    repo_id = hf_model_repo_id(model_name)
    if repo_id == model_name or path.exists():
        return model_name
    try:
        return snapshot_download(repo_id, revision=path.name, local_files_only=True)
    except LocalEntryNotFoundError as error:
        raise FileNotFoundError(
            f"Checkpoint references missing HF snapshot {model_name!r}; "
            f"cache {repo_id!r} at revision {path.name!r} locally before loading"
        ) from error
