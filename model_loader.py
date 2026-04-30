import os
import sys
from pathlib import Path

import numpy as np


JINA_CLIP_MODEL_NAME = "jinaai/jina-clip-v1"


def _candidate_cache_roots():
    workspace_root = Path(__file__).resolve().parent
    return [
        workspace_root / ".cache" / "huggingface",
        Path.cwd() / ".cache" / "huggingface",
    ]


def configure_local_hf_cache():
    for candidate in _candidate_cache_roots():
        if not candidate.exists():
            continue
        if not (candidate / "hub").exists():
            continue

        os.environ.setdefault("HF_HOME", str(candidate))
        os.environ.setdefault("HF_HUB_CACHE", str(candidate / "hub"))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(candidate / "hub"))
        os.environ.setdefault("WANDB_DISABLED", "true")
        return candidate

    return None


def resolve_local_jina_clip_path():
    for cache_root in _candidate_cache_roots():
        repo_root = cache_root / "hub" / "models--jinaai--jina-clip-v1"
        ref_file = repo_root / "refs" / "main"
        if not ref_file.exists():
            continue

        snapshot_name = ref_file.read_text(encoding="utf-8").strip()
        snapshot_dir = repo_root / "snapshots" / snapshot_name
        if (snapshot_dir / "modules.json").exists() and (snapshot_dir / "model.safetensors").exists():
            return snapshot_dir

    return None


def build_jina_clip_sentence_transformer(SentenceTransformer, torch, device="cpu"):
    from transformers import AutoModel

    cache_root = configure_local_hf_cache()
    model_path = resolve_local_jina_clip_path()
    if model_path is not None and str(model_path) not in sys.path:
        sys.path.insert(0, str(model_path))

    model_name_or_path = str(model_path) if model_path is not None else JINA_CLIP_MODEL_NAME
    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.float32,
    }
    if cache_root is not None:
        model_kwargs["cache_dir"] = str(cache_root / "hub")

    model = AutoModel.from_pretrained(model_name_or_path, **model_kwargs)
    model.to(device)
    model.eval()
    return JinaClipTextEncoder(model=model, torch=torch)


class JinaClipTextEncoder:
    def __init__(self, model, torch):
        self.model = model
        self.torch = torch

    def encode(self, sentences, batch_size=32, show_progress_bar=False):
        del show_progress_bar
        single_input = isinstance(sentences, str)
        batch = [sentences] if single_input else list(sentences)
        outputs = []

        with self.torch.no_grad():
            for start in range(0, len(batch), max(1, batch_size)):
                batch_sentences = batch[start : start + max(1, batch_size)]
                embeddings = self.model.encode_text(batch_sentences)
                if hasattr(embeddings, "detach"):
                    embeddings = embeddings.detach().cpu().numpy()
                elif hasattr(embeddings, "cpu"):
                    embeddings = embeddings.cpu().numpy()
                else:
                    embeddings = np.asarray(embeddings)
                outputs.extend(embeddings.tolist())

        array = np.asarray(outputs, dtype=np.float32)
        return array[0] if single_input else array
