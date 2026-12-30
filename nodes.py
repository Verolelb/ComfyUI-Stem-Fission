"""ComfyUI nodes for Stem Fission (Meta AI) music source separation.

Splits an AUDIO input into vocals, drums, bass and other stems, and removes
the reverb from isolated vocals.
The stem_fission package is imported lazily so ComfyUI still starts
when the package is not installed.
"""

import os
import urllib.request
from pathlib import Path

import torch

STEMS = ("vocals", "drums", "bass", "other")
MODELS = ["v1-Small", "v1-Large"]
QUALITIES = ["medium", "high", "highest"]

DEREVERB_MODEL = "dereverb-v1-Large"
DEREVERB_STEMS = ("vocals", "reverb")
# "high" only adds refinement passes, which this model does not use: it would equal "medium".
DEREVERB_QUALITIES = ["medium", "highest"]

# Only one model is kept in memory at a time to save VRAM.
_CACHE = {}


class _NoProgress:
    def update_absolute(self, value, total=None, preview=None):
        pass


def _progress_bar(total):
    """Use the ComfyUI progress bar (shown on the running node) when available."""
    try:
        from comfy.utils import ProgressBar

        return ProgressBar(total)
    except Exception:
        return _NoProgress()


def _weights_dir():
    """Folder for the weights: STEM_FISSION_WEIGHTS_DIR, else <ComfyUI>/models/stem_fission."""
    override = os.environ.get("STEM_FISSION_WEIGHTS_DIR")
    if override:
        return Path(override)
    try:
        import folder_paths

        base = Path(folder_paths.models_dir)
    except Exception:
        # nodes.py is in ComfyUI/custom_nodes/ComfyUI-Stem-fission
        base = Path(__file__).resolve().parents[2] / "models"
    return base / "stem_fission"


def _url_size(url):
    try:
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=30) as response:
            return int(response.headers.get("Content-Length") or 0)
    except Exception:
        return 0


def _ensure_weights(model_name, dest_dir):
    """Download the missing weight files into dest_dir and show progress."""
    from stem_fission.models import MODELS as SF_MODELS, WEIGHTS_URL

    spec = SF_MODELS[model_name]
    names = [spec.encoder_weights, *spec.separator_weights.values()]
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    missing = [name for name in names if not (dest_dir / name).is_file()]
    if not missing:
        return

    urls = {name: f"{WEIGHTS_URL}/{name}" for name in missing}
    sizes = {name: _url_size(urls[name]) for name in missing}
    use_bytes = all(sizes.values())
    total = sum(sizes.values()) if use_bytes else len(missing)
    pbar = _progress_bar(total)
    done = 0
    for name in missing:
        part = dest_dir / (name + ".part")
        try:
            with urllib.request.urlopen(urls[name], timeout=60) as response, open(part, "wb") as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
                    if use_bytes:
                        done += len(chunk)
                        pbar.update_absolute(min(done, total), total)
        except Exception as exc:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"Stem Fission: cannot download {name} from {urls[name]}: {exc}") from exc
        part.replace(dest_dir / name)
        if not use_bytes:
            done += 1
            pbar.update_absolute(done, total)


def _separate_with_progress(separator, waveform, sample_rate):
    """Run separator.separate and show progress on the node, one step per 8 s chunk."""
    from stem_fission.pipeline import CHUNK_LENGTH, SAMPLE_RATE

    # Same chunking as StemSeparator._separate_song, on the resampled song.
    samples = -(-waveform.shape[-1] * SAMPLE_RATE // sample_rate)
    hop = CHUNK_LENGTH // separator.overlap
    margin = CHUNK_LENGTH - hop
    if separator.extend_edges:
        padding = margin if samples > 2 * margin else 0
        total = len(range(0, padding + samples, hop))
    else:
        total = len(range(0, max(0, samples - CHUNK_LENGTH), hop)) + 1
    total = max(total, 1)

    pbar = _progress_bar(total)
    original = separator._separate_chunk
    state = {"done": 0}

    def chunk_with_progress(chunk):
        result = original(chunk)
        state["done"] += 1
        pbar.update_absolute(min(state["done"], total), total)
        return result

    separator._separate_chunk = chunk_with_progress
    try:
        return separator.separate(waveform, sample_rate)
    finally:
        separator._separate_chunk = original


def _evict_other_models(keep_key):
    for key in list(_CACHE):
        if key != keep_key:
            del _CACHE[key]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_separator(model_name):
    try:
        from stem_fission import StemSeparator
    except ImportError as exc:
        raise RuntimeError(
            "Stem Fission is not installed. Run this in the ComfyUI Python folder:\n"
            "python.exe -m pip install --no-deps git+https://github.com/facebookresearch/stem-fission"
        ) from exc

    if model_name in _CACHE:
        return _CACHE[model_name]

    _evict_other_models(model_name)
    weights_dir = _weights_dir()
    _ensure_weights(model_name, weights_dir)
    separator = StemSeparator.from_pretrained(model_name, weights_dir=str(weights_dir))
    _CACHE[model_name] = separator
    return separator


def _run(audio, model, quality, stem_names):
    """Separate audio with a model and return one AUDIO output per stem name."""
    from stem_fission.pipeline import QUALITY

    separator = _load_separator(model)
    separator.passes, separator.overlap = QUALITY[quality]

    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    if waveform.ndim == 3:
        waveform = waveform[0]
    waveform = waveform.detach().to("cpu", torch.float32)
    if waveform.shape[0] > 2:
        waveform = waveform[:2]

    stems = _separate_with_progress(separator, waveform, sample_rate)

    outputs = []
    for name in stem_names:
        wav = stems[name].detach().to("cpu", torch.float32).unsqueeze(0)
        outputs.append({"waveform": wav, "sample_rate": sample_rate})
    return tuple(outputs)


class StemFissionSeparate:
    """Separate a song into vocals, drums, bass and other stems."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "model": (MODELS, {"default": "v1-Small"}),
                "quality": (QUALITIES, {"default": "medium"}),
            }
        }

    RETURN_TYPES = ("AUDIO", "AUDIO", "AUDIO", "AUDIO")
    RETURN_NAMES = STEMS
    FUNCTION = "separate"
    CATEGORY = "audio/Stem Fission"
    DESCRIPTION = (
        "Splits a song into vocals, drums, bass and other stems with Meta AI Stem Fission. "
        "v1-Small is fast (1.8 GB weights). v1-Large is slower and better (4.1 GB weights). "
        "Weights download on first use."
    )

    def separate(self, audio, model, quality):
        return _run(audio, model, quality, STEMS)


class StemFissionDereverb:
    """Remove the reverb from isolated vocals."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "Isolated vocals, such as the vocals output of Stem Fission Separate."}),
                "quality": (DEREVERB_QUALITIES, {"default": "highest"}),
            }
        }

    RETURN_TYPES = ("AUDIO", "AUDIO")
    RETURN_NAMES = DEREVERB_STEMS
    FUNCTION = "dereverb"
    CATEGORY = "audio/Stem Fission"
    DESCRIPTION = (
        "Removes the reverb from isolated vocals with Meta AI Stem Fission (dereverb-v1-Large). "
        "Use it on a vocals stem, not on a full song. "
        "Outputs the dry vocals and the removed reverb. "
        "3.6 GB weights, downloaded on first use. Needs about 7 GB of VRAM."
    )

    def dereverb(self, audio, quality):
        return _run(audio, DEREVERB_MODEL, quality, DEREVERB_STEMS)


NODE_CLASS_MAPPINGS = {
    "StemFissionSeparate": StemFissionSeparate,
    "StemFissionDereverb": StemFissionDereverb,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StemFissionSeparate": "Stem Fission Separate",
    "StemFissionDereverb": "Stem Fission Dereverb",
}
