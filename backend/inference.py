"""Load HL-MMAT weights and run inference on images."""
import ssl_bootstrap  # noqa: F401 — TLS before torch/torchvision

import os
from pathlib import Path

import torch
from typing import Optional
from PIL import Image
from torchvision import transforms

from model_arch import build_model

# Must match ImageFolder class order from training notebook
CLASS_NAMES = [
    "alligator_weed",
    "carpet_grass",
    "cyperus_rotundus",
    "duck_weed",
    "four_leaf_clover",
    "pygmy groundcherry",
    "vegetable_fern",
    "water_hyacinth",
    "water_lettuce",
    "water_lily",
]

IMG_SIZE = 224

_val_transform = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

_device = None
_model = None
_RESOLVED_WEIGHTS_PATH: Optional[str] = None


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_weights_path() -> Optional[str]:
    """First path that exists, or None. Checks MODEL_PATH, then common locations."""
    root = _project_root()
    candidates = []
    env = os.environ.get("MODEL_PATH", "").strip()
    if env:
        candidates.append(Path(env).expanduser().resolve())
    candidates.extend(
        [
            root / "models" / "best_hlmmat.pth",
            root / "best_hlmmat.pth",
            root / "backend" / "best_hlmmat.pth",
        ]
    )
    seen = set()
    for p in candidates:
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        if p.is_file():
            return str(p)
    return None


def weights_status_message() -> str:
    p = resolve_weights_path()
    if p:
        return f"Weights found: {p}"
    root = _project_root()
    return (
        f"No weights file found. Copy best_hlmmat.pth into {root / 'models'} "
        f"or set MODEL_PATH in .env to the full path of your .pth file."
    )


def is_model_loaded() -> bool:
    return _model is not None


def _get_device():
    global _device
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _device


def _load_state(path: str, device: torch.device):
    """Load state_dict; prefers weights_only=True on newer PyTorch."""
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)
    except Exception:
        return torch.load(path, map_location=device)


def load_model(weights_path: Optional[str] = None):
    global _model, _RESOLVED_WEIGHTS_PATH
    path = weights_path or resolve_weights_path()
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(weights_status_message())
    device = _get_device()
    model = build_model(num_classes=len(CLASS_NAMES))
    state = _load_state(path, device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    _model = model
    _RESOLVED_WEIGHTS_PATH = path
    return path


def predict_image(image_path: str) -> dict:
    if _model is None:
        load_model()
    device = _get_device()
    img = Image.open(image_path).convert("RGB")
    tensor = _val_transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = _model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
    top_p, top_i = probs.topk(min(5, len(CLASS_NAMES)))
    top_predictions = [
        {"class": CLASS_NAMES[idx.item()], "confidence": float(top_p[j].item())}
        for j, idx in enumerate(top_i)
    ]
    best_idx = int(logits.argmax(dim=1).item())
    return {
        "predicted_class": CLASS_NAMES[best_idx],
        "confidence": float(probs[best_idx].item()),
        "top_predictions": top_predictions,
    }
