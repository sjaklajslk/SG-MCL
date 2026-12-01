import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from dataclasses import dataclass



@dataclass(frozen=True)
class Variant:
    name: str = "full"
    rgb: bool = True
    visual_condition: bool = True
    text: str = "bands"
    text_condition: bool = True
    residual: bool = True
    prompt: str = "adaptive"
    mapping: tuple = (0, 0, 1, 2, 2)
    donor: bool = False
    donor_seed: int = 202
    average_channels: bool = False
    no_gamma: bool = False
    duration32: bool = False
    window_profile: bool = False
    backbone: str = "clip"


"""Ordered acquisition electrodes shared by preprocessing, models and checkpoints."""
import re

DATASET_CHANNELS = {"MODMA": ("Fp1", "Fpz", "Fp2"), "MPHC": ("Fp1", "Fz", "Fp2")}
CACHE_SCHEMA = 2
ARCHITECTURE_VERSION = "sgmcl-three-electrode-v1"


def validate_channels(channels, dataset=None):
    names = {"fp1": "Fp1", "fpz": "Fpz", "fz": "Fz", "fp2": "Fp2"}
    try:
        ordered = tuple(names[c.casefold()] for c in channels)
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("Explicit Fp1, Fpz/Fz, Fp2 electrode metadata is required") from exc
    if ordered not in DATASET_CHANNELS.values():
        raise ValueError("Expected ordered electrodes (Fp1, Fpz, Fp2) or (Fp1, Fz, Fp2)")
    expected = DATASET_CHANNELS.get(str(dataset).upper())
    if expected is not None and ordered != expected:
        raise ValueError(f"{dataset} requires {expected}; Fz and Fpz cannot be interchanged")
    return ordered


FREQUENCIES = tuple(1 + .5*i for i in range(89))
BANDS = ((1,4),(4,8),(8,13),(13,30),(30,45.01))


DESCRIPTIONS = ["Delta denotes slow electrical activity.",
                "Theta rhythms have been studied in cognitive control.",
                "Alpha rhythms relate to inhibition and attention.",
                "Beta rhythms participate in feedback signalling.",
                "Gamma rhythms have been studied in neuronal communication."]
UNRELATED = ["The small table stands near a window.", "The narrow road passes through a quiet village.",
             "The wooden shelves hold books and boxes.", "The morning train arrives at the station.",
             "The tall trees grow along the garden boundary."]
CLASSES = ["a healthy control", "a participant with major depressive disorder"]


def normalize(x):
    return F.normalize(x.float(), dim=-1, eps=1e-12)


class OpenAIBackbone(nn.Module):
    """Frozen weights, differentiable image and continuous-prompt inputs."""
    def __init__(self, download_root=None):
        super().__init__()
        import clip
        from clip.simple_tokenizer import SimpleTokenizer
        self.model, _ = clip.load("ViT-B/16", device="cpu", jit=False, download_root=download_root)
        self.model = self.model.float().eval()
        self.tokenizer = SimpleTokenizer()
        self.sos = self.tokenizer.encoder["<|startoftext|>"]
        self.eos = self.tokenizer.encoder["<|endoftext|>"]
        self.requires_grad_(False)
        self.token_counts = {}
        from pathlib import Path
        import hashlib
        def digest(path):
            h = hashlib.sha256()
            with open(path, "rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            return h.hexdigest()
        root = Path(download_root) if download_root else Path.home() / ".cache/clip"
        self.checkpoint_sha256 = digest(root / "ViT-B-16.pt")

    def train(self, mode=True):
        super().train(False)
        return self

    def image(self, x):
        mean = x.new_tensor([.48145466, .4578275, .40821073])[None, :, None, None]
        std = x.new_tensor([.26862954, .26130258, .27577711])[None, :, None, None]
        x = (x - mean) / std
        return checkpoint(self.model.encode_image, x, use_reentrant=False) if torch.is_grad_enabled() and x.requires_grad else self.model.encode_image(x)

    def text(self, prompts, descriptions):
        m, device = self.model, prompts.device
        batch, length, width = prompts.shape
        outputs = []
        for desc in descriptions:
            tokens = self.tokenizer.encode(desc)
            self.token_counts[desc] = len(tokens)
            if len(tokens) + length + 2 > 77:
                raise ValueError(f"CLIP context overflow: {len(tokens)} BPE tokens + {length} prompt tokens")
            ids = torch.tensor([self.sos] + tokens + [self.eos], device=device)
            emb = m.token_embedding(ids).expand(batch, -1, -1)
            eos_position = length + len(tokens) + 1
            pad = m.token_embedding(torch.zeros(77 - eos_position - 1, dtype=torch.long, device=device)).expand(batch, -1, -1)
            x = torch.cat((emb[:, :1], prompts, emb[:, 1:], pad), dim=1) + m.positional_embedding
            def encode(z, position=eos_position):
                z = m.transformer(z.permute(1, 0, 2)).permute(1, 0, 2)
                return m.ln_final(z)[:, position] @ m.text_projection
            z = checkpoint(encode, x, use_reentrant=False) if torch.is_grad_enabled() and x.requires_grad else encode(x)
            outputs.append(normalize(z))
        return torch.stack(outputs, 1)


class SGMCL(nn.Module):
    """One participant per call: [windows, electrodes, frequencies, samples].

    Both class anchors are constructed without a diagnosis argument. The target
    enters objective() only; forward(..., with_text=False) is EEG-only inference.
    """
    def __init__(self, variant=Variant(), backbone=None, download_root=None, channels=DATASET_CHANNELS["MODMA"]):
        super().__init__()
        self.variant = variant
        self.channels = validate_channels(channels)
        self.num_channels = len(self.channels)
        profile_width = self.num_channels * 5
        self.backbone = backbone if backbone is not None else OpenAIBackbone(download_root)
        self.backbone.requires_grad_(False)
        needs_a = variant.visual_condition or variant.text_condition
        self.G = nn.Sequential(nn.Linear(profile_width, 32), nn.ReLU(), nn.Linear(32, profile_width)) if variant.residual and needs_a else None
        self.H = nn.Sequential(nn.Linear(profile_width, 64), nn.ReLU(), nn.Linear(64, 2048)) if variant.prompt == "adaptive" and variant.text != "none" else None
        self.global_prompt = nn.Parameter(torch.zeros(4, 512)) if variant.prompt == "global" and variant.text != "none" else None
        self.projection = nn.Linear(self.num_channels * 512, 512)
        self.classifier = nn.Linear(512, 2)
        for module in (self.G, self.H, self.projection, self.classifier):
            if module is not None:
                for layer in module.modules():
                    if isinstance(layer, nn.Linear):
                        nn.init.xavier_uniform_(layer.weight)
                        nn.init.zeros_(layer.bias)
        if self.G is not None:
            nn.init.zeros_(self.G[-1].weight)
            nn.init.zeros_(self.G[-1].bias)
        mask = torch.tensor([[(lo <= f < hi) for f in FREQUENCIES] for lo, hi in BANDS], dtype=torch.float32)
        if variant.no_gamma: mask[4] = 0
        self.register_buffer("band_mask", mask)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def adaptive(self, r):
        if r.ndim != 3 or tuple(r.shape[1:]) != (self.num_channels, 5) or len(r) == 0:
            raise ValueError(f"Profile must have shape [1 or windows, {self.num_channels}, 5]")
        if self.G is None: return r
        residual = .5 * torch.tanh(self.G(r.flatten(1))).reshape_as(r)
        a = r * residual.exp()
        return a / a.sum(-1, keepdim=True).clamp_min(1e-12)

    def images(self, amplitude, a):
        if amplitude.ndim != 4 or tuple(amplitude.shape[1:]) != (self.num_channels, 89, 1000) or len(amplitude) == 0:
            raise ValueError(f"One participant's input must be [windows, {self.num_channels}, 89, 1000]")
        if a.ndim != 3 or tuple(a.shape[1:]) != (self.num_channels, 5) or len(a) not in (1, len(amplitude)):
            raise ValueError("Profile and CWT window dimensions do not match")
        if not self.variant.window_profile and len(a) != 1:
            raise ValueError("This variant requires one recording-level profile per participant")
        gains = .75 + 1.25 * a if self.variant.visual_condition else torch.ones_like(a)
        if gains.shape[0] == 1: gains = gains.expand(amplitude.shape[0], -1, -1)
        bands = gains[..., None, None] * self.band_mask[None, None, :, :, None] * amplitude[:, :, None]
        if self.variant.rgb:
            rgb = torch.stack([bands[:, :, [i for i, channel in enumerate(self.variant.mapping) if channel == j]].sum(2) for j in range(3)], dim=2)
        else:
            rgb = bands.sum(2).unsqueeze(2).expand(-1, -1, 3, -1, -1)
        # align_corners=False matches a fixed bilinear resize, not CLIP random crops.
        return F.interpolate(rgb.reshape(-1, 3, 89, 1000), size=(224, 224), mode="bilinear", align_corners=False)

    def visual_windows(self, amplitude, r):
        a = self.adaptive(r)
        u = normalize(self.backbone.image(self.images(amplitude, a)))
        return self.projection(u.reshape(amplitude.shape[0], self.num_channels * 512))

    def anchors(self, r):
        variant = self.variant
        if variant.text == "none": return None
        a = self.adaptive(r)
        if self.H is not None:
            prompt = self.H(a.flatten(1)).reshape(-1, 4, 512)
        elif self.global_prompt is not None:
            prompt = self.global_prompt.unsqueeze(0).expand(len(r), -1, -1)
        else:
            prompt = r.new_zeros((len(r), 0, 512))
        desc = DESCRIPTIONS
        if variant.text == "names": desc = ["Delta.", "Theta.", "Alpha.", "Beta.", "Gamma."]
        elif variant.text == "mismatch": desc = DESCRIPTIONS[1:] + DESCRIPTIONS[:1]
        elif variant.text == "unrelated": desc = UNRELATED
        elif variant.text == "class": desc = [""]
        texts = [f"Resting-state EEG from {c}. {d}".strip() for c in CLASSES for d in desc]
        embeddings = self.backbone.text(prompt, texts).reshape(len(r), 2, len(desc), 512)
        if len(desc) == 1: return embeddings[:, :, 0]
        weights = a.mean(1) if variant.text_condition else torch.ones_like(a[:, 0])
        if variant.no_gamma:
            weights = weights.clone()
            weights[:, 4] = 0
        weights = weights / weights.sum(-1, keepdim=True)
        return normalize((embeddings * weights[:, None, :, None]).sum(2))

    def forward(self, amplitude, r, with_text=True):
        v = normalize(self.visual_windows(amplitude, r).mean(0, keepdim=True))
        anchors = self.anchors(r) if with_text else None
        if anchors is not None: anchors = normalize(anchors.mean(0, keepdim=True))
        return self.classifier(v), v, anchors

    def trainable_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def adapter_state(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("backbone.")}

    def load_adapter(self, state):
        expected = self.adapter_state()
        if set(state) != set(expected): raise ValueError("Adapter keys do not match the configured architecture")
        if any(state[k].shape != expected[k].shape for k in expected):
            raise ValueError("Adapter dimensions do not match the three-electrode architecture")
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected or any(not k.startswith("backbone.") for k in missing): raise ValueError("Incomplete adapter")


def objective(logits, v, anchors, target, weight, temperature):
    if weight < 0 or temperature <= 0:
        raise ValueError("lambda must be nonnegative and tau must be positive")
    if weight and anchors is None:
        raise ValueError("A positive alignment weight requires both class anchors")
    loss = F.cross_entropy(logits.float(), target)
    if weight and anchors is not None:
        loss = loss + weight * F.cross_entropy(torch.einsum("bd,bkd->bk", v.float(), anchors.float()) / temperature, target)
    return loss
