"""
Independent on/off switches for ViDocX's three non-visual channels, so each
one's contribution can be measured on its own (ablation study) instead of
only ever evaluating the full system against a screen reader.

  spatial     -- WHERE content sits on the page: binaural left/right position
                 plus depth (volume) attenuation. Off => every element is
                 rendered at the neutral centre position, the same position
                 on-demand Q&A answers already use.
  framing     -- WHAT ROLE the passage plays: the structural earcon + short
                 spoken cue ("new topic" / "related to X") before a
                 paragraph. Off => the paragraph plays with no intro.
  confidence  -- HOW CERTAIN the system is: the Tier 1 vs Tier 2 tone before
                 on-demand answers. Off => the answer plays with no tone.

Only the AUDIO channel is switched. Underlying data (frame_type in the
/process response, graph edges, the retrievable index, the answer text)
is unchanged, so conditions differ in what the listener hears and nothing
else -- a fair comparison.

The condition is chosen once per document at /process time (baked into the
rendered audio), stored with the document, and reused by /ask, so one
participant's session stays in one consistent condition.

Spec formats accepted by parse_channels():
  preset:  "full" | "no_spatial" | "no_framing" | "no_confidence" | "baseline"
  custom:  "spatial=off,framing=on,confidence=off"   (unlisted keys stay on)
Environment defaults (when no spec is given): CHANNEL_SPATIAL,
CHANNEL_FRAMING, CHANNEL_CONFIDENCE, each true unless set to a false-like
value (false/0/off/no).
"""
import os
from dataclasses import dataclass

CENTRED_BBOX = [500, 500, 500, 500]  # neutral position: azimuth 0, mid-depth (matches on-demand Q&A audio)

_FALSE_VALUES = {"false", "0", "off", "no"}
_TRUE_VALUES = {"true", "1", "on", "yes"}
_KEYS = ("spatial", "framing", "confidence")

_PRESETS = {
    "full": {"spatial": True, "framing": True, "confidence": True},
    "no_spatial": {"spatial": False, "framing": True, "confidence": True},
    "no_framing": {"spatial": True, "framing": False, "confidence": True},
    "no_confidence": {"spatial": True, "framing": True, "confidence": False},
    "baseline": {"spatial": False, "framing": False, "confidence": False},
}


@dataclass(frozen=True)
class ChannelConfig:
    spatial: bool = True
    framing: bool = True
    confidence: bool = True

    def to_dict(self) -> dict:
        return {"spatial": self.spatial, "framing": self.framing, "confidence": self.confidence}

    @property
    def label(self) -> str:
        """Preset name if this matches one, else a compact custom form (e.g. 'spatial=off')."""
        for name, values in _PRESETS.items():
            if values == self.to_dict():
                return name
        return ",".join(f"{k}={'on' if v else 'off'}" for k, v in self.to_dict().items() if not v)

    @classmethod
    def from_dict(cls, data: dict | None) -> "ChannelConfig":
        if not data:
            return cls()
        return cls(**{k: bool(data.get(k, True)) for k in _KEYS})


def _env_flag(name: str) -> bool:
    return os.getenv(name, "true").strip().lower() not in _FALSE_VALUES


def default_config() -> ChannelConfig:
    """Config from environment variables (all channels on unless a CHANNEL_* variable says otherwise)."""
    return ChannelConfig(
        spatial=_env_flag("CHANNEL_SPATIAL"),
        framing=_env_flag("CHANNEL_FRAMING"),
        confidence=_env_flag("CHANNEL_CONFIDENCE"),
    )


def parse_channels(spec: str | None) -> ChannelConfig:
    """
    Parses a request-level channel spec (see module docstring). None or an
    empty string returns the environment default. Raises ValueError with a
    human-readable message on anything unrecognised -- a typo in a study
    condition must fail loudly, not silently run the wrong condition.
    """
    if spec is None or not spec.strip():
        return default_config()

    spec = spec.strip().lower()
    if spec in _PRESETS:
        return ChannelConfig(**_PRESETS[spec])

    values = dict(_PRESETS["full"])
    for part in spec.split(","):
        key, sep, raw = part.partition("=")
        key, raw = key.strip(), raw.strip()
        if not sep or key not in _KEYS:
            raise ValueError(
                f"Unrecognised channel spec {part.strip()!r}. Use a preset ({', '.join(_PRESETS)}) "
                f"or key=on/off pairs for: {', '.join(_KEYS)}."
            )
        if raw in _TRUE_VALUES:
            values[key] = True
        elif raw in _FALSE_VALUES:
            values[key] = False
        else:
            raise ValueError(f"Channel {key!r} must be on or off, got {raw!r}.")
    return ChannelConfig(**values)
