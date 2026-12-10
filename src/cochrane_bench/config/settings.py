"""Runtime settings.

Layered configuration adapted (and trimmed) from the upstream
``normative-discourse`` project: non-secret defaults live in
``config/default_settings.toml``; secrets and per-machine overrides come from
``.env`` / environment variables via ``pydantic-settings``.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root = three parents up from this file
# (src/cochrane_bench/config/settings.py -> repo root).
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SETTINGS_TOML = PROJECT_ROOT / "config" / "default_settings.toml"


def load_toml_defaults(path: Path = DEFAULT_SETTINGS_TOML) -> dict:
    """Read the non-secret TOML defaults. Missing file -> empty dict."""
    if not path.exists():
        return {}
    with path.open("rb") as fh:
        return tomllib.load(fh)


class Settings(BaseSettings):
    """Secrets + machine-specific configuration.

    Only the fields Cochrane-bench actually needs are kept (the upstream
    settings carried Adobe/Elsevier/Wiley/Unpaywall/LLM fields we dropped).
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    pubmed_email: str = Field(default="")
    pubmed_api_key: Optional[str] = Field(default=None)
    log_level: str = Field(default="INFO")

    # --- Non-secret corpus/eutils knobs, loaded from TOML at construction. ---
    journal: str = Field(default="Cochrane Database Syst Rev")
    date_start: str = Field(default="2016/01/01")
    date_end: str = Field(default="2026/12/31")
    candidate_filter: str = Field(default="open access")
    efetch_batch_size: int = Field(default=200)
    api_delay: float = Field(default=0.34)

    def __init__(self, **kwargs):
        toml = load_toml_defaults()
        corpus = toml.get("corpus", {})
        eutils = toml.get("eutils", {})
        # Environment / explicit kwargs win over TOML defaults.
        merged = {
            "journal": corpus.get("journal"),
            "date_start": corpus.get("date_start"),
            "date_end": corpus.get("date_end"),
            "candidate_filter": corpus.get("candidate_filter"),
            "efetch_batch_size": eutils.get("efetch_batch_size"),
            "api_delay": eutils.get("api_delay"),
        }
        for key, value in merged.items():
            if value is not None and key not in kwargs:
                kwargs[key] = value
        super().__init__(**kwargs)

    @property
    def effective_api_delay(self) -> float:
        """Faster polling is allowed once an API key is present."""
        if self.pubmed_api_key:
            return min(self.api_delay, 0.1)
        return max(self.api_delay, 0.34)

    def validate_required(self) -> list[str]:
        """Return a list of human-readable errors; empty means OK."""
        errors: list[str] = []
        if not self.pubmed_email:
            errors.append(
                "PUBMED_EMAIL is not set (required for NCBI E-utilities)."
            )
        return errors
