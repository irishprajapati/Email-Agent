import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
from dotenv import load_dotenv

# Load .env variables if present
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Config:
    def __init__(self, config_path: Optional[Path] = None, rules_path: Optional[Path] = None):
        self.config_path = config_path or (BASE_DIR / "config.yaml")
        self.rules_path = rules_path or (BASE_DIR / "rules.yaml")

        self.raw_config = self._load_yaml(self.config_path)
        self.raw_rules = self._load_yaml(self.rules_path)

    def _load_yaml(self, path: Path) -> Dict[str, Any]:
        if not path.exists():
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    @property
    def enabled(self) -> bool:
        # Check kill switch: STOP file or config enabled=false
        stop_file = BASE_DIR / "STOP"
        if stop_file.exists():
            return False
        return bool(self.raw_config.get("enabled", True))

    @property
    def llm_provider(self) -> str:
        return os.getenv("LLM_PROVIDER", self.raw_config.get("llm", {}).get("provider", "ollama"))

    @property
    def llm_model(self) -> str:
        return os.getenv("LLM_MODEL", self.raw_config.get("llm", {}).get("model", "llama3"))

    @property
    def llm_base_url(self) -> str:
        return os.getenv("LLM_BASE_URL", self.raw_config.get("llm", {}).get("base_url", "http://localhost:11434"))

    @property
    def llm_timeout(self) -> int:
        return int(self.raw_config.get("llm", {}).get("timeout_seconds", 30))

    @property
    def gmail_credentials_path(self) -> Path:
        p = os.getenv("GMAIL_CREDENTIALS_PATH", self.raw_config.get("gmail", {}).get("credentials_path", "credentials.json"))
        return BASE_DIR / p if not Path(p).is_absolute() else Path(p)

    @property
    def gmail_token_path(self) -> Path:
        p = os.getenv("GMAIL_TOKEN_PATH", self.raw_config.get("gmail", {}).get("token_path", "token.json"))
        return BASE_DIR / p if not Path(p).is_absolute() else Path(p)

    @property
    def max_email_body_length(self) -> int:
        return int(self.raw_config.get("security", {}).get("max_email_body_length", 3000))

    @property
    def allowlisted_senders(self) -> List[str]:
        return self.raw_rules.get("allowlist", {}).get("senders", [])

    @property
    def allowlisted_domains(self) -> List[str]:
        return self.raw_rules.get("allowlist", {}).get("domains", [])

    @property
    def tone_and_style(self) -> Dict[str, Any]:
        return self.raw_rules.get("tone_and_style", {})

    @property
    def hard_rules(self) -> List[str]:
        return self.raw_rules.get("hard_rules", [])


def get_config() -> Config:
    return Config()
