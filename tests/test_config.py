import pytest

from fractureguard.config import PROJECT_ROOT, AppConfig, ConfigError, load_config


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    monkeypatch.delenv("FRACTUREGUARD_CONFIG", raising=False)
    monkeypatch.delenv("FRACTUREGUARD_WEIGHTS", raising=False)


def test_default_file_matches_code_defaults():
    assert load_config() == AppConfig()


def test_environment_overrides_weights(monkeypatch):
    monkeypatch.setenv("FRACTUREGUARD_WEIGHTS", "models/other.pt")
    assert load_config().weights == PROJECT_ROOT / "models" / "other.pt"


@pytest.mark.parametrize(
    "text",
    ["confidence: 1.5", "image_size: 100", "fracture_classes: []", "typo: 1", "train: {typo: 1}"],
)
def test_invalid_settings_are_rejected(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")
