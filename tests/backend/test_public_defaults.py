from backend.config import AppSettings, repo_root
from backend.acemusic_flash.paths import default_models_dir

def test_public_model_defaults_are_portable():
    settings = AppSettings.built_in_defaults()
    assert settings.host == "127.0.0.1"
    assert settings.model_path == str(repo_root() / "models" / "MiniMax-Music3")
    assert default_models_dir() == repo_root() / "models" / "ACE-Music-V1-Flash"
