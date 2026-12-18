from pathlib import Path

# app/backend/core/paths.py -> repository root
ROOT = Path(__file__).resolve().parents[3]
APP_DIR = ROOT / "app"
CONFIG_PATH = APP_DIR / "config.toml"
FRONTEND_DIST = APP_DIR / "frontend" / "dist"
