from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Pathes:
    wsf = Path(__file__).resolve().parent.parent
    asset_dir = wsf / "asset"
    scripts_dir = wsf / "scripts"
    out_dir = wsf / "output"
    cfg_dir = wsf / "config"


P = Pathes()
