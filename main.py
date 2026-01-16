# main.py
from __future__ import annotations
import hydra
from omegaconf import DictConfig
from src.ramis.pipeline import run_pipeline

@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    run_pipeline(cfg)

if __name__ == "__main__":
    main()
