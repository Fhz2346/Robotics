from vis import ANIMATION_FPS, save_visualizations
import hydra
from init_task import p, client_id
from run import simulate
from Pathes import P


@hydra.main(config_path=str(P.cfg_dir), config_name="lift", version_base=None)
def main(cfg):
    try:
        logs, frames, true_mass = simulate(cfg, ANIMATION_FPS)
        out_dir = save_visualizations(logs, frames, true_mass, cfg.controller.scheduler.enabled)
        print(f"Saved Matplotlib visualizations to: {out_dir}")
    finally:
        p.disconnect(physicsClientId=client_id)


if __name__ == "__main__":
    main()

