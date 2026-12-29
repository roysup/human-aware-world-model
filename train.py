"""Train one reported model on one layout with one seed, using the exact configuration of the experiments.

    python train.py --model HAWM --layout coordination_ring --seed 9456 --out-dir runs/hawm_cr_s9456
    python train.py --model PPO-BC --layout cramped_room --seed 9456 --out-dir runs/ppobc_cr_s9456
    python train.py --model HAWM-Coupled --layout cramped_room --seed 0 --out-dir runs/smoke --smoke

World models run the unchanged trainer `python -m rssm.dv3.train` with the flags stored in
configs/<model>/<layout>.json, plus --seed, --out-dir, --stop-at-env-steps and --deterministic. The shaping weight is
annealed over a nominal 10^6-step budget (--total-env-steps 1000000); runs stop at 512,000 steps by default and write
checkpoints every 50,000 steps (the reported checkpoints are 200,000 and 500,000). Use --resume to continue a run.
PPO-BC runs the unchanged `python -m ppo_bc.train` (Carroll et al., 2019, protocol; see configs/ppo_bc/).
--smoke replaces the configuration by a tiny CPU setting that only checks the installation.
--dry-run prints the trainer command without running it.
"""
from __future__ import annotations

import argparse
import json
import runpy
import sys

import cli_common as C


def trainer_argv(model: str, layout: str, seed: int, out_dir: str, stop: int, smoke: bool,
                 deterministic: bool, resume: bool, cpu: bool):
    cfg = C.load_config(model, layout)
    if model == C.PPO_BC:
        argv = list(cfg["trainer_flags"]) + ["--seed", str(seed), "--out-dir", out_dir]
        if smoke:
            argv += list(cfg["smoke_flags"])
        elif cpu:
            argv += ["--device", "cpu"]
        return "ppo_bc.train", argv + (["--resume"] if resume else [])
    if smoke:
        argv = list(cfg["smoke_trainer_flags"])
    else:
        argv = list(cfg["trainer_flags"]) + ["--stop-at-env-steps", str(stop)] + (["--cpu"] if cpu else [])
    argv += ["--seed", str(seed), "--out-dir", out_dir]
    if deterministic:
        argv.append("--deterministic")
    if resume:
        argv.append("--resume")
    return "rssm.dv3.train", argv


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help=f"one of {list(C.MODELS) + [C.PPO_BC]}")
    p.add_argument("--layout", required=True, choices=C.LAYOUTS)
    p.add_argument("--seed", type=int, required=True, help=f"reported seeds: {C.SEEDS}")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--stop-at-env-steps", type=int, default=512000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-deterministic", action="store_true",
                   help="disable strict deterministic algorithms (the reported runs used them)")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--smoke", action="store_true", help="tiny CPU run to check the installation")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    model = C.resolve_model(a.model)
    module, targv = trainer_argv(model, a.layout, a.seed, a.out_dir, a.stop_at_env_steps, a.smoke,
                                 not a.no_deterministic, a.resume, a.cpu)
    print(json.dumps({"model": model, "internal_model": C.MODELS.get(model, ("ppo_bc", "ppo_bc"))[1],
                      "command": ["python", "-m", module] + targv}), flush=True)
    if a.dry_run:
        return
    if not a.no_deterministic and model != C.PPO_BC:
        C.reexec_with_deterministic_env()
    C.prepare_imports()
    if a.layout == C.CC:
        print("[train] Counter Circuit partners registered: "
              + json.dumps(C.register_counter_circuit_partners(eval_pins=False)), flush=True)
    sys.argv = [module] + targv
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
