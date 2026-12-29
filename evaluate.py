"""Final evaluation with BC_train and H_proxy in both player positions, as in the experiments.

    python evaluate.py --run-dir runs/hawm_cr_s9456 --checkpoint 500000 --layout coordination_ring --out-json eval.json
    python evaluate.py --ppo-ckpt runs/ppobc_cr_s9456/<checkpoint>.pt --layout cramped_room --out-json eval_ppo.json
    python evaluate.py --baseline bc_train --layout cramped_room --out-json eval_bc_hproxy.json

Runs the unchanged evaluator `rssm.final_eval` under strict deterministic algorithms with the reported protocol:
40 episodes per partner and seat, 10 parallel environments, evaluation seed 2026, horizon 400, ego actions sampled
from the actor. The per-episode returns and the joint actions of every game are written to --out-json (and a
*_replays.json next to it). For Counter Circuit the partner models are registered in memory first (cli_common.py).
Extra arguments after `--` are passed to rssm.final_eval unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cli_common as C

PROTOCOL = ["--num-episodes", "40", "--num-envs", "10", "--seed", "2026", "--horizon", "400",
            "--allow-nonfinal-checkpoint"]


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    who = p.add_mutually_exclusive_group(required=True)
    who.add_argument("--run-dir", help="world-model run folder (contains dreamer_actor_step<N>.pt)")
    who.add_argument("--ckpt", help="world-model actor checkpoint dreamer_actor_step<N>.pt")
    who.add_argument("--ppo-ckpt", help="PPO-BC policy checkpoint")
    who.add_argument("--baseline", choices=["bc_train", "stay"], help="no learning agent (BC_train+H_proxy reference)")
    p.add_argument("--checkpoint", type=int, help="env step of the checkpoint (with --run-dir)")
    p.add_argument("--layout", required=True, choices=C.LAYOUTS)
    p.add_argument("--out-json", required=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.run_dir:
        if a.checkpoint is None:
            raise SystemExit("--run-dir needs --checkpoint")
        who_args = ["--ckpt", os.path.join(a.run_dir, f"dreamer_actor_step{a.checkpoint}.pt")]
    elif a.ckpt:
        who_args = ["--ckpt", a.ckpt]
    elif a.ppo_ckpt:
        who_args = ["--ppo-ckpt", a.ppo_ckpt]
    else:
        who_args = ["--baseline", a.baseline]
    who_args = [os.path.abspath(x) if x.endswith(".pt") else x for x in who_args]
    fargs = who_args + ["--layout", a.layout] + PROTOCOL + ["--out-json", os.path.abspath(a.out_json)] \
        + (["--cpu"] if a.cpu else []) + extra
    print(json.dumps({"command": ["python", "-m", "rssm.final_eval"] + fargs}), flush=True)
    if a.dry_run:
        return
    C.reexec_with_deterministic_env()
    C.prepare_imports()
    if a.layout == C.CC:
        print("[evaluate] Counter Circuit partners registered: "
              + json.dumps(C.register_counter_circuit_partners(eval_pins=True)), flush=True)
    from rssm.dv3.determinism import apply_determinism
    print(f"[evaluate] strict determinism: {apply_determinism(True)}", flush=True)
    from rssm import final_eval as F
    sys.argv = ["rssm.final_eval"] + fargs
    F.main(fargs)


if __name__ == "__main__":
    main()
