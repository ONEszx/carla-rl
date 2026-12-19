"""Run the minimum Chapter-2 method/ablation matrix with isolated output directories."""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "experiments" / "chapter2_online" / "train_adaptation.py"
VARIANTS = {
    "offline_online_fixed": ["--online_mode", "baseline", "--offline_ratio", "0.70"],
    "online_only": ["--online_mode", "baseline", "--offline_ratio", "0.0"],
    "active_no_novelty": ["--online_mode", "active", "--active_lambda_novelty", "0.0"],
    "active_no_cost": ["--online_mode", "active", "--active_cost_weight", "0.0"],
    "active_no_decoupling": ["--online_mode", "active", "--disable_actor_critic_decoupling"],
    "active_no_risk_penalty": ["--online_mode", "active", "--action_risk_penalty", "0.0", "--safety_uncertainty_threshold", "999999"],
    "full": ["--online_mode", "active"],
}

# Explicitly freeze the successful V4 profile. Trainer defaults are intentionally
# conservative V5-style settings and must not silently change formal V4 ablations.
V4_PROFILE = [
    "--active_eta", "1.0",
    "--online_actor_lr", "3e-4",
    "--key_online_ratio", "0.25",
    "--actor_offline_ratio", "0.70",
    "--mixed_schedule_start_offline_ratio", "0.85",
    "--mixed_schedule_end_offline_ratio", "0.70",
    "--mixed_schedule_warmup_epochs", "2",
    "--mixed_schedule_ramp_epochs", "4",
    "--active_action_selection", "policy",
]


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0,1,2])
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--model_id", type=int, default=100)
    p.add_argument("--output_root", default=str(ROOT/"outputs"/"chapter2_online"/"formal"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--online_epochs", type=int, default=8)
    p.add_argument("--episodes_per_epoch", type=int, default=2)
    p.add_argument("--max_steps_per_episode", type=int, default=300)
    p.add_argument("--updates_per_epoch", type=int, default=500)
    p.add_argument("--number_of_vehicles", type=int, default=50)
    p.add_argument("--continue_on_error", action="store_true")
    return p.parse_args()


def main():
    args=parse_args(); root=Path(args.output_root).resolve(); root.mkdir(parents=True,exist_ok=True)
    manifest={"variants":args.variants,"seeds":args.seeds,"runs":[]}
    for variant in args.variants:
        for seed in args.seeds:
            out=root/variant/f"seed_{seed}"
            cmd=[sys.executable,str(ENTRY),"--ckpt_dir",str(Path(args.ckpt_dir).resolve()),"--model_id",str(args.model_id),
                 "--device",args.device,"--seed",str(seed),"--online_epochs",str(args.online_epochs),
                 "--episodes_per_epoch",str(args.episodes_per_epoch),"--max_steps_per_episode",str(args.max_steps_per_episode),
                 "--updates_per_epoch",str(args.updates_per_epoch),"--number_of_vehicles",str(args.number_of_vehicles),
                 "--number_of_walkers","0","--use_current_world","--output_dir",str(out),
                 *(V4_PROFILE if variant.startswith("active_") or variant == "full" else []),
                 *VARIANTS[variant]]
            print(f"\n[Run] {variant} seed={seed}",flush=True)
            proc=subprocess.run(cmd,cwd=str(ROOT))
            manifest["runs"].append({"variant":variant,"seed":seed,"output":str(out),"returncode":proc.returncode})
            (root/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
            if proc.returncode and not args.continue_on_error:
                raise SystemExit(proc.returncode)

if __name__=="__main__":
    main()
