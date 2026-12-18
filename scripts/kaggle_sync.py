#!/usr/bin/env python3
"""
Reliable Kaggle Dataset sync for Carnage-Lite (25M checkpoints, max 10 kept, CSVs, and logs).
Supports both one-shot (`--once`) and continuous 25M-checkpoint watching (`--watch`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Iterable, Optional, Tuple


DEFAULT_DATASET_ID = "peroplayer/carnage-lite-checkpoints"
DEFAULT_CHECKPOINTS_DIR = Path("/kaggle/working/checkpoints")
DEFAULT_LOG_FILE = Path("/kaggle/working/train.log")
DEFAULT_STAGE_DIR = Path("/tmp/kaggle_dataset_stage")
DEFAULT_MAX_KEEP = 10
DEFAULT_POLL_SECONDS = 15
STATE_FILES = (
    "wandb_run_id.txt",
    "elo_history.csv",
    "reward_episode_metrics.csv",
    "mode_state.json",
    "mode_state.json.bak",
)


def numbered_dirs(parent: Path) -> list[Path]:
    if not parent.exists():
        return []
    return sorted(
        [item for item in parent.iterdir() if item.is_dir() and item.name.isdigit()],
        key=lambda item: int(item.name),
    )


def is_complete_checkpoint(folder: Path) -> bool:
    return (folder / "RUNNING_STATS.json").is_file() and (folder / "POLICY.lt").is_file()


def _file_size(path: Path) -> int:
    return path.stat().st_size if path.is_file() else 0


def dataset_signature(
    checkpoints_dir: Path,
) -> Tuple[str, int, int, int]:
    complete = [p for p in numbered_dirs(checkpoints_dir) if is_complete_checkpoint(p)]
    latest_name = complete[-1].name if complete else "none"
    pv_count = len(numbered_dirs(checkpoints_dir / "policy_versions"))
    elo_size = _file_size(checkpoints_dir / "elo_history.csv")
    metrics_size = _file_size(checkpoints_dir / "reward_episode_metrics.csv")
    return (latest_name, pv_count, elo_size, metrics_size)


def is_upload_error(returncode: int, output: str) -> bool:
    if returncode != 0:
        return True
    lower = (output or "").lower()
    return (
        "dataset version creation error" in lower
        or "dataset creation error" in lower
        or "error:" in lower
        or "401 unauthorized" in lower
        or "403 forbidden" in lower
    )


def resolve_credentials(
    dataset_id: str,
    username: str = "",
    key: str = "",
    env: Optional[dict[str, str]] = None,
    kaggle_json_candidates: Optional[Iterable[Path]] = None,
    use_kaggle_secrets: bool = True,
) -> Tuple[str, str]:
    target_env = env if env is not None else os.environ
    resolved_user = (
        username.strip()
        or target_env.get("KAGGLE_USERNAME", "").strip()
        or (dataset_id.split("/", 1)[0].strip() if "/" in dataset_id else "")
    )
    resolved_key = (
        key.strip()
        or target_env.get("KAGGLE_API_TOKEN", "").strip()
        or target_env.get("KAGGLE_KEY", "").strip()
    )

    if (not resolved_key or not resolved_user) and use_kaggle_secrets:
        try:
            from kaggle_secrets import UserSecretsClient

            secrets = UserSecretsClient()
            if not resolved_user:
                resolved_user = (secrets.get_secret("KAGGLE_USERNAME") or "").strip()
            if not resolved_key:
                for secret_name in ("KAGGLE_API_TOKEN", "KAGGLE_KEY"):
                    try:
                        val = (secrets.get_secret(secret_name) or "").strip()
                    except Exception:
                        val = ""
                    if val:
                        resolved_key = val
                        break
        except Exception:
            pass

    if not resolved_key or not resolved_user:
        candidates = list(
            kaggle_json_candidates
            if kaggle_json_candidates is not None
            else (
                Path.home() / ".kaggle" / "kaggle.json",
                Path.home() / ".config" / "kaggle" / "kaggle.json",
            )
        )
        for cfg in candidates:
            if not cfg.is_file():
                continue
            try:
                data = json.loads(cfg.read_text(encoding="utf-8"))
                resolved_user = resolved_user or str(data.get("username", "")).strip()
                resolved_key = resolved_key or str(data.get("key", "")).strip()
                if resolved_user and resolved_key:
                    break
            except Exception:
                continue

    if not resolved_user or not resolved_key:
        raise RuntimeError(
            "Missing Kaggle credentials. Set KAGGLE_KEY (or Add-ons -> Secrets KAGGLE_USERNAME & KAGGLE_KEY toggled ON)."
        )

    target_env["KAGGLE_USERNAME"] = resolved_user
    if resolved_key.startswith("KGAT_"):
        target_env["KAGGLE_API_TOKEN"] = resolved_key
    target_env["KAGGLE_KEY"] = resolved_key
    return resolved_user, resolved_key


def _run_streaming(
    cmd: list[str],
    env: Optional[dict[str, str]] = None,
    stream: bool = True,
) -> Tuple[int, str]:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        lines.append(line)
        if stream:
            print(f"[kaggle-sync] {line}", end="", flush=True)
    proc.wait()
    return proc.returncode, "".join(lines)


def verify_dataset_access(
    dataset_id: str,
    env: Optional[dict[str, str]] = None,
    runner: Optional[Callable[[list[str], Optional[dict[str, str]], bool], Tuple[int, str]]] = None,
) -> str:
    run_fn = runner or _run_streaming
    code, out = run_fn(["kaggle", "datasets", "status", dataset_id], env, False)
    lower = out.lower()
    if code == 0 and not is_upload_error(code, out):
        return "exists"
    if "404" in lower or "not found" in lower:
        return "missing"
    if "401" in lower or "unauthorized" in lower or "missing" in lower:
        raise RuntimeError(
            f"Kaggle auth check failed for {dataset_id}: {out.strip()}. "
            "If using a KGAT_ beta token vs legacy API key, verify KAGGLE_KEY from Settings -> API -> Create Legacy API Key."
        )
    # Non-fatal status check error (e.g., transient network); let upload attempt report exact failure.
    return "unknown"


def stage_snapshot(
    dataset_id: str,
    checkpoints_dir: Path,
    stage_dir: Path,
    log_file: Optional[Path] = None,
    max_keep: int = DEFAULT_MAX_KEEP,
    prune_local: bool = True,
) -> Tuple[str, list[str]]:
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    complete_ckpts = [
        ckpt for ckpt in numbered_dirs(checkpoints_dir) if is_complete_checkpoint(ckpt)
    ]
    if prune_local:
        for stale in complete_ckpts[:-max_keep]:
            shutil.rmtree(stale, ignore_errors=True)

    kept_ckpts = complete_ckpts[-max_keep:]
    for ckpt in kept_ckpts:
        shutil.copytree(ckpt, stage_dir / ckpt.name)

    pv_dir = checkpoints_dir / "policy_versions"
    if pv_dir.is_dir():
        pv_stage = stage_dir / "policy_versions"
        pv_stage.mkdir(parents=True, exist_ok=True)
        for pv in numbered_dirs(pv_dir):
            if (pv / "POLICY.lt").is_file():
                shutil.copytree(pv, pv_stage / pv.name)

    for fname in STATE_FILES:
        src = checkpoints_dir / fname
        if src.is_file():
            shutil.copy2(src, stage_dir / fname)
    if log_file is not None and log_file.is_file():
        shutil.copy2(log_file, stage_dir / "train.log")

    slug_title = dataset_id.split("/")[-1].replace("-", " ").title()
    meta = {
        "title": slug_title,
        "id": dataset_id,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (stage_dir / "dataset-metadata.json").write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )

    latest_step = kept_ckpts[-1].name if kept_ckpts else "none"
    return latest_step, [p.name for p in kept_ckpts]


def sync_once(
    dataset_id: str = DEFAULT_DATASET_ID,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    log_file: Optional[Path] = DEFAULT_LOG_FILE,
    stage_dir: Path = DEFAULT_STAGE_DIR,
    max_keep: int = DEFAULT_MAX_KEEP,
    phase: Optional[int] = None,
    username: str = "",
    key: str = "",
    force: bool = False,
    last_sig: Optional[Tuple[str, int, int, int]] = None,
    prune_local: bool = True,
    verify_auth: bool = True,
    runner: Optional[Callable[[list[str], Optional[dict[str, str]], bool], Tuple[int, str]]] = None,
) -> Tuple[bool, Tuple[str, int, int, int]]:
    sig = dataset_signature(checkpoints_dir)
    if sig[0] == "none" and not (
        (checkpoints_dir / "wandb_run_id.txt").is_file()
        or (checkpoints_dir / "elo_history.csv").is_file()
    ):
        return False, sig
    if not force and last_sig is not None and sig == last_sig:
        return False, sig

    env = os.environ.copy()
    resolve_credentials(dataset_id=dataset_id, username=username, key=key, env=env)
    run_fn = runner or _run_streaming
    if verify_auth:
        verify_dataset_access(dataset_id=dataset_id, env=env, runner=run_fn)

    latest_step, kept_names = stage_snapshot(
        dataset_id=dataset_id,
        checkpoints_dir=checkpoints_dir,
        stage_dir=stage_dir,
        log_file=log_file,
        max_keep=max_keep,
        prune_local=prune_local,
    )
    msg = (
        f"Carnage-Lite phase {phase} step {latest_step}"
        if phase is not None
        else f"Carnage-Lite step {latest_step}"
    )

    try:
        print(
            f"[kaggle-sync] Uploading {len(kept_names)} checkpoints (latest={latest_step}) to {dataset_id}...",
            flush=True,
        )
        code, out = run_fn(
            ["kaggle", "datasets", "version", "-p", str(stage_dir), "-m", msg, "--dir-mode", "zip"],
            env,
            True,
        )
        if is_upload_error(code, out):
            create_code, create_out = run_fn(
                ["kaggle", "datasets", "create", "-p", str(stage_dir), "--dir-mode", "zip"],
                env,
                True,
            )
            if is_upload_error(create_code, create_out):
                raise RuntimeError(
                    f"kaggle upload failed (exit={code}): {out.strip()} | create (exit={create_code}): {create_out.strip()}"
                )
        print(f"[kaggle-sync] Synced {dataset_id} at step {latest_step} (kept={len(kept_names)})", flush=True)
        return True, sig
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def watch_loop(
    stop_event: Optional[threading.Event] = None,
    poll_seconds: int = DEFAULT_POLL_SECONDS,
    **sync_kwargs,
) -> None:
    checkpoints_dir = Path(sync_kwargs.get("checkpoints_dir", DEFAULT_CHECKPOINTS_DIR))
    last_sig = sync_kwargs.pop("last_sig", None)
    if last_sig is None and numbered_dirs(checkpoints_dir):
        last_sig = dataset_signature(checkpoints_dir)

    stopper = stop_event or threading.Event()
    while not stopper.wait(poll_seconds):
        try:
            _, new_sig = sync_once(last_sig=last_sig, **sync_kwargs)
            last_sig = new_sig
        except Exception as exc:
            print(f"[kaggle-sync] Will retry in {poll_seconds}s: {exc}", flush=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Sync Carnage-Lite checkpoints & CSVs to Kaggle Datasets.")
    parser.add_argument("--dataset", default=os.environ.get("KAGGLE_DATASET_ID", DEFAULT_DATASET_ID))
    parser.add_argument("--checkpoints-dir", type=Path, default=DEFAULT_CHECKPOINTS_DIR)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE)
    parser.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    parser.add_argument("--keep", type=int, default=DEFAULT_MAX_KEEP)
    parser.add_argument("--poll-seconds", type=int, default=DEFAULT_POLL_SECONDS)
    parser.add_argument("--phase", type=int, default=None)
    parser.add_argument("--username", default="")
    parser.add_argument("--key", default="")
    parser.add_argument("--no-prune", action="store_true")
    parser.add_argument("--watch", action="store_true", help="Poll every --poll-seconds and upload each new 25M checkpoint.")
    args = parser.parse_args(argv)

    if args.watch:
        try:
            watch_loop(
                poll_seconds=args.poll_seconds,
                dataset_id=args.dataset,
                checkpoints_dir=args.checkpoints_dir,
                log_file=args.log_file,
                stage_dir=args.stage_dir,
                max_keep=args.keep,
                phase=args.phase,
                username=args.username,
                key=args.key,
                prune_local=not args.no_prune,
            )
        except KeyboardInterrupt:
            return 0
        return 0

    did_sync, _ = sync_once(
        dataset_id=args.dataset,
        checkpoints_dir=args.checkpoints_dir,
        log_file=args.log_file,
        stage_dir=args.stage_dir,
        max_keep=args.keep,
        phase=args.phase,
        username=args.username,
        key=args.key,
        force=True,
        prune_local=not args.no_prune,
    )
    if not did_sync:
        print(f"[kaggle-sync] Nothing to sync yet in {args.checkpoints_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
