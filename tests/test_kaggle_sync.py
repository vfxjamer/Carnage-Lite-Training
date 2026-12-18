import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import kaggle_sync  # noqa: E402


class KaggleSyncTests(unittest.TestCase):
    def _make_checkpoint(self, root: Path, step: int, complete: bool = True) -> Path:
        ckpt = root / str(step)
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "POLICY.lt").write_text("policy", encoding="utf-8")
        if complete:
            (ckpt / "RUNNING_STATS.json").write_text("{}", encoding="utf-8")
        return ckpt

    def test_resolve_credentials_handles_legacy_and_kgat(self):
        env = {}
        user, key = kaggle_sync.resolve_credentials(
            dataset_id="peroplayer/carnage-lite-checkpoints",
            key="KGAT_test_token",
            env=env,
            kaggle_json_candidates=[],
            use_kaggle_secrets=False,
        )
        self.assertEqual(user, "peroplayer")
        self.assertEqual(key, "KGAT_test_token")
        self.assertEqual(env["KAGGLE_USERNAME"], "peroplayer")
        self.assertEqual(env["KAGGLE_KEY"], "KGAT_test_token")
        self.assertEqual(env["KAGGLE_API_TOKEN"], "KGAT_test_token")

        with self.assertRaises(RuntimeError):
            kaggle_sync.resolve_credentials(
                dataset_id="peroplayer/carnage-lite-checkpoints",
                env={},
                kaggle_json_candidates=[],
                use_kaggle_secrets=False,
            )

    def test_dataset_signature_ignores_incomplete_and_tracks_csv_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_root = Path(tmp) / "checkpoints"
            ckpt_root.mkdir()
            self._make_checkpoint(ckpt_root, 1000, complete=True)
            self._make_checkpoint(ckpt_root, 2000, complete=False)  # missing RUNNING_STATS.json
            (ckpt_root / "elo_history.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            sig1 = kaggle_sync.dataset_signature(ckpt_root)
            self.assertEqual(sig1[0], "1000")

            (ckpt_root / "reward_episode_metrics.csv").write_text("step,val\n1,5\n", encoding="utf-8")
            sig2 = kaggle_sync.dataset_signature(ckpt_root)
            self.assertNotEqual(sig1, sig2)

    def test_stage_snapshot_caps_at_ten_and_copies_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt_root = tmp_path / "checkpoints"
            stage_dir = tmp_path / "stage"
            log_file = tmp_path / "train.log"
            log_file.write_text("log line\n", encoding="utf-8")

            for i in range(1, 13):
                self._make_checkpoint(ckpt_root, i * 5_000_000, complete=True)
            # Also create an active partial checkpoint dir that must not be synced.
            self._make_checkpoint(ckpt_root, 65_000_000, complete=False)

            pv = ckpt_root / "policy_versions" / "5000000"
            pv.mkdir(parents=True)
            (pv / "POLICY.lt").write_text("pv", encoding="utf-8")

            for fname in ("wandb_run_id.txt", "elo_history.csv", "reward_episode_metrics.csv", "mode_state.json"):
                (ckpt_root / fname).write_text(fname, encoding="utf-8")

            latest_step, kept = kaggle_sync.stage_snapshot(
                dataset_id="peroplayer/carnage-lite-checkpoints",
                checkpoints_dir=ckpt_root,
                stage_dir=stage_dir,
                log_file=log_file,
                max_keep=10,
                prune_local=True,
            )
            self.assertEqual(latest_step, "60000000")
            self.assertEqual(len(kept), 10)
            self.assertFalse((ckpt_root / "5000000").exists())
            self.assertFalse((ckpt_root / "10000000").exists())
            self.assertTrue((ckpt_root / "15000000").exists())
            self.assertTrue((stage_dir / "wandb_run_id.txt").is_file())
            self.assertTrue((stage_dir / "elo_history.csv").is_file())
            self.assertTrue((stage_dir / "reward_episode_metrics.csv").is_file())
            self.assertTrue((stage_dir / "mode_state.json").is_file())
            self.assertTrue((stage_dir / "train.log").is_file())
            self.assertTrue((stage_dir / "policy_versions" / "5000000" / "POLICY.lt").is_file())
            meta = json.loads((stage_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["id"], "peroplayer/carnage-lite-checkpoints")

    def test_sync_once_detects_silent_zero_exit_error_and_cleans_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt_root = tmp_path / "checkpoints"
            stage_dir = tmp_path / "stage"
            self._make_checkpoint(ckpt_root, 1_095_000_000, complete=True)

            def fake_runner_fail_on_exit0(cmd, env, stream):
                if "status" in cmd:
                    return 0, "ready"
                return 0, "Dataset version creation error: Upload quota exceeded"

            with self.assertRaises(RuntimeError):
                kaggle_sync.sync_once(
                    dataset_id="peroplayer/carnage-lite-checkpoints",
                    checkpoints_dir=ckpt_root,
                    log_file=None,
                    stage_dir=stage_dir,
                    key="dummy_key",
                    force=True,
                    runner=fake_runner_fail_on_exit0,
                )
            self.assertFalse(stage_dir.exists())


if __name__ == "__main__":
    unittest.main()
