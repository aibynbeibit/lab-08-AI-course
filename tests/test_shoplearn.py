from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab08_core import InventoryEnv, ShopParams, check_bellman_backup, check_q_learning, greedy_policy, legal_mask
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

ROOT = Path(__file__).resolve().parents[1]


def cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "shoplearn", *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def q_digest(q: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


class LearnerTests(unittest.TestCase):
    def test_supplied_learner_checks(self) -> None:
        check_bellman_backup(bellman_backup)
        check_q_learning(epsilon_greedy, q_update)

    def test_epsilon_zero_only_selects_a_greedy_tie(self) -> None:
        params = ShopParams()
        mask = legal_mask(params)
        q = np.zeros(mask.shape)
        q[~mask] = -np.inf
        q[2, 0:4] = [3.0, 7.0, 7.0, 1.0]
        first = epsilon_greedy(q, 2, 0.0, mask, np.random.default_rng(1))
        second = epsilon_greedy(q, 2, 0.0, mask, np.random.default_rng(1))
        self.assertIn(first, (1, 2))
        self.assertEqual(first, second)
        policy = greedy_policy(q, mask)
        self.assertEqual(int(policy.probs[2].argmax()), 1)


class CheckpointTests(unittest.TestCase):
    def test_one_session_matches_reference_learning_loop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "trained.json"
            result = cli("train", "--fee", "200", "--days", "417", "--seed", "19",
                         "--out", str(checkpoint))
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(checkpoint.read_text(encoding="utf-8"))

            params = ShopParams(order_fixed_cost=200)
            mask = legal_mask(params)
            q = np.zeros(mask.shape)
            q[~mask] = -np.inf
            visits = np.zeros(mask.shape, dtype=np.int64)
            env_seed, agent_seed = np.random.SeedSequence(19).spawn(2)
            env = InventoryEnv(params)
            state, _ = env.reset(seed=env_seed)
            agent_rng = np.random.default_rng(agent_seed)
            for _ in range(417):
                action = epsilon_greedy(q, state, 0.2, mask, agent_rng)
                next_state, reward, terminated, truncated, _ = env.step(action)
                alpha = 0.5 / (1.0 + visits[state, action] / 50.0)
                visits[state, action] += 1
                q_update(q, state, action, reward, next_state, alpha, 0.95, mask)
                state = next_state
                if terminated or truncated:
                    state, _ = env.reset()
            stored_q = np.array([[float(x) if x is not None else -np.inf for x in row]
                                 for row in data["q"]])
            self.assertEqual(q_digest(stored_q), q_digest(q))
            self.assertEqual(data["visits"], visits.tolist())
            self.assertEqual(data["days_trained"], 417)

    def test_resuming_in_a_new_process_matches_one_uninterrupted_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split = root / "split.json"
            uninterrupted = root / "whole.json"
            first = cli("train", "--fee", "400", "--days", "137", "--seed", "23",
                        "--out", str(split))
            self.assertEqual(first.returncode, 0, first.stderr)
            resumed = cli("train", "--fee", "400", "--days", "284", "--seed", "23",
                          "--resume", str(split), "--out", str(split))
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            whole = cli("train", "--fee", "400", "--days", "421", "--seed", "23",
                        "--out", str(uninterrupted))
            self.assertEqual(whole.returncode, 0, whole.stderr)

            split_data = json.loads(split.read_text(encoding="utf-8"))
            whole_data = json.loads(uninterrupted.read_text(encoding="utf-8"))
            self.assertEqual(q_digest(np.array([[float(x) if x is not None else -np.inf for x in row]
                                                for row in split_data["q"]])),
                             q_digest(np.array([[float(x) if x is not None else -np.inf for x in row]
                                                for row in whole_data["q"]])))
            self.assertEqual(split_data["visits"], whole_data["visits"])
            self.assertEqual(split_data["agent_rng"], whole_data["agent_rng"])
            self.assertEqual(split_data["environment"], whole_data["environment"])
            self.assertEqual(split_data["days_trained"], 421)

            evaluated = cli("evaluate", str(split))
            self.assertEqual(evaluated.returncode, 0, evaluated.stderr)
            result = json.loads(evaluated.stdout)
            self.assertEqual(result["days_trained"], 421)
            self.assertEqual(result["q_sha256"], q_digest(np.array(
                [[float(x) if x is not None else -np.inf for x in row] for row in split_data["q"]])))
            self.assertEqual(len(result["policy"]), 11)

    def test_resume_can_write_a_new_file_across_episode_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first-session.json"
            continued = root / "continued.json"
            uninterrupted = root / "uninterrupted.json"
            initial = cli("train", "--fee", "200", "--days", "99", "--seed", "31",
                          "--out", str(first))
            self.assertEqual(initial.returncode, 0, initial.stderr)
            resumed = cli("train", "--fee", "200", "--days", "102", "--seed", "31",
                          "--resume", str(first), "--out", str(continued))
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            whole = cli("train", "--fee", "200", "--days", "201", "--seed", "31",
                        "--out", str(uninterrupted))
            self.assertEqual(whole.returncode, 0, whole.stderr)
            self.assertEqual(json.loads(continued.read_text(encoding="utf-8")),
                             json.loads(uninterrupted.read_text(encoding="utf-8")))
            self.assertTrue(first.exists())

    def test_resume_mismatch_does_not_write_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, output = root / "saved.json", root / "should-not-exist.json"
            trained = cli("train", "--fee", "0", "--days", "3", "--seed", "1",
                          "--alpha", "0.6", "--half-life", "30", "--epsilon", "0.3",
                          "--out", str(checkpoint))
            self.assertEqual(trained.returncode, 0, trained.stderr)
            mismatches = (("--fee", "50"), ("--seed", "2"), ("--alpha", "0.5"),
                          ("--half-life", "31"), ("--epsilon", "0.2"))
            for flag, value in mismatches:
                with self.subTest(flag=flag):
                    result = cli("train", "--fee", "0", "--days", "2", "--seed", "1",
                                 "--resume", str(checkpoint), "--out", str(output), flag, value)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("error:", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertFalse(output.exists())

    def test_bad_checkpoint_has_short_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            broken = Path(directory) / "broken.json"
            output = Path(directory) / "never-written.json"
            broken.write_text('{"format_version":', encoding="utf-8")
            result = cli("train", "--fee", "10", "--days", "2", "--seed", "1",
                         "--resume", str(broken), "--out", str(output))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("error:", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(output.exists())
            evaluated = cli("evaluate", str(broken))
            self.assertNotEqual(evaluated.returncode, 0)
            self.assertEqual(evaluated.stdout, "")
            self.assertNotIn("Traceback", evaluated.stderr)

    def test_invalid_arguments_are_short_errors(self) -> None:
        for args in (
            ("train", "--fee", "-1", "--days", "2", "--seed", "1", "--out", "x.json"),
            ("train", "--fee", "1", "--days", "0", "--seed", "1", "--out", "x.json"),
            ("train", "--fee", "1", "--days", "2", "--seed", "1", "--epsilon", "2", "--out", "x.json"),
            ("compare", "--fee", "1", "--days", "2", "--n-seeds", "1"),
            ("train", "--fee", "1", "--days", "2", "--seed", "1"),
        ):
            result = cli(*args)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("error:", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_compare_emits_one_json_object(self) -> None:
        result = cli("compare", "--fee", "200", "--days", "20", "--n-seeds", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        parsed = json.loads(result.stdout)
        self.assertEqual(parsed["fee"], 200)
        self.assertEqual(parsed["days"], 20)
        self.assertEqual(parsed["n_seeds"], 2)
        self.assertEqual([row["route"] for row in parsed["routes"]],
                         ["order-up-to sweep", "value iteration", "Q-learning"])
        for row in parsed["routes"]:
            self.assertTrue({"route", "runs", "regret_mean", "score_sd"}.issubset(row))
        self.assertEqual(len(result.stdout.splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
