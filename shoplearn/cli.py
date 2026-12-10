from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import (
    InventoryEnv,
    ShopParams,
    compare_strategies,
    greedy_policy,
    legal_mask,
    run_value_iteration,
    score_policy,
)
from .learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95
FORMAT_VERSION = 1
DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


class CliError(Exception):
    """An expected, user-correctable command or checkpoint error."""


class ShortErrorParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise CliError(message)


def _integer(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    return value


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a number") from exc
    if math.isnan(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def _half_life(text: str) -> float:
    if text.strip().lower() in {"inf", "+inf", "infinity", "+infinity"}:
        return math.inf
    return _positive_float(text)


def _bounded_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a number") from exc
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("must be finite")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = ShortErrorParser(prog="python -m shoplearn", description="Train and evaluate an inventory learner")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=ShortErrorParser)

    train = commands.add_parser("train", help="train or resume a Q-learning checkpoint")
    train.add_argument("--fee", required=True, type=_integer)
    train.add_argument("--days", required=True, type=_integer)
    train.add_argument("--seed", required=True, type=_integer)
    train.add_argument("--out", required=True)
    train.add_argument("--resume")
    train.add_argument("--alpha", type=_bounded_float, default=None)
    train.add_argument("--half-life", type=_half_life, default=None)
    train.add_argument("--epsilon", type=_bounded_float, default=None)

    evaluate = commands.add_parser("evaluate", help="evaluate a saved Q table")
    evaluate.add_argument("file")

    compare = commands.add_parser("compare", help="compare the three Lab 07 strategies")
    compare.add_argument("--fee", required=True, type=_integer)
    compare.add_argument("--days", required=True, type=_integer)
    compare.add_argument("--n-seeds", required=True, type=_integer)
    return parser


def _check_settings(fee: int, days: int, seed: int, alpha: float,
                    half_life: float, epsilon: float) -> None:
    if fee < 0:
        raise CliError("--fee must be an integer >= 0")
    if days < 1:
        raise CliError("--days must be an integer >= 1")
    if seed < 0:
        raise CliError("--seed must be an integer >= 0")
    if not math.isfinite(alpha) or not 0 < alpha <= 1:
        raise CliError("--alpha must be in (0, 1]")
    if math.isnan(half_life) or half_life <= 0:
        raise CliError("--half-life must be > 0 or inf")
    if not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise CliError("--epsilon must be in [0, 1]")


def _half_life_json(value: float) -> float | str:
    return "inf" if math.isinf(value) else value


def _parse_half_life(value: Any) -> float:
    if value == "inf":
        return math.inf
    result = float(value)
    if math.isnan(result) or result <= 0:
        raise ValueError("invalid saved half-life")
    return result


def _same_float(left: float, right: float) -> bool:
    return left == right or (math.isinf(left) and math.isinf(right))


def _checkpoint(q: np.ndarray, visits: np.ndarray, env: InventoryEnv, state: int,
                agent_rng: np.random.Generator, *, fee: int, seed: int, days_trained: int,
                alpha: float, half_life: float, epsilon: float) -> dict[str, Any]:
    mask = legal_mask(env.params)
    q_data: list[list[float | None]] = []
    for row in range(q.shape[0]):
        q_data.append([float(q[row, col]) if mask[row, col] else None
                       for col in range(q.shape[1])])
    return {
        "format_version": FORMAT_VERSION,
        "fee": fee,
        "seed": seed,
        "gamma": GAMMA,
        "days_trained": days_trained,
        "alpha": alpha,
        "half_life": _half_life_json(half_life),
        "epsilon": epsilon,
        "q": q_data,
        "visits": visits.astype(int).tolist(),
        "state": int(state),
        "environment": env.get_state(),
        "agent_rng": agent_rng.bit_generator.state,
    }


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _load_checkpoint(path: str) -> dict[str, Any]:
    try:
        raw = Path(path).read_text(encoding="utf-8")
        data = json.loads(raw, parse_constant=_reject_json_constant)
        if (not isinstance(data, dict) or isinstance(data.get("format_version"), bool)
                or data.get("format_version") != FORMAT_VERSION):
            raise ValueError("unsupported checkpoint format")
        for key in ("fee", "seed", "days_trained"):
            if isinstance(data.get(key), bool) or not isinstance(data.get(key), int):
                raise ValueError(f"invalid {key}")
        if data["fee"] < 0 or data["seed"] < 0 or data["days_trained"] < 0:
            raise ValueError("negative checkpoint setting")
        if data.get("gamma") != GAMMA:
            raise ValueError("unsupported discount factor")
        if isinstance(data.get("alpha"), bool) or isinstance(data.get("epsilon"), bool):
            raise ValueError("invalid learning setting")
        alpha = float(data["alpha"])
        epsilon = float(data["epsilon"])
        half_life = _parse_half_life(data["half_life"])
        _check_settings(data["fee"], max(1, data["days_trained"]), data["seed"],
                        alpha, half_life, epsilon)

        params = ShopParams(order_fixed_cost=data["fee"])
        mask = legal_mask(params)
        q = np.full(mask.shape, -np.inf, dtype=float)
        rows = data["q"]
        if not isinstance(rows, list) or len(rows) != params.n_states:
            raise ValueError("invalid Q table shape")
        for state_index, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != params.n_actions:
                raise ValueError("invalid Q table shape")
            for action, value in enumerate(row):
                if mask[state_index, action]:
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                        raise ValueError("invalid Q table value")
                    q[state_index, action] = float(value)
                elif value is not None:
                    raise ValueError("invalid illegal-action entry")

        visits_raw = data["visits"]
        if not isinstance(visits_raw, list) or len(visits_raw) != params.n_states:
            raise ValueError("invalid visit table shape")
        visits = np.asarray(visits_raw)
        if (visits.shape != mask.shape or visits.dtype.kind not in "iu"
                or (visits < 0).any() or (visits[~mask] != 0).any()):
            raise ValueError("invalid visit counts")
        if int(visits.sum()) != data["days_trained"]:
            raise ValueError("visit counts do not match training days")

        state = data["state"]
        if isinstance(state, bool) or not isinstance(state, int) or not 0 <= state < params.n_states:
            raise ValueError("invalid current state")
        env = InventoryEnv(params)
        env.set_state(data["environment"])
        env_state = env.get_state()
        if (env_state["stock"] != state or env_state["rng"] is None
                or env_state["day"] != data["days_trained"] % params.horizon):
            raise ValueError("environment state does not match checkpoint")
        agent_rng = np.random.default_rng(0)
        agent_rng.bit_generator.state = data["agent_rng"]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError,
            ValueError, OverflowError, AttributeError) as exc:
        raise CliError(f"cannot read checkpoint '{path}': {exc}") from None

    return {
        "data": data, "params": params, "q": q, "visits": visits.astype(np.int64),
        "env": env, "state": state, "agent_rng": agent_rng,
        "alpha": alpha, "half_life": half_life, "epsilon": epsilon,
    }


def _atomic_write(path: str, payload: dict[str, Any]) -> None:
    destination = Path(path)
    temporary: str | None = None
    try:
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=destination.parent,
                                         prefix=f".{destination.name}.", suffix=".tmp",
                                         delete=False) as handle:
            temporary = handle.name
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except (OSError, TypeError, ValueError) as exc:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass
        raise CliError(f"cannot write checkpoint '{path}': {exc}") from None


def _train(args: argparse.Namespace) -> None:
    # Validate supplied values before reading a resume file or creating any output.
    _check_settings(args.fee, args.days, args.seed,
                    args.alpha if args.alpha is not None else DEFAULT_ALPHA,
                    args.half_life if args.half_life is not None else DEFAULT_HALF_LIFE,
                    args.epsilon if args.epsilon is not None else DEFAULT_EPSILON)

    if args.resume:
        saved = _load_checkpoint(args.resume)
        data = saved["data"]
        if args.fee != data["fee"]:
            raise CliError("--fee does not match checkpoint")
        if args.seed != data["seed"]:
            raise CliError("--seed does not match checkpoint")
        for flag, supplied, saved_value in (
            ("--alpha", args.alpha, saved["alpha"]),
            ("--half-life", args.half_life, saved["half_life"]),
            ("--epsilon", args.epsilon, saved["epsilon"]),
        ):
            if supplied is not None and not _same_float(supplied, saved_value):
                raise CliError(f"{flag} does not match checkpoint")
        alpha, half_life, epsilon = saved["alpha"], saved["half_life"], saved["epsilon"]
        q, visits, env = saved["q"], saved["visits"], saved["env"]
        state, agent_rng = saved["state"], saved["agent_rng"]
        days_trained = data["days_trained"]
    else:
        alpha = args.alpha if args.alpha is not None else DEFAULT_ALPHA
        half_life = args.half_life if args.half_life is not None else DEFAULT_HALF_LIFE
        epsilon = args.epsilon if args.epsilon is not None else DEFAULT_EPSILON
        _check_settings(args.fee, args.days, args.seed, alpha, half_life, epsilon)
        params = ShopParams(order_fixed_cost=args.fee)
        mask = legal_mask(params)
        q = np.zeros(mask.shape, dtype=float)
        q[~mask] = -np.inf
        visits = np.zeros(mask.shape, dtype=np.int64)
        env_seed, agent_seed = np.random.SeedSequence(args.seed).spawn(2)
        env = InventoryEnv(params)
        state, _ = env.reset(seed=env_seed)
        agent_rng = np.random.default_rng(agent_seed)
        days_trained = 0

    params = env.params
    mask = legal_mask(params)
    for _ in range(args.days):
        action = epsilon_greedy(q, state, epsilon, mask, agent_rng)
        next_state, reward, terminated, truncated, _ = env.step(action)
        alpha_now = alpha / (1.0 + visits[state, action] / half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, alpha_now, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()

    payload = _checkpoint(q, visits, env, state, agent_rng, fee=args.fee, seed=args.seed,
                          days_trained=days_trained + args.days, alpha=alpha,
                          half_life=half_life, epsilon=epsilon)
    _atomic_write(args.out, payload)


def _evaluate(path: str) -> dict[str, Any]:
    saved = _load_checkpoint(path)
    data, params, q = saved["data"], saved["params"], saved["q"]
    mask = legal_mask(params)
    policy = greedy_policy(q, mask)
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    digest = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    return {
        "days_trained": data["days_trained"],
        "fee": data["fee"],
        "seed": data["seed"],
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": policy.probs.argmax(axis=1).astype(int).tolist(),
        "q_sha256": digest,
    }


def _compare(args: argparse.Namespace) -> dict[str, Any]:
    if args.fee < 0:
        raise CliError("--fee must be an integer >= 0")
    if args.days < 1:
        raise CliError("--days must be an integer >= 1")
    if args.n_seeds < 2:
        raise CliError("--n-seeds must be an integer >= 2")
    result = compare_strategies(
        ShopParams(order_fixed_cost=args.fee), GAMMA,
        backup=bellman_backup, choose_action=epsilon_greedy, update=q_update,
        q_steps=args.days, seeds=tuple(range(args.n_seeds)),
    )
    return {"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
            "optimum": result.optimum, "routes": result.rows()}


def main(argv: list[str] | None = None) -> int:
    try:
        args = _build_parser().parse_args(argv)
        if args.command == "train":
            _train(args)
            return 0
        if args.command == "evaluate":
            result = _evaluate(args.file)
        else:
            result = _compare(args)
        print(json.dumps(result, separators=(",", ":"), allow_nan=False))
        return 0
    except CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, AssertionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
