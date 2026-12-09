"""Batched frozen-policy inference with separate, replayable Rust game states."""

import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .simulation import Simulator, adjudicate
from .storage import array_digest


class BatchedSimulator(Simulator):
    """Keep policy RNG independent by game and seat; never auto-reset finished games."""

    def __init__(self, config, batch_size: int, *, validated_provenance: dict | None = None):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        super().__init__(config, validated_provenance=validated_provenance)
        import jax
        import jax.numpy as jnp
        from polytopia_bot.gpu import ENGINE_REVISION
        from polytopia_bot.gpu.actions import Masks
        from polytopia_bot.rl import network
        from polytopia_bot.rl.actions import leaf_shapes
        from polytopia_bot.rl.cpu_engine import view_features, view_layout
        from polytopia_bot.ruleset import rules_json
        from polytopia_engine_rs import GameBatch

        self.batch_size = batch_size
        self.batch = GameBatch(
            config.board_size,
            batch_size,
            rules_json(),
            ENGINE_REVISION,
            config.round_cap,
            config.no_resign,
            config.max_actions,
            config.players,
            config.no_peace,
        )
        layout = view_layout(config.board_size, config.players)

        def choose(params, views, packed_masks, keys, seats):
            def one(view, masks, seat_keys, seat):
                next_key, sample_key = jax.random.split(seat_keys[seat - 1])
                seat_keys = seat_keys.at[seat - 1].set(next_key)
                features = view_features(view, layout, config.board_size)
                # Match the single-game adapter's per-seat random stream exactly.
                choice = network.sample(
                    params,
                    features,
                    masks,
                    jax.random.split(sample_key, 1)[0],
                    size=config.board_size,
                    deterministic=False,
                )[0]
                return choice, seat_keys

            # The upstream mask splitter uses NumPy and cannot run inside JIT.
            # Preserve its field order while splitting the single device buffer.
            fields, offset = [], 0
            for shape in leaf_shapes(config.board_size):
                width = int(np.prod(shape)) if shape else 1
                fields.append(
                    packed_masks[:, offset : offset + width].astype(bool).reshape((-1, *shape))
                )
                offset += width
            masks = Masks(*fields)
            return jax.vmap(one)(views, masks, keys, jnp.asarray(seats))

        self.choose = jax.jit(choose)

    def play_many(
        self,
        initials: list[dict],
        policy_seeds: list[tuple[int, int]],
        trace_paths: list[Path],
        *,
        timeout_seconds: float = 900,
    ) -> list[dict]:
        import jax

        count = len(initials)
        if not (0 < count <= self.batch_size and count == len(policy_seeds) == len(trace_paths)):
            raise ValueError("Supply matching states, seed pairs, and paths up to batch_size")
        # A partial last cohort is padded; padding never becomes a dataset game.
        padded = initials + [initials[0]] * (self.batch_size - count)
        state = {
            name: np.ascontiguousarray(np.concatenate([initial[name] for initial in padded]))
            for name in initials[0]
        }
        self.batch.import_(state)
        if array_digest(self.batch.export()) != array_digest(state):
            raise ValueError("Batched engine state did not survive export/import exactly")
        if (
            not np.all(state["fog"])
            or np.any(state["turn"] != 0)
            or np.any(state["reference_max_turns"] != self.config.round_cap)
        ):
            raise ValueError("Expected fresh fog boards with the configured round cap")
        seeds = policy_seeds + [policy_seeds[0]] * (self.batch_size - count)
        keys = jax.numpy.stack(
            [jax.numpy.stack([jax.random.key(seed) for seed in pair]) for pair in seeds]
        )
        digests = [hashlib.sha256() for _ in initials]
        actions = np.zeros(count, np.int64)
        finished = np.zeros(count, bool)
        elapsed = np.zeros(count)
        started = last_progress = time.monotonic()
        with ExitStack() as stack:
            traces = [stack.enter_context(path.open("x", encoding="utf-8", newline="\n")) for path in trace_paths]
            while not finished.all():
                scalars = self.batch.scalars()
                terminal = np.asarray(scalars["terminated"]) | np.asarray(scalars["truncated"])
                newly_finished = terminal[:count] & ~finished
                elapsed[newly_finished] = time.monotonic() - started
                finished |= terminal[:count]
                if finished.all():
                    break
                if np.any(actions[~finished] >= self.config.max_actions):
                    raise RuntimeError("Action safety limit reached; cohort is missing data")
                if time.monotonic() - started >= timeout_seconds:
                    raise TimeoutError("Wall-clock safety limit reached; cohort is missing data")
                choices, keys = self.choose(
                    self.params,
                    self.batch.observe(),
                    self.batch.legal_masks(),
                    keys,
                    scalars["current_player"],
                )
                move = [
                    np.ascontiguousarray(np.asarray(field), dtype=np.int32) for field in choices
                ]
                for lane in np.flatnonzero(~finished):
                    entry = {
                        "action": int(actions[lane]),
                        "seat": int(scalars["current_player"][lane]),
                        "round": int(scalars["turn"][lane]),
                        "choice": [int(field[lane]) for field in move],
                    }
                    line = json.dumps(entry, separators=(",", ":")) + "\n"
                    traces[lane].write(line)
                    digests[lane].update(line.encode())
                    actions[lane] += 1
                status = np.asarray(self.batch.step(*move))
                if np.any(status[:count][~finished]):
                    raise RuntimeError(f"Illegal batched action: engine statuses {status.tolist()}")
                if time.monotonic() - last_progress >= 30:
                    print(
                        f"  {int(actions.sum())} actions; {int(finished.sum())}/{count} finished",
                        flush=True,
                    )
                    last_progress = time.monotonic()
        # Rust returns 'finished' for inactive lanes and leaves them unchanged.
        final = self.batch.export()
        rewards = np.asarray(self.batch.terminal_rewards())
        results = []
        for lane, initial in enumerate(initials):
            single = {name: value[lane : lane + 1] for name, value in final.items()}
            result = adjudicate(single, self.config.round_cap)
            winner = result["winning_seat"]
            result.update(
                policy_seeds=list(policy_seeds[lane]),
                event_randomness=self.config.event_randomness,
                first_moving_seat=int(initial["current_player"][0]),
                rounds_completed=int(single["turn"][0]),
                actions=int(actions[lane]),
                terminated=bool(single["terminated"][0]),
                truncated=bool(single["truncated"][0]),
                raw_rewards=rewards[lane].tolist(),
                raw_scores=single["players.score"][0].tolist(),
                trace_sha256=digests[lane].hexdigest(),
                final_state_digest=array_digest(single),
                seconds=float(elapsed[lane]),
                winning_capital_tile=(
                    int(np.flatnonzero(initial["tiles.capital"][0] == winner)[0])
                    if winner is not None
                    else None
                ),
            )
            results.append(result)
        return results
