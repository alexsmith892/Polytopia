"""Play a fixed cohort from saved engine states using one batched policy call per tick."""

import time
from math import prod

import numpy as np

from .simulation import Simulator, adjudicate, make_engine
from .storage import array_digest, json_digest


class BatchSimulator(Simulator):
    def __init__(self, config, *, games: int, platform: str):
        super().__init__(config, games=games, platform=platform)
        import jax
        import jax.numpy as jnp
        from polytopia_bot.gpu.actions import Masks
        from polytopia_bot.rl.rust_engine import leaf_shapes

        expected = "gpu" if platform == "cuda" else "cpu"
        if jax.default_backend() != expected:
            raise RuntimeError(f"Requested {platform} but JAX selected {jax.default_backend()}")
        self.games = games
        shapes = leaf_shapes(config.board_size)
        offsets = [0]
        for shape in shapes:
            offsets.append(offsets[-1] + prod(shape))
        lanes = jnp.arange(games)

        @jax.jit
        def decide(params, views, packed_masks, streams, seats):
            bits = jnp.unpackbits(packed_masks, axis=-1, count=offsets[-1]).astype(bool)
            masks = Masks(
                *(
                    bits[:, start:stop].reshape((games, *shape))
                    for shape, start, stop in zip(shapes, offsets[:-1], offsets[1:], strict=True)
                )
            )
            pairs = jax.vmap(jax.random.split)(streams[lanes, seats])
            streams = streams.at[lanes, seats].set(pairs[:, 0])
            # Match the single-game sampler's per-seat key sequence.
            action_keys = jax.vmap(lambda key: jax.random.split(key, 1)[0])(pairs[:, 1])
            return self.act(params, self.encode(views), masks, action_keys), streams

        self.decide = decide
        self.seed_streams = jax.jit(jax.vmap(jax.vmap(jax.random.key)))

    def play_cohort(self, initials: list[dict], seeds: list[tuple[int, int]], timeout: float):
        """Yield each finished lane immediately so completed games survive a later failure."""
        count = len(initials)
        if not 0 < count <= self.games or len(seeds) != count:
            raise ValueError("Invalid cohort size or policy seeds")
        padding = self.games - count
        starts = initials + [initials[-1]] * padding
        state = {name: np.concatenate([start[name] for start in starts]) for name in starts[0]}
        self.engine.import_(state)
        if array_digest(self.engine.export()) != array_digest(state):
            raise ValueError("Engine states did not survive export/import exactly")
        if (
            not state["fog"].all()
            or state["turn"].any()
            or state["terminated"].any()
            or state["truncated"].any()
            or np.any(state["reference_max_turns"] != self.config.round_cap)
        ):
            raise ValueError(
                "Expected unfinished pre-action starts with the configured cap and fog"
            )

        streams = self.seed_streams(np.array(seeds + [seeds[-1]] * padding, dtype=np.uint32))
        active = np.arange(self.games) < count
        traces = [[] for _ in initials]
        started = time.monotonic()
        scalars = self.engine.scalars()
        while active.any():
            if time.monotonic() - started >= timeout:
                raise TimeoutError("Cohort exceeded its safety time limit")
            if any(len(traces[lane]) >= self.config.max_actions for lane in np.flatnonzero(active)):
                raise RuntimeError("Cohort exceeded its action safety limit")
            seats = scalars["current_player"]
            choice, streams = self.decide(
                self.params,
                self.engine.observe(),
                self.engine.legal_masks(packed=True),
                streams,
                np.clip(seats - 1, 0, 1),
            )
            moves = [np.asarray(field, dtype=np.int32, order="C") for field in choice]
            statuses = self.engine.step(*moves)
            rejected = np.flatnonzero(active & (statuses != 0))
            for lane in np.flatnonzero(active & (statuses == 0)):
                traces[lane].append(
                    [int(seats[lane]), int(scalars["turn"][lane]), *(int(m[lane]) for m in moves)]
                )
            scalars = self.engine.scalars()
            finished = np.flatnonzero(active & (scalars["terminated"] | scalars["truncated"]))
            if len(finished):
                final = self.engine.export()
                for lane in finished:
                    if statuses[lane]:
                        continue
                    single = {key: value[lane : lane + 1] for key, value in final.items()}
                    result = adjudicate(single, self.config.round_cap)
                    result.update(
                        actions=len(traces[lane]),
                        rounds_completed=int(single["turn"][0]),
                        final_state_digest=array_digest(single),
                        trace_sha256=json_digest(traces[lane]),
                        seconds=time.monotonic() - started,
                    )
                    active[lane] = False
                    yield int(lane), result, traces[lane]
            if len(rejected):
                lane = rejected[0]
                raise RuntimeError(
                    f"Lane {lane} rejected action with engine status {statuses[lane]}"
                )

    def verify_trace(self, initial, result, trace):
        """Replay actions on the engine without evaluating the checkpoint."""
        engine = make_engine(self.config, 1)
        engine.import_(initial)
        for seat, round_number, *move in trace:
            scalars = engine.scalars()
            if (seat, round_number) != (scalars["current_player"][0], scalars["turn"][0]):
                raise ValueError("Trace seat or round diverged")
            statuses = engine.step(*(np.array([value], np.int32) for value in move))
            if statuses[0]:
                raise ValueError("Trace contains a rejected action")
        final = engine.export()
        if (
            array_digest(final) != result["final_state_digest"]
            or adjudicate(final, self.config.round_cap)["outcome"] != result["outcome"]
        ):
            raise ValueError("Trace did not reproduce the recorded result")
