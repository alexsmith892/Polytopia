# Initial-map feature engineering

`src/polytopia_fairness/ml/features.py` reads the **pre-action** `observable.npz`
produced by the simulation pipeline. It does not read seeds, results, IDs, traces,
or the lossless restart state. It supports regular two-seat square maps and the
native field shapes, with or without a singleton game axis. The feature schema
is ordered and named by `SPATIAL_NAMES`, `SCALAR_NAMES` and `PLAYER_NAMES`.

## Use with the generalized CNN

The default `bardur-observable-v2` schema pairs 27 raw board planes with 17
engineered planes and 24 features per seat. The selected five-fold checkpoint
uses `bardur-observable-v3` with 47 board planes and 28 features per seat. Its
[input and architecture diagrams](../../../docs/fairness-model.md#engineered-inputs-for-the-selected-model)
show where the v3 expansion features enter the CNN. For inference, read the
schema from the checkpoint.

```python
import torch
from polytopia_fairness.ml import PolytopiaFairnessCNN
from polytopia_fairness.ml.data import encode_observable

checkpoint = torch.load("results/model.pt", map_location="cpu", weights_only=True)
board, players, mover = encode_observable(
    "runs/pilot-001/maps/<map-id>/observable.npz",
    checkpoint["report"]["game_config"]["board_size"],
    feature_schema=checkpoint["feature_schema"],
)
model = PolytopiaFairnessCNN(**checkpoint["model_config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
probabilities = model.predict_fairness(
    torch.from_numpy(board).unsqueeze(0),
    torch.from_numpy(players).unsqueeze(0),
    torch.tensor([[mover]]),
)
```

For custom experiments, `engineer_features` provides the engineered spatial
planes and player vector separately. Use `features.spatial` for an
engineered-spatial-only experiment. The `bardur-observable-v1` schema supplies
raw board planes and the first 15 player features for a raw baseline. Pair its
board with `features.player_features` to add just the engineered scalars.
The `movement_points=(1, 1)` override supports a movement-speed ablation.
Match the feature schema and rules used at training time when evaluating a
checkpoint.

## Spatial channels (17)

| Index | Name | Definition |
|---:|---|---|
| 0–1 | capital_1_steps, capital_2_steps | Geometric distance from each capital |
| 2 | nearest_village_steps | Geometric distance to nearest neutral village |
| 3 | nearest_ruin_steps | Geometric distance to nearest ruin |
| 4–5 | capital_1_turns, capital_2_turns | Minimum static movement turns from the capital, using its seat's starting unit and tech |
| 6–7 | seat_1_nearest_village_turns, seat_2_nearest_village_turns | Minimum movement turns from each tile to a neutral village, for each seat's movement profile |
| 8–9 | seat_1_nearest_ruin_turns, seat_2_nearest_ruin_turns | Same, but to a ruin |
| 10–11 | seat_1_reachable, seat_2_reachable | Ever reachable from the capital in the frozen land graph |
| 12–13 | seat_1_reachable_one_turn, seat_2_reachable_one_turn | Reachable in zero or one turn (includes capital) |
| 14 | capital_turn_difference | Seat 2 minus seat 1 travel turns; zero if either is unreachable |
| 15 | expansion_advantage | +1 closer to seat 1, -1 closer to seat 2, 0 tied or neither reachable; a reachable seat beats an unreachable one |
| 16 | valid_tile | All ones on the unpadded board |

Geometric distances count eight-neighbor steps (Chebyshev distance), regardless
of terrain. Movement distances instead count complete unit moves/turns. For each
seat, construct a directed graph of legal *static* one-turn destinations from
each passable tile, then use BFS on the graph for distances from a capital and
multi-source BFS on its reverse for distances to villages and ruins. Forest and
mountain stops are thus accounted for even with movement >1. This is not a
weighted distance divided by unit speed, which would incorrectly carry unused
movement through rough terrain. Water and mountains without Climbing are
impassable. Road-to-road steps cost half a movement point on neutral/friendly
roads; city/village tiles count as roads, consistent with the pinned engine.
Roads already present are modeled; roads that could be built later are not.

## Player vector (24)

The first 15 match `model.PLAYER_FEATURES`: 11 technology flags, stars/10,
capital level/5, population/10 and income/10. The native technology indices are
explicitly mapped, rather than assuming the first 11 engine slots are valid.
Income is the initial capital's production plus its capital bonus (adjusted for
negative progress); this is valid for ordinary starts without other income sources.

The nine additional scalar features are:

| Index | Definition |
|---:|---|
| 15 | Minimum travel turns to any reachable neutral village |
| 16 | Mean travel turns to reachable neutral villages (unreachable omitted) |
| 17 | Neutral villages within 3 travel turns |
| 18 | Neutral villages within 5 travel turns |
| 19 | Neutral villages strictly closer to this seat than the other (ties excluded) |
| 20 | Fraction of all land tiles reachable from this capital |
| 21 | Number of owned capital-territory resource tiles with a currently unlocked, individually affordable population action (does not mean all can be afforded at once) |
| 22 | Minimum stars needed for the next capital upgrade using direct population actions with starting technologies; may exceed current stars |
| 23 | Geometric distance between the two capitals (shared scalar) |

Direct upgrade cost uses a multiple-choice knapsack-style dynamic program:
choose at most one action per owned empty tile, minimizing cost for sufficient
population. It includes hunting, fruit and fish harvests, farms, mines, ports
and lumber huts when unlocked. It excludes tech research, rewards, lighthouses,
road-network population, chained building synergies and future income. It is a
restricted upgrade-cost estimate, not an optimal economic planner. Capital
upgrade population uses the engine's `cities.level + 1 - cities.progress`.

## Expansion features in v3

In `bardur-observable-v3`, each neutral village has two additional population
potential planes. For each seat, they sum the population from unlocked direct
resource actions on adjacent neutral tiles without structures, before star
costs. These planes are zero away from villages and use a scale of 10. A binary
contested-village plane marks villages both seats can reach within one turn of
each other. The four appended seat scalars count villages within five turns
with a lead of at least two turns and villages within five turns that are
contested, then give the travel turns to the nearest village with at least two
population potential and the best population potential within five turns.
The travel distance uses the usual missing sentinel and distance scale. The
counts and population potential are divided by 10.

## Opening features in v4

`bardur-observable-v4` keeps all v3 features and adds two planes and nine scalars
per seat, for a total of 49 planes and 37 features per seat. The new planes show
each seat's estimated completion turn at every village or ruin. Other tiles
and unreachable objectives have value `-1`.

| Added player feature | Definition |
| --- | --- |
| First village capture and ruin exploration | Minimum completion turn for each kind of objective |
| Two villages, village and ruin, and two ruins | Minimum completion turn for each pair type, using one land unit and allowing either order |
| Two objectives before the opponent | Fastest two-objective route that finishes each objective before the opponent could complete it by going there directly. The first mover wins equal-turn ties. |
| First capital upgrade wait | Additional income turns needed to afford the direct upgrade cost, using starting stars and constant initial income |
| Opposing capital travel | Static land travel turns from the player's capital to the opposing capital |
| Opposing capital bottleneck tiles | Number of internal tiles whose removal disconnects the capitals under that seat's land passability rules |

An objective costs one action turn after arrival in these estimates. Routes use
the starting movement graph throughout, with no combat, reinforcements, fog,
naval routes, or changes from collecting a ruin reward. Upgrade timing counts
income waits and assumes the available population actions can be taken once
affordable. A missing route, inaccessible opposing capital, or impossible
upgrade uses `-1`. All new values use the same board-side-minus-one scaling as
the other turn and distance features. The feature cache stores the full v4
encoding under `data/feature-cache/bardur-observable-v4/`.

## Multinomial features in v5

`bardur-observable-v5` keeps v4's 49 board planes and extends each seat vector
from 37 to 68 features. It uses the multinomial baseline's layout metrics on
the terrain, structures, resources, and capitals in the observable snapshot.

- Weighted territory score, tile, village, ruin and resource-population shares,
  and mean weighted path cost to village tiles. The baseline's path costs
  include water penalties and split tied tiles evenly.
- Distance-decayed village value and ruin access, nearest geometric village and
  ruin distances, and village and ruin counts within fixed radii.
- Starting resource population potential, nearby resource and terrain counts,
  counts for individual resource types, and connected starting land.
- Opponent proximity and each seat's village access multiplied by that
  proximity. Subtracting the two raw products recovers the multinomial
  interaction. Capital separation is already in the v4 inputs.

The counts, path costs, and other nonnegative metrics use `log1p` scaling.
Opponent proximity is already bounded and enters directly. `scalars_raw`
retains the original values. V5 uses its own cache directory.

## Missing values and normalization

* Distances and upgrade cost that do not exist are `-1`, not infinity or zero.
* No reachable village: nearest/mean = -1, village counts = 0.
* Distances (including scalar travel distances and signed finite difference)
  are divided by board side minus one. Long winding paths may exceed 1.
* Village/resource counts and upgrade cost are divided by 10; reachable fraction,
  binary flags, and expansion advantage are unchanged. These are fixed proposed
  normalizers, not fitted statistics or upper bounds.
* `spatial_raw` and `scalars_raw` preserve natural units and the missing sentinel.
* Use reachability masks with distance planes to disambiguate missing values.

## Scope and validity

Movement is a static organizer-visible **potential** for a regular land unit,
not the simulator's actual legal move set or a prediction of capture timing.
It ignores fog, exploration, unit occupancy, zones of control, combat, naval
travel, future roads, tech purchases, additional units and diplomacy. A rider
can cover two field steps per turn; entering forest off-road ends the move;
mountains require Climbing and end a move. Existing ports and bridges and
unsupported starting units/terrain are rejected rather than silently modeled
incorrectly. The code requires one owned city and one starting unit on each
seat's capital. `observable.npz` is produced before actions; turn zero alone
cannot prove that an arbitrary user-supplied state is pristine.

IDs and relevant formulas were checked against the pinned upstream source at
`03b8dd2680e2fbff716e1a14d9857e951b87f0ea` (`geom.rs`, `kernels.rs`,
`economy.rs`, `structures.rs`, `mapgen.rs`, `lib.rs`, and `gpu/rules.json`).
The current simulator generates Bardur mirrors; other tribe compatibility
requires validated initial states under matching rules. Synthetic fixtures test
behavior, not complete engine parity. Training and file-based inference share a
persistent feature cache keyed by snapshot checksum and feature schema. Training
splits by layout family after loading features.

Run tests:

```sh
uv run --locked --with torch pytest -q tests/test_engineered_features.py
```
