# Carnage-Lite (13.4M) Hyperparameters

Source of truth: [`src/TrainingSchedule.h`](src/TrainingSchedule.h) and [`src/main.cpp`](src/main.cpp)  
Current latest installed checkpoint: **`3,900,093,712`** (`v3445`, `Shadow-Necromancer`, **Phase 3**, `skill_ratings.1v1 = 473.74`)

## Network & Environment

| Setting | Value |
|---|---|
| Mode | `1v1` only (`teamSpirit = 0.0`) |
| Architecture | Separate policy & critic MLPs: `{2048, 2048, 1024}` (`~13.4M` total params) |
| Shared Head | None (`config.ppo.sharedHead = {}`) |
| Normalization / Activation | `LayerNorm = true`, `ReLU` |
| Optimizer | `ADAM` (policy & critic) |
| Precision | `useHalfPrecision = true` (FP16 AMP on CUDA GPU) |
| `tickSkip` / `actionDelay` | `8` / `7` |
| No-touch terminal condition | `10s` (`NoTouchCondition(10)`) |
| `standardizeReturns` | `true` |
| `randomSeed` | `123` |
| `policyTemperature` | `1.0` |
| `maskEntropy` | `true` |

## Shared PPO & Evaluation Settings

| Setting | Value |
|---|---|
| `epochs` | `2` |
| `miniBatchSize` | `25,000` |
| `clipRange` | `0.2` |
| `gaeLambda` | `0.95` |
| `zeroSumOpponentScale` | `0.8` (`concedeScale = -0.8`) |
| Checkpoint interval (`tsPerSave`) | `100,000,000` (keep latest `20`) |
| `maxOldVersions` | `32` |
| Skill eval interval | `25,000,000` (`100` arenas, `300s`, deterministic, `ratingInc = 16`, enabled P2+) |
| Reward metrics CSV interval | `5,000,000` |

## Phase Schedule (`1v1`, `P1 -> P4b`)

| Phase | Steps | Batch (`tsPerItr`) | LR (`policy = critic`) | Gamma | `gaeLambda` | Entropy Mode | `oldVersionChance` | `tsPerVersion` | State Setters |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| **P1 (`Touch`)** | `0 -> 100M` | `50,000` | `2.0e-4` | `0.990` | `0.95` | Fixed `0.010` | `0.00` | `100M` | `100%` Random |
| **P2 (`Score & Defend`)** | `100M -> 1B` | `75,000` | `1.5e-4` | `0.990` | `0.95` | Closed-loop (`0.60 -> 0.45`) | `0.00` | `100M` | `75%` Random / `12.5%` Aerial / `12.5%` Wall |
| **P3 (`Plat-Diamond Mechs`)** | `1B -> 11B` | `100,000` | `1.0e-4` | `0.993` | `0.95` | Closed-loop (`0.60 -> 0.45`) | `0.15` | `500M` | `50%` Random / `25%` Aerial / `25%` Wall |
| **P4 Transition (`Ramp`)** | `11B -> 12B` | `400,000` | `0.8e-4` | Linear `0.993 -> 0.999` | `0.97` | Closed-loop (`0.50`) | `0.15` | `500M` | `50%` Random / `50%` Kickoff |
| **P4a (`GCO + GoalSpeed`)** | `12B -> 22B` | `400,000` | `0.8e-4` | `0.999` | `0.97` | Closed-loop (`0.45`) | `0.15` | `500M` | `100%` Kickoff |
| **P4b (`GCO + GoalSpeed`)** | `22B -> 50B` | `800,000` | `0.8e-4` | `0.999` | `0.97` | Closed-loop (`0.45`) | `0.15` | `500M` | `100%` Kickoff |
| **P4c (`GCO + GoalSpeed`)** | `50B -> 65B` | `1,500,000` | `0.5e-4` | `0.999` | `0.97` | Closed-loop (`0.45`) | `0.15` | `500M` | `100%` Kickoff |
| **P4d (`GCO + GoalSpeed`)** | `65B+` (no cap) | `2,000,000` | `0.5e-4` | `0.999` | `0.97` | Closed-loop (`0.45`) | `0.15` | `500M` | `100%` Kickoff |

## Closed-Loop Entropy Controller (`P2` & `P3`)

Operates on **EMA-smoothed normalized policy entropy** (`[0, 1]`). Disabled in P1 (`entropyScale = 0.010`).

| Constant | Value | Role |
|---|---:|---|
| `kPhase1EntropyScale` | `0.010` | Fixed P1 entropy scale |
| `kEntropyTargetMax` | `0.60` | Starting target at phase start (and hard brake threshold) |
| `kEntropyTargetMin` | `0.45` | Ending target at phase end (linear decay `0.60 -> 0.45`) |
| `kEntropyScaleMin` | `0.001` | Lower clamp on `entropyScale` |
| `kEntropyScaleMax` | `0.15` | Upper clamp on `entropyScale` |
| `kEntropyScaleSeedOnClimb` | `0.035` | Minimum seed when entering P2 or P3 |
| `kEntropyControllerDeadband` | `0.005` | Ignore `|targetH - emaEntropy| <= 0.005` |
| `kEntropyControllerGain` | `0.20` | Proportional gain inside normal range |
| `kEntropyControllerOverCapGain` | `0.40` | 2x downward brake when `emaEntropy > 0.60` |
| `kEntropyControllerMaxDelta` | `0.004` | Max `entropyScale` change per update step |
| `kEntropyControllerEmaDecay` | `0.70` | EMA weight on previous entropy (`0.70 * prev + 0.30 * curr`) |

Update rule (`StepEntropyController`):
1. `targetH` linearly decays from `0.60` at `phase.startTimesteps` to `0.45` at `phase.endTimesteps`.
2. `emaEntropy = 0.70 * emaEntropy + 0.30 * measuredEntropy`.
3. `error = targetH - emaEntropy`; if `|error| > 0.005`:
   - `gain = 0.40` if `emaEntropy > 0.60`, else `0.20`
   - `delta = clamp(error * gain, -0.004, +0.004)`
   - `currentScale = clamp(currentScale + delta, 0.001, 0.15)`

## Reward Weights

All non-native rewards are wrapped in `ZeroSumReward(teamSpirit = 0.0, opponentScale = 0.8)`. Native `GoalAndConcede` and `AerialGoalBonus` use `concedeScale = -0.8`.

| Reward | P1 | P2 | P3 | P4 (`12B+`) |
|---|---:|---:|---:|---:|
| `AnyTouch` | `50.0` | — | — | — |
| `TouchCooldown` (64-tick, `1.0 / 0.01`) | — | `2.0` | — | — |
| `TouchCooldownStrength` (64-tick, `/ 130 kph`) | — | — | `12.0` | — |
| `TouchAccel` | — | `6.0` | `4.0` | — |
| `StrongTouch` | — | `4.0` | — | — |
| `SpeedTowardBall` | `5.0` | `1.0` | — | — |
| `FaceBall` | `1.0` | `0.25` | — | — |
| `InAir` | `0.15` | `0.15` | `0.05` | — |
| `BallToGoal` | — | `3.0` | — | — |
| `BoostPickup` | — | `2.5` | `2.5` | — |
| `SaveBoost` | — | — | `0.12` | — |
| `AirTouch` | — | `5.0` | `12.0` | — |
| `AerialChase` | — | — | `0.35` | — |
| `WaveDash` | — | — | `5.0` | — |
| `WallWaveDash` | — | — | `5.0` | — |
| `SpeedFlip` | — | — | `2.0` | — |
| `GoalSpeed` (`0–216 km/h`) | — | — | `10.0` | `8.0` (`20%`) |
| `DemoBump` | — | — | `5.0` | — |
| `GoalAndConcede` | — | `30.0` | `40.0` | `40.0` |
| `AerialGoalBonus` (`0.40 * Goal`) | — | — | `16.0` | — *(stripped in `11B->12B`)* |
