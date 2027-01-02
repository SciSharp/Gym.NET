# Creating custom environments

[Documentation index](../README.md) · [Getting started](getting_started.md)

A custom environment is a class deriving from `Env<TObs, TAct>`, the base every Gym.NET env shares. It follows
Gymnasium's `gymnasium.Env` contract, so Gym.NET's wrappers, vector envs, registry and checkers work on it unchanged.
The sample on this page compiles and passes `EnvChecker.CheckEnv` as shown.

## The contract

| Member | What it must do |
|---|---|
| Constructor | Set `ObservationSpace`, `ActionSpace`, `Metadata` (usually the class's `ClassMetadata`) and `RenderMode`. `make` passes its keyword arguments here by Python name: a parameter `renderMode` receives `render_mode`. |
| `ClassMetadata` | A `static new Metadata` property: the render modes the env supports (`render_modes`) and its frame rate (`render_fps`), as Gymnasium's class attribute `metadata`. `make` reads it before building the env. |
| `Reset(seed, options)` | Start with `SeedNpRandom(seed)`, which reseeds `NpRandom` when a seed is given and keeps the stream otherwise. Draw every random value from `NpRandom`. Return `ResetResult<TObs>(observation, info)`. |
| `Step(action)` | Advance one step and return `StepResult<TObs>(observation, reward, terminated, truncated, info)`. Leave time limits to `TimeLimit` (`maxEpisodeSteps` at registration), so `truncated` is usually `false` here. |
| `Render()` | Render in the mode fixed at construction: a frame (`RenderResult.Rgb`), text (`RenderResult.Ansi`), or `RenderResult.None`. In `human` mode, draw inside `Reset` and `Step` instead. |
| `Close()` / `Dispose(bool)` | Release what the env holds (windows, files) in `Close`, which may run more than once. `Dispose()` calls `Close()`, then releases the env's spaces; a wrapper also disposes the env it wraps. Because the env owns its spaces, give every env its own: assigning a space another env still owns throws (`space.DeepCopy()` makes an unowned copy). |

Return new arrays from `Reset` and `Step`: the caller owns them and may dispose them, and Gymnasium's checker refuses an
env that hands out the same buffer twice.

Keep an array past the call that built it only after detaching it from the caller's NumSharp scope. A caller may step
the env inside an `[NDScoped]` method (the way the guides release what an env returns), and that scope releases, when it
closes, every array built while it was open. So an array `Reset` or `Step` builds and stores in a field (a goal drawn at
reset, the last frame, running statistics) is released under the env unless it is detached where it is stored:
`_goal = np.array(drawn); NDScope.Detach(_goal);`. Arrays built in the constructor need nothing. Every built-in env,
wrapper and vector env does this (DR-96), and `NDScope.Detach` on an array no scope tracks does nothing.

## An example: a corridor

In a C# console project, install `Gym.NET.Environments` 1.0.1 and save the class in `CorridorEnv.cs`.
Put the registration and check below in `Program.cs`. In Python, run the class and the registration in the same session.

# [C#](#tab/csharp)

```csharp
using System;
using System.Collections.Generic;
using System.Numerics;
using Gym.Envs;
using Gym.Exceptions;
using Gym.Observations;
using Gym.Spaces;
using Gym.Utils;
using NumSharp;

/// <summary>
///     A corridor of <c>size</c> cells. The agent starts on a random cell and moves left (0) or right (1); reaching the
///     right end ends the episode with reward 1, every other step costs 0.01.
/// </summary>
[GymOptions]
public sealed partial class CorridorEnv : Env<NDArray, NDArray> {
    private readonly long _size;
    private long _position = -1;

    /// <summary>Builds the corridor; <c>make</c> passes its kwargs here by Python name (<c>size</c>, <c>render_mode</c>).</summary>
    public CorridorEnv(long size = 10, string? renderMode = null) {
        if (size < 2)
            throw new ArgumentOutOfRangeException(nameof(size), "The corridor needs at least two cells.");
        _size = size;
        ObservationSpace = new Discrete(size);   // the agent's cell
        ActionSpace = new Discrete(2);           // 0: left, 1: right
        Metadata = ClassMetadata;
        RenderMode = renderMode;
    }

    /// <summary>The render modes and frame rate, as Gymnasium's class attribute <c>metadata</c>.</summary>
    public static new Metadata ClassMetadata => new() {
        [Metadata.RenderModesKey] = new List<string> { "ansi" },
        [Metadata.RenderFpsKey] = 4L,
    };

    /// <inheritdoc />
    public override ResetResult<NDArray> Reset(BigInteger? seed = null, IReadOnlyDictionary<string, object?>? options = null) {
        SeedNpRandom(seed);   // Gymnasium's super().reset(seed=seed): a seed reseeds NpRandom, null keeps its stream
        using NDArray start = NpRandom.integers(0, _size - 1);
        _position = (long)start;
        return new ResetResult<NDArray>(NDArray.Scalar(_position), new Info());
    }

    /// <inheritdoc />
    public override StepResult<NDArray> Step(NDArray action) {
        if (_position < 0)
            throw new ResetNeeded("Call Reset before Step.");
        if (!ActionSpace.Contains(action))
            throw new ArgumentException($"{action} is not an action of {ActionSpace}.", nameof(action));
        _position = Math.Clamp(_position + ((long)action == 1 ? 1 : -1), 0, _size - 1);
        bool terminated = _position == _size - 1;
        double reward = terminated ? 1.0 : -0.01;
        return new StepResult<NDArray>(NDArray.Scalar(_position), reward, terminated, false, new Info());
    }

    /// <inheritdoc />
    public override RenderResult Render() {
        if (RenderMode != "ansi")
            return RenderResult.None;
        var cells = new char[_size];
        for (long i = 0; i < _size; i++)
            cells[i] = i == _position ? 'A' : i == _size - 1 ? 'G' : '.';
        return new RenderResult.Ansi(new string(cells));
    }
}
```

# [Python (Gymnasium)](#tab/python)

```python
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.error import ResetNeeded


class CorridorEnv(gym.Env):
    """A corridor of size cells. The agent starts on a random cell and moves left (0) or right (1); reaching the
    right end ends the episode with reward 1, every other step costs 0.01."""

    # The render modes and frame rate: the class attribute metadata.
    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(self, size=10, render_mode=None):
        if size < 2:
            raise ValueError("The corridor needs at least two cells.")
        self._size = size
        self._position = -1
        self.observation_space = spaces.Discrete(size)   # the agent's cell
        self.action_space = spaces.Discrete(2)           # 0: left, 1: right
        self.render_mode = render_mode

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)   # a seed reseeds self.np_random, None keeps its stream
        self._position = int(self.np_random.integers(0, self._size - 1))
        return np.int64(self._position), {}

    def step(self, action):
        if self._position < 0:
            raise ResetNeeded("Call reset before step.")
        if not self.action_space.contains(action):
            raise ValueError(f"{action} is not an action of {self.action_space}.")
        self._position = int(np.clip(self._position + (1 if action == 1 else -1), 0, self._size - 1))
        terminated = self._position == self._size - 1
        reward = 1.0 if terminated else -0.01
        return np.int64(self._position), reward, terminated, False, {}

    def render(self):
        if self.render_mode != "ansi":
            return None
        return "".join("A" if i == self._position else "G" if i == self._size - 1 else "."
                       for i in range(self._size))
```

---

Notes on the choices:

- **Types.** A `Discrete` space holds 0-d int64 arrays, so both types are `NDArray`. An env with a `Tuple` observation
  space uses `object?[]` (Python's tuple), one with a `Dict` space uses `Info`, and one with a `Text` space uses `string`.
- **Randomness.** Every draw comes from `NpRandom`, so a seeded reset repeats exactly. `NpRandom` is NumPy's generator
  (`Generator(PCG64(SeedSequence(seed)))`), which is what lets a Gym.NET env repeat a Gymnasium env's draws.
- **`[GymOptions]`** on a `partial` class asks Gym.NET's source generator (shipped in the Gym.NET package) for
  `CorridorEnvOptions`, a record with one property per constructor parameter, so
  `Gymnasium.Make("Corridor-v0", new CorridorEnvOptions { Size = 8, RenderMode = "ansi" })` is checked by the
  compiler.
- **Render modes.** `RenderMode` holds Gymnasium's string, so an env may list modes of its own in `render_modes`. The
  built-in envs also take the `RenderMode` enum through a second, hand-written constructor; an env of your own can add
  one the same way, the mode first and required, so `new CorridorEnv()` keeps meaning the constructor above:
  `public CorridorEnv(RenderMode renderMode, long size = 10) : this(size, RenderModes.Name(renderMode)) { }`. Inside an
  env class the simple name `RenderMode` is the inherited property: write `Gym.Envs.RenderMode.Ansi` there for the enum.
- **Errors.** Gymnasium's exception types are in `Gym.Exceptions` (`ResetNeeded`, `DependencyNotInstalled`, ...);
  Python's built-in ones (`ValueError`, `TypeError`, `KeyError`) come from NumSharp.

## Register it, make it, check it

# [C#](#tab/csharp)

```csharp
using Gym;
using Gym.Envs;
using Gym.Utils;

Gymnasium.Register("Corridor-v0", entryPoint: typeof(CorridorEnv), maxEpisodeSteps: 100);
using IEnv env = Gymnasium.Make("Corridor-v0", new { size = 8, render_mode = "ansi" });
EnvChecker.CheckEnv(env.Unwrapped);   // Gymnasium's check_env: spaces, seeding, determinism, render modes
```

# [Python (Gymnasium)](#tab/python)

```python
from gymnasium.utils.env_checker import check_env

gym.register("Corridor-v0", entry_point=CorridorEnv, max_episode_steps=100)
env = gym.make("Corridor-v0", size=8, render_mode="ansi")
check_env(env.unwrapped)   # spaces, seeding, determinism, render modes
```

---

- `Gymnasium.Register` takes Gymnasium's `register` arguments: `entryPoint` (the class, an `EnvCreator` delegate, or a
  `"Namespace:Class"` string), `maxEpisodeSteps` (adds `TimeLimit`), `rewardThreshold`, `kwargs` (default constructor
  arguments), `orderEnforce`, `disableEnvChecker`, `additionalWrappers` and `vectorEntryPoint` (a vectorized class for
  `MakeVec`). Ids follow Gymnasium's grammar, `[namespace/]name[-vN]`. To put several envs in one namespace, register
  them inside `using (EnvRegistry.Namespace("MyEnvs")) { ... }` (`Gym.Envs.Registration`): `"Grid-v0"` becomes
  `"MyEnvs/Grid-v0"`. The scope applies to the thread and async flow that opens it (DR-57), so plugins registering on
  other threads keep their own.
- `Gymnasium.Make` wraps the env as Gymnasium's `make` does: `PassiveEnvChecker` (it checks the first reset, step and
  render, and warns with Gymnasium's texts), `OrderEnforcing` (a step before the first reset raises `ResetNeeded`) and
  `TimeLimit`.
- Wrappers of your choice go in `Make`'s list, outside those, each closed over your env's types (DR-117):
  `Gymnasium.Make("Corridor-v0", wrappers: [new RecordEpisodeStatisticsOptions()])`. A wrapper class of your own marked
  `[GymOptions]` gets a record that does the same (`partial class ScaleReward<TObs, TAct>` gets `ScaleRewardOptions`, a
  `WrapperOptions`); without the attribute, `WrapperOptions.Of(typeof(ScaleReward<,>), new { scale = 10.0 })` names it.
  A wrapper that implements `IRecordConstructorArgs` is recorded in the env's spec, so `Make(env.Spec!)` builds it again.
- `EnvChecker.CheckEnv` runs Gymnasium's `check_env` and raises or warns with Gymnasium's messages: the spaces, the
  types and membership of what `Reset` and `Step` return, that the same seed gives the same observations and a new
  object each time, the render modes, and closing twice. Run it on the unwrapped env, as Gymnasium recommends.

The registry is shared by the process. Register your ids before calling `Make`. Gym.NET.Environments
registers its own from a module initializer, and its package compiles an initializer into your C# app (through a
`buildTransitive` .targets file) that runs it before `Main`; a module initializer inside a library alone would wait until
something first touched that library.

## Vector envs of a custom env

`Gymnasium.MakeVec("Corridor-v0", 8, vectorizationMode: "sync")` runs 8 copies of `make`'s stack in a `SyncVectorEnv`
with no further code: the batched spaces come from `VectorUtils.BatchSpace` of the env's spaces. For speed, derive a
class from `VectorEnv<TObs, TAct>` that steps every copy in one call (as `CartPoleVectorEnv` does) and register it as the
`vectorEntryPoint`.
