# Getting started

[Documentation index](../README.md)

Gym.NET's API is Gymnasium's, spelled in C#: `gymnasium.make("CartPole-v1")` is `Gymnasium.Make("CartPole-v1")`,
`env.reset(seed=42)` is `env.Reset(seed: 42)`. The [parity tests](../architecture.md#how-parity-is-tested)
compare seeded runs with Gymnasium 1.4.0 on the reference platform. You can also use a built-in constant such as
`Gymnasium.Make(Gymnasium.Envs.CartPoleV1)` (DR-88).

## Install

Create a console project with the .NET 8, 10 or 11 SDK. In the project folder, install the environment package.
It includes the core API as a dependency.

```sh
dotnet add package Gym.NET.Environments --version 1.0.1
```

For the Avalonia window example, also install `Gym.NET.Rendering.Avalonia` 1.0.1. The Windows Forms alternative
uses `Gym.NET.Rendering.WinForm` and a Windows target such as `net10.0-windows`. For the Python examples here,
install `gymnasium[classic-control]==1.4.0`.

Gym.NET.Environments registers its environment ids before your `Main` runs (a C# module initializer the package adds to your
project), so `Gymnasium.Make` works with no set-up call. F# and Visual Basic projects call
`Gym.Environments.GymEnvironments.Register()` once instead.

Gym.NET needs the JIT: NumSharp compiles its array kernels at run time, so Native AOT and trimmed publishing are not
supported. A .NET 10 file-based app (`dotnet run app.cs`) publishes AOT by default, and its first env throws
`PlatformNotSupportedException` until the app opts out with `#:property PublishAot=false`.

## Make an env and run an episode

# [C#](#tab/csharp)

```csharp
using System;
using Gym;
using Gym.Envs;
using NumSharp;

// make builds the registered env inside Gymnasium's wrappers: TimeLimit(500), OrderEnforcing, PassiveEnvChecker.
using Env<NDArray, NDArray> env = Gymnasium.Make<NDArray, NDArray>("CartPole-v1");
env.ActionSpace.Seed(42);
(NDArray observation, Info info) = env.Reset(seed: 42);
double episodeReturn = 0;
while (true) {
    using NDArray action = env.ActionSpace.Sample();   // 0 (push left) or 1 (push right)
    observation.Dispose();                            // the arrays an env returns belong to the caller
    (observation, double reward, bool terminated, bool truncated, info)
        = env.Step(action);
    episodeReturn += reward;
    if (terminated || truncated)
        break;
}

observation.Dispose();
Console.WriteLine($"Episode return: {episodeReturn}");   // Episode return: 30
```

# [Python (Gymnasium)](#tab/python)

```python
import gymnasium as gym

# make builds the registered env inside its wrappers: TimeLimit(500), OrderEnforcing, PassiveEnvChecker.
env = gym.make("CartPole-v1")
env.action_space.seed(42)
observation, info = env.reset(seed=42)
episode_return = 0.0
while True:
    action = env.action_space.sample()   # 0 (push left) or 1 (push right)
    observation, reward, terminated, truncated, info = env.step(action)
    episode_return += reward
    if terminated or truncated:
        break

print(f"Episode return: {episode_return}")   # Episode return: 30.0
```

---

Use the later snippets individually with the imports above. The C# snippets also use `System.Collections.Generic`,
`Gym.Envs.Registration`, `Gym.Observations`, `Gym.Spaces`, `Gym.Wrappers`, `Gym.Vector` and
`Gym.Environments.Envs.Classic`. The window example adds `Gym.Rendering.Avalonia`.

- `Reset(seed, options)` returns a `ResetResult<TObs>`, `(Observation, Info)`.
- `Step(action)` returns a `StepResult<TObs>`, `(Observation, Reward, Terminated, Truncated, Info)`. `Terminated`
  means the task reached a terminal state (the pole fell); `Truncated` means something outside the task cut the
  episode short (`TimeLimit`'s step limit). Reset when either is set.
- Rewards are `double` everywhere, also where Gymnasium returns an `int` or a float32.
- `Info` is a Python dict: insertion-ordered, keyed by strings, printed as Python prints it. `info.Get<double>("x")`
  reads a value as a .NET type (a NumPy scalar arrives as a 0-d array, which a plain cast refuses), `info.PyEquals(other)`
  is Python's `==`, and `==` compares references, as for any .NET collection.
- The built-in envs that send info keys have a typed record of their info, in their env class's namespace
  (`Gym.Environments.Envs.MuJoCo` for HalfCheetah): `HalfCheetahInfoV5 info = step.Info;` then `info.XPosition` (a
  `double`), `info.XVelocity` (a `double?`, `null` on a reset's info, which lacks it); the record keeps the dict's own
  values behind its indexer, `info["reward_ctrl"]`. CartPole and the other envs whose info is always `{}` have none.

### Releasing what an env returns

The arrays an env returns belong to the caller, and they hold native memory. The way to release them is NumSharp's
`[NDScoped]`: every array a scoped method builds, or receives from an env, and does not return is released when the
method returns. NumSharp.Build, a build-time package, weaves the attribute into your assembly:

```xml
<PackageReference Include="NumSharp.Build" Version="0.81.0" PrivateAssets="all" />
```

# [C#](#tab/csharp)

```csharp
using Env<NDArray, NDArray> env = Gymnasium.Make<NDArray, NDArray>("CartPole-v1");   // built outside the scoped method
for (int episode = 0; episode < 3; episode++)
    Console.WriteLine(RunEpisode(env, seed: episode));

[NDScoped]   // every array this call builds and does not return is released when it returns
static double RunEpisode(Env<NDArray, NDArray> env, int seed) {
    using ResetResult<NDArray> reset = env.Reset(seed: seed);
    double episodeReturn = 0;
    while (true) {
        (_, double reward, bool terminated, bool truncated, _)
            = env.Step(env.ActionSpace.Sample());
        episodeReturn += reward;
        if (terminated || truncated)
            return episodeReturn;
    }
}
```

# [Python (Gymnasium)](#tab/python)

```python
# NumPy's arrays are garbage-collected: nothing to release, so no scope.
def run_episode(env, seed):
    env.reset(seed=seed)
    episode_return = 0.0
    while True:
        _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        episode_return += reward
        if terminated or truncated:
            return episode_return


env = gym.make("CartPole-v1")
for episode in range(3):
    print(run_episode(env, seed=episode))
```

---

Two rules come with it:

- Build envs and spaces outside the scoped method, or dispose them inside it. An env built inside the scope and kept
  after it would find its arrays released when the scope closes; NumSharp.Build refuses an `[NDScoped]` method that
  returns one (NDW003), but cannot see one stored in a field.
- Scope an episode, not a training run: a scope releases when its method returns, so a scoped method running a million
  steps holds every step's arrays until it ends. An `async` method takes `[NDScopedAsync]`.

Every built-in env, wrapper and vector env keeps working when you step it inside a scope: what they keep from one step
to the next is detached from your scope (DR-96).

`using` is the alternative, one result at a time. Both results are `IDisposable`: disposing one releases its observation
and the arrays in its info:

# [C#](#tab/csharp)

```csharp
using Env<NDArray, NDArray> env = Gymnasium.Make<NDArray, NDArray>("CartPole-v1");
using ResetResult<NDArray> reset = env.Reset(seed: 0);
using NDArray action = env.ActionSpace.Sample();
using StepResult<NDArray> step = env.Step(action);
Console.WriteLine($"{step.Observation.Shape} {step.Reward}");   // (4) 1
```

# [Python (Gymnasium)](#tab/python)

```python
env = gym.make("CartPole-v1")
reset = env.reset(seed=0)   # (observation, info), released by the garbage collector
action = env.action_space.sample()
step = env.step(action)     # (observation, reward, terminated, truncated, info)
print(step[0].shape, step[1])   # (4,) 1.0
```

---

A copy of a result shares its arrays: dispose one of them, after the last use, and `.copy()` an observation you keep
longer. The vector results (`VectorStepResult`, `VectorResetResult`) work the same way, and so does `[NDScoped]`.

### Typed and untyped

`Gymnasium.Make<TObs, TAct>` returns an `Env<TObs, TAct>` and raises `TypeError` when the env has other types.
`Gymnasium.Make` returns an `IEnv`, whose observations are `object`s and whose `Step(object)` converts the action:

# [C#](#tab/csharp)

```csharp
using IEnv env = Gymnasium.Make("CartPole-v1");           // untyped: observations are objects
(object? observation, Info info) = env.Reset(seed: 0);
StepResult<object?> step = env.Step(1);                   // the env converts the action (here to a 0-d int64 array)
Console.WriteLine($"{observation} {step.Reward}");
(observation as IDisposable)?.Dispose();
(step.Observation as IDisposable)?.Dispose();
```

# [Python (Gymnasium)](#tab/python)

```python
env = gym.make("CartPole-v1")              # Python has one kind: every env is untyped
observation, info = env.reset(seed=0)
step = env.step(1)                         # (observation, reward, terminated, truncated, info)
print(observation, step[1])
```

---

| Ids | Env | Observation | Action |
|---|---|---|---|
| CartPole-v0, CartPole-v1 | `CartPoleEnv` | `NDArray` float32 `(4,)` | `NDArray` 0-d int64, `Discrete(2)` |
| MountainCar-v0 | `MountainCarEnv` | `NDArray` float32 `(2,)` | `NDArray` 0-d int64, `Discrete(3)` |
| MountainCarContinuous-v0 | `MountainCarEnv(continuous: true)` | `NDArray` float32 `(2,)` | `NDArray` float32 `(1,)`, `Box(-1, 1)` |
| Pendulum-v1 | `PendulumEnv` | `NDArray` float32 `(3,)` | `NDArray` float32 `(1,)`, `Box(-2, 2)` |
| Acrobot-v1 | `AcrobotEnv` | `NDArray` float32 `(6,)` | `NDArray` 0-d int64, `Discrete(3)` |
| phys2d/CartPole-v0, phys2d/CartPole-v1 | `CartPoleJaxEnv` (over `CartPoleFunctional`); `MakeVec` builds `CartPoleJaxVectorEnv` | `NDArray` float32 `(4,)` | `NDArray` 0-d int64, `Discrete(2)` |
| phys2d/Pendulum-v0 | `PendulumJaxEnv` (over `PendulumFunctional`); `MakeVec` builds `PendulumJaxVectorEnv` | `NDArray` float32 `(3,)` | `NDArray` float32 `(1,)`, `Box(-2, 2)` |
| LunarLander-v3, LunarLanderContinuous-v3 | `LunarLanderEnv` | `NDArray` float32 `(8,)` | `Discrete(4)` or float32 `(2,)` |
| BipedalWalker-v3, BipedalWalkerHardcore-v3 | `BipedalWalkerEnv` | `NDArray` float32 `(24,)` | `NDArray` float32 `(4,)` |
| CarRacing-v3 | `CarRacingEnv` | `NDArray` uint8 `(96, 96, 3)` | `NDArray` float32 `(3,)` by default, `Discrete(5)` with `continuous: false` |
| FrozenLake-v1, FrozenLake8x8-v1 | `FrozenLakeEnv` | `NDArray` 0-d int64 (the cell) | `NDArray` 0-d int64, `Discrete(4)` |
| CliffWalking-v1, CliffWalkingSlippery-v1 | `CliffWalkingEnv` | `NDArray` 0-d int64 | `NDArray` 0-d int64, `Discrete(4)` |
| Taxi-v4 | `TaxiEnv` | `NDArray` 0-d int64 (the encoded state) | `NDArray` 0-d int64, `Discrete(6)` |
| Blackjack-v1 | `BlackjackEnv` | `object?[]`, Python's tuple `(player sum, dealer card, usable ace)`; `BlackjackObservation` reads it by name | `NDArray` 0-d int64, `Discrete(2)` |
| tabular/Blackjack-v0 | `BlackJackJaxEnv` (over `BlackjackFunctional`) | `NDArray` int32 `(3,)`: player sum, dealer card, usable ace | `NDArray` 0-d int64, `Discrete(2)` |
| tabular/CliffWalking-v0 | `CliffWalkingJaxEnv` (over `CliffWalkingFunctional`) | `NDArray` int32 `(1,)` (the cell) | `NDArray` int32 `(1,)`, `Box(0, 3, (1,), int32)` |

The [MuJoCo manuals](../environments/index.md) cover eleven tasks. Their observations are float64 arrays and their
actions are float32 arrays. Check the version before choosing a shape. For example, [Ant](../environments/mujoco/ant.md)
returns 105 values by default in v5 and 27 in v4. [Pusher-v4](../environments/mujoco/pusher.md#v4) raises `ImportError`
on MuJoCo 4.0.0. Use `Pusher-v5`.

A discrete action or observation is a 0-d int64 `NDArray`, the shape NumPy gives `Discrete.sample()`. `Gymnasium.PprintRegistry()`
prints every id; `Gymnasium.Spec(id)` returns its `EnvSpec`:

# [C#](#tab/csharp)

```csharp
Gymnasium.PprintRegistry();                               // every registered id, grouped by namespace
EnvSpec spec = Gymnasium.Spec("CartPole-v1");
Console.WriteLine($"{spec.MaxEpisodeSteps} {spec.RewardThreshold}");   // 500 475
```

# [Python (Gymnasium)](#tab/python)

```python
gym.pprint_registry()                     # every registered id, grouped by namespace
spec = gym.spec("CartPole-v1")
print(spec.max_episode_steps, spec.reward_threshold)   # 500 475.0
```

---

The registry also holds the 19 ids Gymnasium registers only to refuse them: the MuJoCo v2 and v3 ids (`Ant-v2`,
`Ant-v3`, ... `HumanoidStandup-v2`, which moved to gymnasium-robotics) and `GymV21Environment-v0`/`GymV26Environment-v0`
(which need Python's shimmy). `Gymnasium.Make` answers them as Gymnasium's `make` does: the MuJoCo ones warn that the id
is out of date, then every one throws Gymnasium's `ImportError`. `Gymnasium.Envs` has no constants for them.

## Constructor arguments

`make`'s keyword arguments are the env's constructor arguments by their Python names. Pass them as an anonymous object,
a dictionary, or the options record generated for the env class:

# [C#](#tab/csharp)

```csharp
using IEnv a = Gymnasium.Make("CartPole-v1", new { render_mode = "rgb_array", sutton_barto_reward = true });
using IEnv b = Gymnasium.Make("CartPole-v1", new CartPoleEnvOptions { RenderMode = "rgb_array", SuttonBartoReward = true });
using IEnv c = Gymnasium.Make("CartPole-v1", new Dictionary<string, object?> { ["render_mode"] = "rgb_array" });
using IEnv d = Gymnasium.Make("CartPole-v1", maxEpisodeSteps: 1000);   // instead of the spec's 500
Console.WriteLine(a);   // <TimeLimit<OrderEnforcing<PassiveEnvChecker<CartPoleEnv<CartPole-v1>>>>>
```

# [Python (Gymnasium)](#tab/python)

```python
a = gym.make("CartPole-v1", render_mode="rgb_array", sutton_barto_reward=True)
# (C#'s options record has no Python form: keyword arguments are the one way)
c = gym.make("CartPole-v1", **{"render_mode": "rgb_array"})
d = gym.make("CartPole-v1", max_episode_steps=1000)   # instead of the spec's 500
print(a)   # <TimeLimit<OrderEnforcing<PassiveEnvChecker<CartPoleEnv<CartPole-v1>>>>>
```

---

`CartPoleEnvOptions` lives next to `CartPoleEnv` in `Gym.Environments.Envs.Classic`; it passes only the properties you
set, so the registered defaults still apply. An unknown name raises Gymnasium's `TypeError`. Building an env class
directly works too (`new CartPoleEnv(renderMode: "rgb_array")`), without `make`'s wrappers and spec.

## Seeding

`Reset(seed: n)` seeds the env's generator, `NpRandom`, with Gymnasium's `Generator(PCG64(SeedSequence(n)))`, the
generator NumPy builds for `np.random.default_rng(n)`; NumSharp implements it bit for bit. So `Reset(seed: 42)` in
Gym.NET and `env.reset(seed=42)` in Gymnasium draw the same starting state. `Reset()` without a seed continues the
current stream. Spaces have their own generators: `env.ActionSpace.Seed(42)` makes `Sample()` repeat
`env.action_space.seed(42)` and `sample()`. `Gym.Utils.Seeding.NpRandom(seed)` returns such a generator, with its seed,
for your own draws (`gymnasium.utils.seeding.np_random`).

## Spaces

# [C#](#tab/csharp)

```csharp
var box = new Box(-1.0, 1.0, new Shape(3), dtype: np.float32, seed: 0);
using NDArray point = box.Sample();                  // float32 (3,), the values NumPy's generator draws for seed 0
bool inside = box.Contains(point);                   // true
var discrete = new Discrete(4, seed: 0);
using NDArray choice = discrete.Sample();            // a 0-d int64 array
using var tuple = new Gym.Spaces.Tuple(new Space[] { discrete, box }, seed: 0);
object?[] sample = tuple.Sample();
using var sampledChoice = (NDArray)sample[0]!;
using var sampledPoint = (NDArray)sample[1]!;
Console.WriteLine($"{box} {inside} {discrete} {tuple}");   // Box(-1.0, 1.0, (3,), float32) True Discrete(4) Tuple(Discrete(4), Box(...))
```

# [Python (Gymnasium)](#tab/python)

```python
import numpy as np
from gymnasium import spaces

box = spaces.Box(-1.0, 1.0, (3,), dtype=np.float32, seed=0)
point = box.sample()                      # float32 (3,), the values NumPy's generator draws for seed 0
inside = box.contains(point)              # True
discrete = spaces.Discrete(4, seed=0)
choice = discrete.sample()                # a NumPy int64
tuple_space = spaces.Tuple((discrete, box), seed=0)
sample = tuple_space.sample()             # a tuple (np.int64, ndarray)
print(box, inside, discrete, tuple_space)   # Box(-1.0, 1.0, (3,), float32) True Discrete(4) Tuple(Discrete(4), Box(...))
```

---

All ten of Gymnasium's spaces are in `Gym.Spaces`: `Box`, `Discrete`, `MultiBinary`, `MultiDiscrete`, `Tuple` (samples
are `object?[]`), `Dict` (samples are `Info`), `Text` (strings), `Sequence`, `Graph` (`GraphInstance`) and `OneOf`.
`SpaceUtils` provides `Flatdim`, `FlattenSpace`, `Flatten` and `Unflatten`. Spaces own unmanaged memory (their bounds and
generators): dispose the ones you build yourself; an env disposes its own.

The static class `Spaces` is the `gymnasium.spaces` module: with `using Gym.Spaces;`, `Spaces.Discrete(4, seed: 0)`
reads as `spaces.Discrete(4, seed=0)` and builds what `new Discrete(4, seed: 0)` builds, and `Spaces.Flatdim`,
`Flatten`, `FlattenSpace` and `Unflatten` are the module's functions (DR-79, DR-86). Inside a `Gym.*` namespace the
simple name `Spaces` is the namespace, so write `new Discrete(4)` there. The masks are typed where Gymnasium's shape is
fixed (DR-97): `discrete.Sample(mask)` and `discrete.Sample(probability: p)` take `NDArray`s, `box.Sample()` takes
nothing, and `multiDiscrete.Sample(masks)` takes one int8 array per entry, Gymnasium's tuple as a list (`object?[]`
tuples keep working, nested ones included). `Seed` returns a simple space's seed as a `BigInteger`, and `Clone()` is
`DeepCopy()` (DR-81).

## Rendering

The render mode is a constructor argument, fixed for the env's life, as in Gymnasium. Pass it as the `RenderMode`
enum or as Gymnasium's string: `Gymnasium.Make("CartPole-v1", RenderMode.RgbArray)`, `Gymnasium.Make("CartPole-v1",
"rgb_array")` and `Gymnasium.Make("CartPole-v1", new { render_mode = "rgb_array" })` build the same env, as do
`new CartPoleEnv(RenderMode.RgbArray)` and `new CartPoleEnv(renderMode: "rgb_array")`. The env's `RenderMode` is
Gymnasium's string, since Gymnasium accepts modes no enum lists (a custom env's own); `Gym.Envs.RenderModes` names the
strings as constants (`RenderModes.RgbArray` is `"rgb_array"`) and converts (`RenderModes.TryParse(env.RenderMode)` is
`RenderMode.RgbArray`, or `null` for a mode the enum does not list).

- `rgb_array`: `Render()` returns `RenderResult.Rgb`, whose `Frame` is a `(height, width, 3)` uint8 array with the
  rendered RGB pixels. `(NDArray)result` reads that frame directly (the result's own array: it lives until
  the result is disposed), and `(Image)result` gives a new ImageSharp image to save or show.

  # [C#](#tab/csharp)

  ```csharp
  using Env<NDArray, NDArray> env = Gymnasium.Make<NDArray, NDArray>("CartPole-v1", RenderMode.RgbArray);
  using ResetResult<NDArray> reset = env.Reset(seed: 0);
  (NDArray observation, Info info) = reset;   // both released with reset
  using RenderResult result = env.Render();
  NDArray frame = (NDArray)result;     // the result's own frame; disposed with the result
  Console.WriteLine(frame.Shape);      // (400, 600, 3), uint8, the pixels Gymnasium's CartPole draws
  ```

  # [Python (Gymnasium)](#tab/python)

  ```python
  env = gym.make("CartPole-v1", render_mode="rgb_array")
  observation, info = env.reset(seed=0)
  frame = env.render()
  print(frame.shape)   # (400, 600, 3), uint8: the pixels Gymnasium's CartPole draws
  ```

- `ansi` (FrozenLake, CliffWalking and Taxi): `Render()` returns `RenderResult.Ansi` with the text Gymnasium prints, escape codes included.

  # [C#](#tab/csharp)

  ```csharp
  using Env<NDArray, NDArray> env = Gymnasium.Make<NDArray, NDArray>("FrozenLake-v1", new { render_mode = "ansi" });
  using ResetResult<NDArray> reset = env.Reset(seed: 0);
  (NDArray start, Info info) = reset;                       // a 0-d int64 array: the cell, 0 to 15
  using RenderResult text = env.Render();
  Console.WriteLine(((RenderResult.Ansi)text).Text);        // the 4x4 map, the agent's cell highlighted
  ```

  # [Python (Gymnasium)](#tab/python)

  ```python
  env = gym.make("FrozenLake-v1", render_mode="ansi")
  start, info = env.reset(seed=0)   # the cell, 0 to 15
  text = env.render()
  print(text)   # the 4x4 map, the agent's cell highlighted
  ```

- `human` draws into a window on `Reset` and `Step`. For CartPole, `Metadata["render_fps"]` sets the pace and `Render()` returns
  `RenderResult.None`. Set the window type once, at start-up, or pass it to `Make`; without either, the first frame
  raises `DependencyNotInstalled`, as Gymnasium does without pygame.

  # [C#](#tab/csharp)

  ```csharp
  Gymnasium.HumanViewerFactory = AvaloniaEnvViewer.Factory;   // once, at start-up (WinFormEnvViewer.Factory on Windows)
  using Env<NDArray, NDArray> env = Gymnasium.Make<NDArray, NDArray>("CartPole-v1", RenderMode.Human);
  using ResetResult<NDArray> reset = env.Reset(seed: 0);      // the window opens and shows the first frame
  (NDArray observation, Info info) = reset;
  // Every Step draws the next frame, paced at metadata["render_fps"] (50 for CartPole); Render() returns None.
  ```

  # [Python (Gymnasium)](#tab/python)

  ```python
  env = gym.make("CartPole-v1", render_mode="human")   # pygame's window
  # the window opens and shows the first frame
  observation, info = env.reset(seed=0)
  # Every step draws the next frame, paced at metadata["render_fps"] (50 for CartPole); render() returns None.
  ```

  `Make` also takes the window for one env: `Gymnasium.Make("CartPole-v1", RenderMode.Human, WinFormEnvViewer.Factory)`.
  The factory reaches the env (or the `HumanRendering` wrapper `make` puts around an env that only renders images), and
  the spec does not record it.

An env class also takes its own viewer: `new CartPoleEnv(RenderMode.Human, viewerFactory: WinFormEnvViewer.Factory)`.

A viewer of your own implements `IEnvViewer`: `Render(NDArray frame)` receives the `(H, W, 3)` uint8 frame, which stays
the caller's (copy what you keep), and `Close()` closes the window; its factory is an `EnvViewerFactory` that returns the
viewer once its window is up. A viewer that can also render without blocking implements `IAsyncEnvViewer`
(`RenderAsync`, `CloseAsync`) as well.

A MuJoCo env's `human` window is Gymnasium's MuJoCo viewer, with its controls (DR-70): drag with the left button to orbit
the camera and with the right one to pan it (Shift: horizontally), scroll to zoom; Space pauses (each `Step` then waits
in the window until Space or → is pressed), → advances one step, Tab cycles the model's cameras, C shows contact
forces, E the bodies' frames, R makes the bodies transparent, 0 to 4 switch geom groups, T saves the frame as a PNG
(`/tmp/frame_0000000.png` and on, on the current drive), H hides the menu, S and F slow down and speed up, D switches
between drawing every step and real time, Esc closes the window. Its frames come from Gym.NET's software renderer, a
few to a few dozen a second.

## Wrappers

A wrapper is an env around an env: `Wrapper<TObs, TAct>` and the `ObservationWrapper`, `ActionWrapper` and
`RewardWrapper` bases, as in Gymnasium. 1.0 has `TimeLimit`, `OrderEnforcing`, `PassiveEnvChecker`, `Autoreset`,
`RecordEpisodeStatistics`, `RenderCollection`, `NormalizeObservation`, `NormalizeReward`, `TimeAwareObservation` and
`FlattenObservation` (`Gym.Wrappers`):

# [C#](#tab/csharp)

```csharp
using var env = new RecordEpisodeStatistics<NDArray, NDArray>(
    new NormalizeObservation<NDArray, NDArray>(Gymnasium.Make<NDArray, NDArray>("CartPole-v1")));
(NDArray observation, Info info) = env.Reset(seed: 0);
while (true) {
    using NDArray action = env.ActionSpace.Sample();
    observation.Dispose();
    (observation, double reward, bool terminated, bool truncated, info)
        = env.Step(action);
    if (terminated || truncated) {
        var episode = (Info)info["episode"]!;   // {"r": return, "l": length, "t": seconds}
        Console.WriteLine($"return {episode["r"]}, length {episode["l"]}");
        break;
    }
}

observation.Dispose();
```

# [Python (Gymnasium)](#tab/python)

```python
env = gym.wrappers.RecordEpisodeStatistics(
    gym.wrappers.NormalizeObservation(gym.make("CartPole-v1")))
observation, info = env.reset(seed=0)
while True:
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        episode = info["episode"]   # {"r": return, "l": length, "t": seconds}
        print(f"return {episode['r']}, length {episode['l']}")
        break
```

---

A wrapper owns the env it wraps: disposing the outermost one closes the stack. `env.Unwrapped` is the innermost env, and
Python attributes are reachable by their Python names through a stack (`env.GetWrapperAttr("gravity")`).

### Wrapping an env of any type

`new RecordEpisodeStatistics<NDArray, NDArray>(env)` needs the env's types, which the untyped `Make` only knows at run
time: Blackjack's observations are tuples (`object?[]`), so a cast to `Env<NDArray, NDArray>` compiles and then throws.
`Make` takes the wrappers instead and closes each over the types of the env beneath it, as it closes its own `TimeLimit`
(DR-117…DR-120):

# [C#](#tab/csharp)

```csharp
using IEnv env = Gymnasium.Make("Blackjack-v1", wrappers: [new RecordEpisodeStatisticsOptions()]);
Console.WriteLine(env);   // <RecordEpisodeStatistics<OrderEnforcing<PassiveEnvChecker<BlackjackEnv<Blackjack-v1>>>>>
using ResetResult<object?> start = env.Reset(seed: 0);
using StepResult<object?> step = env.Step(0);   // stick: the dealer plays and the hand ends
var episode = (Info)step.Info["episode"]!;
Console.WriteLine($"return {episode["r"]}, length {episode["l"]}");   // return -1, length 1
```

# [Python (Gymnasium)](#tab/python)

```python
env = gym.wrappers.RecordEpisodeStatistics(gym.make("Blackjack-v1"))
print(env)   # <RecordEpisodeStatistics<OrderEnforcing<PassiveEnvChecker<BlackjackEnv<Blackjack-v1>>>>>
env.reset(seed=0)
observation, reward, terminated, truncated, info = env.step(0)   # stick: the dealer plays and the hand ends
episode = info["episode"]
print(f"return {episode['r']}, length {episode['l']}")   # return -1.0, length 1
```

---

`Wrap` does the same for any `IEnv`, however it was built (Python's `env = Wrapper(env, **kwargs)`):

# [C#](#tab/csharp)

```csharp
using IEnv env = Gymnasium.Make("CartPole-v1")
    .Wrap(new TimeAwareObservationOptions { Flatten = false })   // observations become {"obs": ..., "time": ...}
    .Wrap(WrapperOptions.Of(typeof(Autoreset<,>)));              // a class without an options record
Console.WriteLine(env);   // <Autoreset<TimeAwareObservation<TimeLimit<OrderEnforcing<PassiveEnvChecker<CartPoleEnv<CartPole-v1>>>>>>>
```

# [Python (Gymnasium)](#tab/python)

```python
env = gym.wrappers.Autoreset(
    gym.wrappers.TimeAwareObservation(gym.make("CartPole-v1"), flatten=False))   # observations: {"obs": ..., "time": ...}
print(env)   # <Autoreset<TimeAwareObservation<TimeLimit<OrderEnforcing<PassiveEnvChecker<CartPoleEnv<CartPole-v1>>>>>>>
```

---

- A wrapper is named by its generated options record (`RecordEpisodeStatisticsOptions`, the kind of record `Make` takes for
  an env's kwargs), which the compiler checks. `WrapperOptions.Of(typeof(X<,>), kwargs)` names any other class, your own
  included, with its arguments by Python name, checked when it wraps.
- The list goes outside every layer `make` adds, `RenderCollection` and `HumanRendering` included, the first innermost.
- `Make<TObs, TAct>` takes the list too; its types are the outermost wrapper's:
  `Gymnasium.Make<object?, NDArray>("CartPole-v1", wrappers: [new TimeAwareObservationOptions { Flatten = false }])`.
- The stack's spec records each wrapper that records its arguments (every one of Gym.NET's does), so
  `Gymnasium.Make(env.Spec!)` builds the same stack again.
- When a wrapper refuses the env, `Make` disposes what it built before the error reaches you. A failed `Wrap` leaves the
  env as it was, still yours to use or dispose.
- `MakeVec`'s wrappers stay functions, as in Gymnasium; a function can wrap without a cast:
  `Gymnasium.MakeVec("Blackjack-v1", 4, "sync", wrappers: [e => e.Wrap(new RecordEpisodeStatisticsOptions())])`.
- The typed path stays: `new X<TObs, TAct>(env)` over an `Env<TObs, TAct>` gives you the wrapper itself, typed, with its
  own members.

## Vector envs

A vector env steps several copies of an env at once and returns batched arrays:

# [C#](#tab/csharp)

```csharp
// 8 carts in one env: CartPole's own vector env (its vector entry point), or "sync" for 8 copies of make's stack.
using VectorEnv<NDArray, NDArray> envs = Gymnasium.MakeVec<NDArray, NDArray>("CartPole-v1", numEnvs: 8);
envs.ActionSpace.Seed(42);
(NDArray observations, Info infos) = envs.Reset(seed: 42);   // (8, 4) float32
using NDArray actions = envs.ActionSpace.Sample();             // (8,) int64
observations.Dispose();
(observations, NDArray rewards, NDArray terminations, NDArray truncations, infos)
    = envs.Step(actions);
using (observations)
using (rewards)
using (terminations)
using (truncations)
    Console.WriteLine($"{observations.Shape} {rewards.dtype.name} {terminations.dtype.name}");   // (8, 4) float64 bool
// Rewards are float64, single or batched, where Gymnasium's vector CartPole returns float32 (DR-21).
// A sub-env whose episode ended is reset by the next Step (AutoresetMode.NextStep, Gymnasium's default).
```

# [Python (Gymnasium)](#tab/python)

```python
# 8 carts in one env: CartPole's own vector env (its vector entry point), or "sync" for 8 copies of make's stack.
envs = gym.make_vec("CartPole-v1", num_envs=8)
envs.action_space.seed(42)
observations, infos = envs.reset(seed=42)   # (8, 4) float32
actions = envs.action_space.sample()         # (8,) int64
observations, rewards, terminations, truncations, infos = envs.step(actions)
print(observations.shape, rewards.dtype.name, terminations.dtype.name)   # (8, 4) float32 bool
# A sub-env whose episode ended is reset by the next step (AutoresetMode.NEXT_STEP, the default).
```

---

- `Gymnasium.MakeVec(id, n)` uses the env's own vectorized class when it has one (CartPole's `CartPoleVectorEnv`), else
  `SyncVectorEnv`; `vectorizationMode: "sync"` asks for `SyncVectorEnv` (n copies of `make`'s stack, stepped in turn).
- `MakeVec(id, n, vectorizationMode: "sync", vectorKwargs: new { autoreset_mode = "SameStep" })` picks the autoreset
  mode of a `SyncVectorEnv`: `NextStep` (the default) resets an ended sub-env at the following step, whose reward is 0;
  `SameStep` resets it at once and returns the last observation and info under `final_obs`/`final_info`; `Disabled`
  leaves it to `Reset(options: new Dictionary<string, object?> { ["reset_mask"] = mask })`, with `mask` a bool array of
  one flag per sub-env. A vectorized env class such as `CartPoleVectorEnv` takes no `vectorKwargs` (Gymnasium's `Error`)
  and has its own mode, `NextStep` for CartPole.
- Infos are merged as Gymnasium merges them: one array per key, and a boolean `_key` array saying which sub-envs set it.
- `vectorizationMode: "async"` builds `AsyncVectorEnv`, which steps the sub-envs in parallel on worker threads and
  returns what `SyncVectorEnv` returns, bit for bit. `vectorKwargs` choose where the calls run (`execution_mode`:
  `AsyncExecutionMode.ThreadPool`, the default, `DedicatedThreads` with `thread_count`, or `ThreadPerEnv`), cap how many
  sub-envs run at once (`max_concurrency`) and keep Gymnasium's `shared_memory` and `copy`. Each sub-env runs on another
  thread, so an env function must build its own spaces and buffers rather than share one object among sub-envs.

## Arrays belong to the caller

NumSharp arrays use unmanaged memory. A single step returns a `double` reward and two `bool` flags. A vector step
returns arrays for all three. Observations and actions depend on the space and may contain arrays inside a tuple
or dictionary. Dispose the result after its last use, or dispose the individual arrays you take ownership of.
The `Tuple` in the spaces example disposes its child spaces. Its samples belong to you.
NumSharp's analyzer can warn about dropped arrays (`NDW012`).

## The pre-0.26 API

Code written for Gym.NET 0.2 (`Reset()` returning only the observation, the 4-tuple `Step` with `Done`, `Seed(s)`,
`Render("rgb_array")`) can run against 1.0 through `Gym.Legacy.LegacyEnvAdapter`, obsolete and removed in 2.0. The
[migration guide](migrating_to_1.0.md) maps every 0.2 call to its replacement.
