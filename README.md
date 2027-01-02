<h1 align="center">
  <a href="https://github.com/SciSharp/Gym.NET"><img src="https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/gymnet-logo.png" alt="Gym.NET" width="232" height="52"></a>
</h1>

<p align="center">
  <strong>Reinforcement-learning environments framework for .NET</strong>
</p>

<p align="center">
  <a href="https://www.nuget.org/packages/Gym.NET.Environments"><img alt="NuGet" src="https://img.shields.io/nuget/v/Gym.NET.Environments?label=Gym.NET.Environments"></a>
  <a href="https://www.nuget.org/packages/Gym.NET"><img alt="NuGet downloads" src="https://img.shields.io/nuget/dt/Gym.NET"></a>
  <a href="https://github.com/SciSharp/Gym.NET/actions/workflows/ci.yml"><img alt="Build" src="https://github.com/SciSharp/Gym.NET/actions/workflows/ci.yml/badge.svg?branch=master"></a>
  <a href="https://scisharp.github.io/Gym.NET"><img alt="Docs" src="https://github.com/SciSharp/Gym.NET/actions/workflows/docs.yml/badge.svg"></a>
  <a href="https://github.com/SciSharp/Gym.NET/blob/master/LICENSE"><img alt="License" src="https://img.shields.io/github/license/SciSharp/Gym.NET"></a>
</p>

<p align="center">
  Gym.NET is a native .NET library for reinforcement learning: <a href="https://github.com/Farama-Foundation/Gymnasium">Gymnasium</a>'s environments and API, the same results for the same seed and actions, entirely in pure C#.
</p>

<p align="center">
  <a href="https://github.com/SciSharp/Gym.NET/blob/master/docs/media/gym-net-showreel.mp4"><img src="https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/media/gym-net-hero.webp" alt="22 of Gym.NET's visually distinct environments playing in neon panels over a 16-bit dusk beach: classic control, MuJoCo, Box2D and toy text, each played by a scripted policy or a published expert agent, then Gymnasium and Gym.NET side by side with zero pixels different"></a>
</p>

<p align="center">
  <sub>22 environments playing, <a href="https://scisharp.github.io/Gym.NET/#select-your-environment">see all environments</a></sub>
</p>

## What is Gym.NET?

Gym.NET gives .NET code the environments that Python's Gymnasium gives reinforcement-learning research, without embedding
CPython and without the GIL: the same `Env` contract (`Reset`, `Step`, spaces, wrappers, vector envs), the same 44
environment ids and the same numbers, with vector environments that step on worker threads instead of processes. It is for
training and evaluating agents in C#, for moving a Gymnasium experiment to .NET and checking that it still produces what it
produced, and for writing new environments against a contract that is already known.

The compatibility target is **Gymnasium v1.4.0**. The live parity suite runs both libraries with the same seeds and
actions and compares observations, rewards, `terminated`/`truncated` flags, info and rendered frames.
[How parity is tested](https://scisharp.github.io/Gym.NET/docs/architecture.html#how-parity-is-tested) covers
platform differences and the separate checks for MuJoCo rendering.

Gym.NET focuses on:

- Gymnasium's API and names: `Env<TObs, TAct>`, `Gymnasium.Make`, `Reset(seed)` returning `(observation, info)`, `Step`
  returning `(observation, reward, terminated, truncated, info)`.
- Bit-for-bit values: the same observations, rewards, flags and infos for the same seed and actions, checked by a live
  parity suite that runs Gymnasium inside the test process.
- Pixel-for-pixel frames: `rgb_array` frames equal to Gymnasium's (MuJoCo's within a measured margin).
- Managed code all the way down: Box2D 2.3.0 and a MuJoCo engine written in C#, so there is no native code to install.
- Threads, not processes: `AsyncVectorEnv` steps its sub-envs on worker threads, with Gymnasium's protocol and the same bits
  as `SyncVectorEnv`.
- .NET types where Gymnasium's shape allows them: generic envs, enums beside Gymnasium's strings, typed info records,
  `ValueTask` stepping.

[Getting started](https://github.com/SciSharp/Gym.NET/blob/master/docs/guides/getting_started.md) walks through making envs,
seeding, spaces, rendering, wrappers and vector envs.

## Environments

Each of the 24 images opens its example project. Browse the [environment IDs](#environment-ids)
or [compare performance across 23 environments](#performance).

| [![CartPole][CartPole-img]][CartPole] | [![MountainCar][MountainCar-img]][MountainCar] | [![Pendulum][Pendulum-img]][Pendulum] | [![Acrobot][Acrobot-img]][Acrobot] |
|:---:|:---:|:---:|:---:|
| [**CartPole**][CartPole] | [**MountainCar**][MountainCar] | [**Pendulum**][Pendulum] | [**Acrobot**][Acrobot] |
| [![LunarLander][LunarLander-img]][LunarLander] | [![BipedalWalker][BipedalWalker-img]][BipedalWalker] | [![BipedalWalkerHardcore][BipedalWalkerHardcore-img]][BipedalWalkerHardcore] | [![CarRacing][CarRacing-img]][CarRacing] |
| [**LunarLander**][LunarLander] | [**BipedalWalker**][BipedalWalker] | [**BipedalWalkerHardcore**][BipedalWalkerHardcore] | [**CarRacing**][CarRacing] |
| [![FrozenLake][FrozenLake-img]][FrozenLake] | [![FrozenLake8x8][FrozenLake8x8-img]][FrozenLake8x8] | [![CliffWalking][CliffWalking-img]][CliffWalking] | [![Taxi][Taxi-img]][Taxi] |
| [**FrozenLake**][FrozenLake] | [**FrozenLake8x8**][FrozenLake8x8] | [**CliffWalking**][CliffWalking] | [**Taxi**][Taxi] |
| [![Blackjack][Blackjack-img]][Blackjack] | [![Ant][Ant-img]][Ant] | [![HalfCheetah][HalfCheetah-img]][HalfCheetah] | [![Hopper][Hopper-img]][Hopper] |
| [**Blackjack**][Blackjack] | [**Ant**][Ant] | [**HalfCheetah**][HalfCheetah] | [**Hopper**][Hopper] |
| [![Humanoid][Humanoid-img]][Humanoid] | [![HumanoidStandup][HumanoidStandup-img]][HumanoidStandup] | [![InvertedDoublePendulum][InvertedDoublePendulum-img]][InvertedDoublePendulum] | [![InvertedPendulum][InvertedPendulum-img]][InvertedPendulum] |
| [**Humanoid**][Humanoid] | [**HumanoidStandup**][HumanoidStandup] | [**InvertedDoublePendulum**][InvertedDoublePendulum] | [**InvertedPendulum**][InvertedPendulum] |
| [![Pusher][Pusher-img]][Pusher] | [![Reacher][Reacher-img]][Reacher] | [![Swimmer][Swimmer-img]][Swimmer] | [![Walker2d][Walker2d-img]][Walker2d] |
| [**Pusher**][Pusher] | [**Reacher**][Reacher] | [**Swimmer**][Swimmer] | [**Walker2d**][Walker2d] |

[CartPole]: https://github.com/SciSharp/Gym.NET/tree/master/examples/CartPole
[MountainCar]: https://github.com/SciSharp/Gym.NET/tree/master/examples/MountainCar
[Pendulum]: https://github.com/SciSharp/Gym.NET/tree/master/examples/Pendulum
[Acrobot]: https://github.com/SciSharp/Gym.NET/tree/master/examples/Acrobot
[LunarLander]: https://github.com/SciSharp/Gym.NET/tree/master/examples/LunarLander
[BipedalWalker]: https://github.com/SciSharp/Gym.NET/tree/master/examples/BipedalWalker
[BipedalWalkerHardcore]: https://github.com/SciSharp/Gym.NET/tree/master/examples/BipedalWalkerHardcore
[CarRacing]: https://github.com/SciSharp/Gym.NET/tree/master/examples/CarRacing
[FrozenLake]: https://github.com/SciSharp/Gym.NET/tree/master/examples/FrozenLake
[FrozenLake8x8]: https://github.com/SciSharp/Gym.NET/tree/master/examples/FrozenLake8x8
[CliffWalking]: https://github.com/SciSharp/Gym.NET/tree/master/examples/CliffWalking
[Taxi]: https://github.com/SciSharp/Gym.NET/tree/master/examples/Taxi
[Blackjack]: https://github.com/SciSharp/Gym.NET/tree/master/examples/Blackjack
[Ant]: https://github.com/SciSharp/Gym.NET/tree/master/examples/Ant
[HalfCheetah]: https://github.com/SciSharp/Gym.NET/tree/master/examples/HalfCheetah
[Hopper]: https://github.com/SciSharp/Gym.NET/tree/master/examples/Hopper
[Humanoid]: https://github.com/SciSharp/Gym.NET/tree/master/examples/Humanoid
[HumanoidStandup]: https://github.com/SciSharp/Gym.NET/tree/master/examples/HumanoidStandup
[InvertedDoublePendulum]: https://github.com/SciSharp/Gym.NET/tree/master/examples/InvertedDoublePendulum
[InvertedPendulum]: https://github.com/SciSharp/Gym.NET/tree/master/examples/InvertedPendulum
[Pusher]: https://github.com/SciSharp/Gym.NET/tree/master/examples/Pusher
[Reacher]: https://github.com/SciSharp/Gym.NET/tree/master/examples/Reacher
[Swimmer]: https://github.com/SciSharp/Gym.NET/tree/master/examples/Swimmer
[Walker2d]: https://github.com/SciSharp/Gym.NET/tree/master/examples/Walker2d
[CartPole-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/CartPole-v1.png
[MountainCar-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/MountainCar-v0.png
[Pendulum-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/Pendulum-v1.png
[Acrobot-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/Acrobot-v1.png
[LunarLander-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/LunarLander-v3.png
[BipedalWalker-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/BipedalWalker-v3.png
[BipedalWalkerHardcore-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/BipedalWalkerHardcore-v3.png
[CarRacing-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/CarRacing-v3.png
[FrozenLake-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/FrozenLake-v1.png
[FrozenLake8x8-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/FrozenLake8x8-v1.png
[CliffWalking-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/CliffWalking-v1.png
[Taxi-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/Taxi-v4.png
[Blackjack-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/Blackjack-v1.png
[Ant-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/Ant-v5.png
[HalfCheetah-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/HalfCheetah-v5.png
[Hopper-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/Hopper-v5.png
[Humanoid-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/Humanoid-v5.png
[HumanoidStandup-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/HumanoidStandup-v5.png
[InvertedDoublePendulum-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/InvertedDoublePendulum-v5.png
[InvertedPendulum-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/InvertedPendulum-v5.png
[Pusher-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/Pusher-v5.png
[Reacher-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/Reacher-v5.png
[Swimmer-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/Swimmer-v5.png
[Walker2d-img]: https://raw.githubusercontent.com/SciSharp/Gym.NET/master/docs/website-src/images/envs/Walker2d-v5.png

### Environment IDs

Use any of these 43 IDs with `Gymnasium.Make`. The [environment manuals](https://scisharp.github.io/Gym.NET/docs/environments/)
describe the tasks, actions, observations and rewards.

| Family | Runnable IDs |
|---|---|
| Classic control | `CartPole-v0`, `CartPole-v1`, `MountainCar-v0`, `MountainCarContinuous-v0`, `Pendulum-v1`, `Acrobot-v1` |
| Box2D | `LunarLander-v3`, `LunarLanderContinuous-v3`, `BipedalWalker-v3`, `BipedalWalkerHardcore-v3`, `CarRacing-v3` |
| Toy text | `FrozenLake-v1`, `FrozenLake8x8-v1`, `CliffWalking-v1`, `CliffWalkingSlippery-v1`, `Taxi-v4`, `Blackjack-v1` |
| MuJoCo v5 | `Ant-v5`, `HalfCheetah-v5`, `Hopper-v5`, `Humanoid-v5`, `HumanoidStandup-v5`, `InvertedPendulum-v5`, `InvertedDoublePendulum-v5`, `Pusher-v5`, `Reacher-v5`, `Swimmer-v5`, `Walker2d-v5` |
| MuJoCo v4 | `Ant-v4`, `HalfCheetah-v4`, `Hopper-v4`, `Humanoid-v4`, `HumanoidStandup-v4`, `InvertedPendulum-v4`, `InvertedDoublePendulum-v4`, `Reacher-v4`, `Swimmer-v4`, `Walker2d-v4` |
| Phys2d | `phys2d/CartPole-v0`, `phys2d/CartPole-v1`, `phys2d/Pendulum-v0` |
| Tabular | `tabular/Blackjack-v0`, `tabular/CliffWalking-v0` |

The 44th class registration, [`Pusher-v4`](https://scisharp.github.io/Gym.NET/docs/environments/mujoco/pusher.html#v4),
raises `ImportError` on MuJoCo 4.0.0. Use `Pusher-v5`. Another 19 compatibility registrations reproduce Gymnasium's
import errors for the MuJoCo v2 and v3 IDs and `GymV21Environment-v0` and `GymV26Environment-v0`.

## Installation

```sh
dotnet add package Gym.NET.Environments
```

| Package | What it brings |
|---|---|
| [Gym.NET.Environments](https://www.nuget.org/packages/Gym.NET.Environments) | The built-in environments and their Box2D and MuJoCo engines, plus Gym.NET and Gym.NET.Rendering |
| [Gym.NET](https://www.nuget.org/packages/Gym.NET) | The API alone, for writing your own environments: `Env<TObs, TAct>`, spaces, wrappers, the registry, vector envs, checkers |
| [Gym.NET.Rendering](https://www.nuget.org/packages/Gym.NET.Rendering) | pygame's drawing in managed C#: the rasterizer behind the `rgb_array` frames, and Gymnasium's `play` |
| [Gym.NET.Rendering.Avalonia](https://www.nuget.org/packages/Gym.NET.Rendering.Avalonia) | Optional: a window for `render_mode "human"` on Windows, Linux and macOS |
| [Gym.NET.Rendering.WinForm](https://www.nuget.org/packages/Gym.NET.Rendering.WinForm) | Optional: the same on Windows Forms |

Gym.NET 1.0 targets .NET 8, .NET 10 and .NET 11. When upgrading from 0.2, move every Gym.NET package to 1.0.1 and remove any
NumSharp.Lite reference ([migrating from 0.2](https://github.com/SciSharp/Gym.NET/blob/master/docs/guides/migrating_to_1.0.md)).

## Features

- **44 environment ids** - classic_control, box2d, toy_text, MuJoCo and Gymnasium's five JAX envs, two tabular and three
  phys2d (JAX's and XLA's parts written in C#), with Gymnasium's names and versions, registered for `Gymnasium.Make` before `Main` runs. See
  [Environments](#environments).
- **Gymnasium's API in C#** - `Env<TObs, TAct>`, all ten spaces, `Gymnasium.Make`, `MakeVec` and `Register`, and every
  wrapper but Atari's and the JAX/PyTorch conversions. See
  [Getting started](https://github.com/SciSharp/Gym.NET/blob/master/docs/guides/getting_started.md).
- **Parity tests** - the suite runs Gymnasium inside the test process and checks each recorded step and frame. See [Architecture](https://github.com/SciSharp/Gym.NET/blob/master/docs/architecture.md).
- **No native code, no CPython** - Box2D 2.3.0 and a MuJoCo engine that computes what MuJoCo 4.0.0 computes, both managed
  C# inside Gym.NET.Environments.
- **Vector environments** - `SyncVectorEnv` in every autoreset mode, `AsyncVectorEnv` and every vector wrapper, through
  `Gymnasium.MakeVec`.
- **Async, on threads** - `AsyncVectorEnv` steps its sub-envs on worker threads (the thread pool, dedicated threads, or a
  thread per env) with Gymnasium's protocol and the same bits as `SyncVectorEnv`, without processes or a GIL. `StepAsync`
  is a `ValueTask`, completing synchronously unless an environment has asynchronous work to do, and the viewers have an
  asynchronous contract (`IAsyncEnvViewer`).
- **.NET-typed** - `RenderMode`, `AutoresetMode` and `VectorizeMode` enums beside Gymnasium's strings, a typed info record
  per env, typed `Sample` masks.
- **Desktop windows** - `human` mode in an Avalonia (Windows, Linux, macOS) or Windows Forms window, with keyboard play
  through `play` and, for MuJoCo, Gymnasium's mouse and key controls.
- **Your own environments** - write an `Env<TObs, TAct>`, register it and check it with Gymnasium's checkers. See
  [Creating custom environments](https://github.com/SciSharp/Gym.NET/blob/master/docs/guides/creating_custom_environments.md).
- **[Performance](#performance)** - Gym.NET processed **1.1× to 48.3×** as many steps per second as Gymnasium 1.4.0
  across 23 measured environments.

## Example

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
Console.WriteLine($"Episode return: {episodeReturn}");
```

The same episode in Gymnasium:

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

print(f"Episode return: {episode_return}")
```

`Reset(seed)` returns `(observation, info)`. `Step(action)` returns `(observation, reward, terminated, truncated, info)`:
`terminated` means the task ended (the pole fell), and `truncated` means a limit cut the episode short (`TimeLimit`'s 500
steps). The render mode is chosen when the env is built: `Gymnasium.Make("CartPole-v1", new { render_mode = "rgb_array" })`.

[examples/CartPole](https://github.com/SciSharp/Gym.NET/tree/master/examples/CartPole) trains a policy that balances
the pole, playing 100 carts at once through `Gymnasium.MakeVec`. [examples/](https://github.com/SciSharp/Gym.NET/tree/master/examples)
contains 25 projects covering the 24 entries above and [MountainCarContinuous](https://github.com/SciSharp/Gym.NET/tree/master/examples/MountainCarContinuous).
Run each example headless or in a window (`--render`). Some also support keyboard control (`--play`).

## Performance

Gym.NET and **Gymnasium 1.4.0** ran the same single-environment benchmark with randomly sampled actions.
Each step applies one action. The timer includes resets when episodes end.

**Speedup** is Gym.NET's step rate divided by Gymnasium's. The last column shows managed bytes allocated
per step by Gym.NET. Select an environment for its measurements or [sort all 23 benchmarks](https://scisharp.github.io/Gym.NET/docs/performance.html).

| Family | Environment | Gym.NET steps/s | Gymnasium steps/s | Speedup | Gym.NET bytes/step |
|---|---|---:|---:|---:|---:|
| Classic control | [Pendulum-v1](https://scisharp.github.io/Gym.NET/docs/environments/classic_control/pendulum.html#performance) | 396,405 | 8,202 | 48.3× | 1,249 |
| | [Acrobot-v1](https://scisharp.github.io/Gym.NET/docs/environments/classic_control/acrobot.html#performance) | 167,022 | 9,337 | 17.9× | 4,060 |
| | [MountainCar-v0](https://scisharp.github.io/Gym.NET/docs/environments/classic_control/mountain_car.html#performance) | 235,340 | 25,335 | 9.3× | 3,199 |
| | [CartPole-v1](https://scisharp.github.io/Gym.NET/docs/environments/classic_control/cart_pole.html#performance) | 233,393 | 36,519 | 6.4× | 3,262 |
| | [MountainCarContinuous-v0](https://scisharp.github.io/Gym.NET/docs/environments/classic_control/mountain_car_continuous.html#performance) | 92,571 | 28,942 | 3.2× | 11,193 |
| Box2D | [BipedalWalker-v3](https://scisharp.github.io/Gym.NET/docs/environments/box2d/bipedal_walker.html#performance) | 9,878 | 2,609 | 3.8× | 2,651 |
| | [LunarLander-v3](https://scisharp.github.io/Gym.NET/docs/environments/box2d/lunar_lander.html#performance) | 37,290 | 12,085 | 3.1× | 4,886 |
| | [CarRacing-v3](https://scisharp.github.io/Gym.NET/docs/environments/box2d/car_racing.html#performance) | 222 | 115 | 1.9× | 8,931 |
| Toy text | [FrozenLake-v1](https://scisharp.github.io/Gym.NET/docs/environments/toy_text/frozen_lake.html#performance) | 199,458 | 31,299 | 6.4× | 4,284 |
| | [Taxi-v4](https://scisharp.github.io/Gym.NET/docs/environments/toy_text/taxi.html#performance) | 146,906 | 25,615 | 5.7× | 4,690 |
| | [Blackjack-v1](https://scisharp.github.io/Gym.NET/docs/environments/toy_text/blackjack.html#performance) | 66,271 | 17,185 | 3.9× | 18,656 |
| | [CliffWalking-v1](https://scisharp.github.io/Gym.NET/docs/environments/toy_text/cliff_walking.html#performance) | 322,604 | 102,118 | 3.2× | 3,952 |
| MuJoCo | [InvertedPendulum-v5](https://scisharp.github.io/Gym.NET/docs/environments/mujoco/inverted_pendulum.html#performance) | 51,631 | 14,437 | 3.6× | 11,823 |
| | [Reacher-v5](https://scisharp.github.io/Gym.NET/docs/environments/mujoco/reacher.html#performance) | 37,015 | 10,419 | 3.6× | 13,624 |
| | [InvertedDoublePendulum-v5](https://scisharp.github.io/Gym.NET/docs/environments/mujoco/inverted_double_pendulum.html#performance) | 25,659 | 8,212 | 3.1× | 13,039 |
| | [Hopper-v5](https://scisharp.github.io/Gym.NET/docs/environments/mujoco/hopper.html#performance) | 12,505 | 5,810 | 2.2× | 15,941 |
| | [Swimmer-v5](https://scisharp.github.io/Gym.NET/docs/environments/mujoco/swimmer.html#performance) | 17,104 | 9,360 | 1.8× | 16,764 |
| | [HalfCheetah-v5](https://scisharp.github.io/Gym.NET/docs/environments/mujoco/half_cheetah.html#performance) | 19,269 | 11,509 | 1.7× | 15,427 |
| | [Walker2d-v5](https://scisharp.github.io/Gym.NET/docs/environments/mujoco/walker2d.html#performance) | 8,518 | 5,453 | 1.6× | 16,960 |
| | [Pusher-v5](https://scisharp.github.io/Gym.NET/docs/environments/mujoco/pusher.html#performance) | 14,025 | 9,115 | 1.5× | 15,005 |
| | [Ant-v5](https://scisharp.github.io/Gym.NET/docs/environments/mujoco/ant.html#performance) | 4,011 | 2,937 | 1.4× | 21,032 |
| | [Humanoid-v5](https://scisharp.github.io/Gym.NET/docs/environments/mujoco/humanoid.html#performance) | 3,702 | 2,840 | 1.3× | 28,171 |
| | [HumanoidStandup-v5](https://scisharp.github.io/Gym.NET/docs/environments/mujoco/humanoid_standup.html#performance) | 2,034 | 1,798 | 1.1× | 25,565 |

Each row shows median throughput on the same machine for .NET 10 in Release mode and CPython 3.12.
The measurements come from two runs on November 24 and 25, 2026. Hardware varied between runs.
See [how we measured](https://scisharp.github.io/Gym.NET/docs/performance.html#how-we-measured) for the setup.

## What is in 1.0

| Area | Contents |
|---|---|
| Core | `Env<TObs, TAct>`, `IEnv`, `Wrapper` and the observation, action and reward wrapper bases, `StepResult`/`ResetResult`, `Info`, `Metadata`, `RenderResult`, every Gymnasium error |
| Spaces | `Box`, `Discrete`, `MultiBinary`, `MultiDiscrete`, `Tuple`, `Dict`, `Text`, `Sequence`, `Graph`, `OneOf`, and `SpaceUtils` (flatten, unflatten, flatdim) |
| Registry | `Gymnasium.Make`, `Gymnasium.MakeVec`, `Gymnasium.Register`, `Gymnasium.Spec`, `Gymnasium.PprintRegistry`; constructor arguments by Python name, from an anonymous object, a dictionary or a generated options record |
| Wrappers | Every Gymnasium wrapper but `AtariPreprocessing` and the JAX/PyTorch conversions: `TimeLimit`, `Autoreset`, `RecordEpisodeStatistics`, the observation, action and reward transforms (`ResizeObservation` over OpenCV's resize in C#, `FrameStackObservation`, `NormalizeObservation`, `ClipAction`, `NormalizeReward`, ...), `RecordVideo`, `HumanRendering`; each around an env of any type through `Make(id, wrappers: [...])` or `env.Wrap(...)` |
| Vector envs | `VectorEnv<TObs, TAct>`, `SyncVectorEnv` in every autoreset mode, `AsyncVectorEnv` on worker threads, every vector wrapper, `CartPoleVectorEnv` |
| Checkers | `EnvChecker.CheckEnv`, `PassiveChecker`, `EnvMatch` |
| Environments | [43 runnable IDs](#environment-ids) in six families. The Box2D, MuJoCo and JAX environment implementations run in C#. |
| Rendering | `rgb_array` images, `ansi` text where supported and `human` mode in an Avalonia or Windows Forms window. MuJoCo also supports depth and combined RGB and depth frames. |

Gym.NET draws MuJoCo frames in software. The [reference GPU measurements](https://github.com/SciSharp/Gym.NET/blob/master/tests/Gym.Tests.Parity/Baselines/mujoco_frames.json)
record the number of differing RGB pixels and depth values for each tested state. The environment manuals report
the counts at reset.

## Documentation

- [Documentation site](https://scisharp.github.io/Gym.NET/) with guides, the API reference and the environment gallery.
- [Performance](https://scisharp.github.io/Gym.NET/docs/performance.html) with sortable benchmarks and measurement details.
- [Getting started](https://github.com/SciSharp/Gym.NET/blob/master/docs/guides/getting_started.md): making envs,
  seeding, spaces, rendering, wrappers, vector envs.
- [Creating custom environments](https://github.com/SciSharp/Gym.NET/blob/master/docs/guides/creating_custom_environments.md):
  an `Env<TObs, TAct>`, its registration, and checking it.
- [Migrating from 0.2 to 1.0](https://github.com/SciSharp/Gym.NET/blob/master/docs/guides/migrating_to_1.0.md): the old
  calls and their replacements, and `Gym.Legacy` for code that cannot move yet.
- [Architecture](https://github.com/SciSharp/Gym.NET/blob/master/docs/architecture.md): the packages, and how Gym.NET
  is held to Gymnasium's behavior.
- [Development and testing](https://github.com/SciSharp/Gym.NET/blob/master/docs/guides/development_and_testing.md):
  building, the unit suite, and the live parity suite.

## Related projects

- [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) - the Python library whose API and behavior Gym.NET is held
  to; v1.4.0 is the pinned reference.
- [NumSharp](https://github.com/SciSharp/NumSharp) - the arrays and NumPy-exact random generators under every Gym.NET
  environment.
- [SciSharp STACK](https://scisharp.github.io/SciSharp/) - the ecosystem Gym.NET belongs to.

## A note on SixLabors.ImageSharp

Gym.NET depends on SixLabors.ImageSharp 2.1.13, the last release under the Apache-2.0 license. GitHub published five
advisories against it on 2026-10-07, which NuGet reports in your restore as NU1902/NU1903 (and which fail it under
`TreatWarningsAsErrors`). None of them is reachable through Gym.NET: it never encodes or decodes TIFF, never runs
histogram equalization, and decodes only its own embedded PNG assets. If you don't use ImageSharp yourself on untrusted
input, you can suppress them; the release notes list the five advisories and the `NuGetAuditSuppress` lines.

## License

Apache-2.0, every package. Gymnasium's environment assets are used under Gymnasium's MIT license; the sources Gym.NET
translates (Box2D, SDL_gfx, SDL_ttf, OpenCV's resize, CPython's difflib, json and math routines, pygame-ce's
anti-aliased lines), the score glyphs CarRacing records from pygame, and MuJoCo's font and compiled models are credited
in [THIRD-PARTY-NOTICES.md](https://github.com/SciSharp/Gym.NET/blob/master/THIRD-PARTY-NOTICES.md), which every
package carries.
