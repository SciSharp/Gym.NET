---
uid: api-index
---

# Gym.NET API reference

DocFX builds this reference from the public declarations and XML comments in the five Gym.NET packages.
Start with @Gym.Gymnasium to create an environment by id.

| Namespace | Holds |
|---|---|
| @Gym | `Gymnasium`, the facade: `Make`, `MakeVec`, `Register`, `Spec`, `PprintRegistry`, `HumanViewerFactory` |
| @Gym.Envs | `Env<TObs, TAct>`, `IEnv`, the wrapper bases, `Info`, `Metadata`, `RenderResult`, `RenderModes` |
| @Gym.Envs.Registration | `EnvSpec`, `EnvRegistry`, `EnvCreator`, `WrapperSpec`, `VectorizeMode` |
| @Gym.Spaces | `Box`, `Discrete`, `MultiBinary`, `MultiDiscrete`, `Tuple`, `Dict`, `Text`, `Sequence`, `Graph`, `OneOf`, `Spaces`, `SpaceUtils` |
| @Gym.Observations | `StepResult<TObs>`, `ResetResult<TObs>` |
| @Gym.Vector | `VectorEnv<TObs, TAct>`, `SyncVectorEnv`, `AsyncVectorEnv`, `AutoresetMode`, the vector wrapper bases |
| @Gym.Wrappers | `TimeLimit`, `RecordEpisodeStatistics`, `NormalizeObservation`, `RecordVideo` and other single-environment wrappers |
| @Gym.Wrappers.Vector | Wrappers for batched observations, actions, rewards and episode statistics |
| @Gym.Utils | Seeding, environment checkers, video and performance utilities |
| @Gym.Exceptions | Gymnasium exceptions, including `ResetNeeded` and `InvalidAction` |
| @Gym.Legacy | Adapters for the pre-0.26 step API |
| @Gym.Environments.Envs.Classic | CartPole, MountainCar, Pendulum, Acrobot |
| @Gym.Environments.Envs.Box2D | LunarLander, BipedalWalker, CarRacing |
| @Gym.Environments.Envs.ToyText | Blackjack, FrozenLake, CliffWalking, Taxi |
| @Gym.Environments.Envs.MuJoCo | The MuJoCo v4 and v5 environments, including the Pusher-v4 compatibility stub |
| @Gym.Environments.Envs.Phys2d | JAX-style CartPole and Pendulum, including their vector environments |
| @Gym.Environments.Envs.Tabular | JAX-style Blackjack and CliffWalking |
| @Gym.Experimental.Functional | `FuncEnv` and function transforms |
| @Gym.Box2D | The managed Box2D engine |
| @Gym.MuJoCo | The managed MuJoCo engine |
| @Gym.Rendering | The pygame-compatible rasterizer: `Surface`, `Draw`, `GfxDraw`, `Transform`, `ImageIO` |
| @Gym.Rendering.Avalonia | Cross-platform viewer and plot windows |
| @Gym.Rendering.WinForm | Windows Forms viewer and plot windows |

The [getting started guide](../../guides/getting_started.md) walks through the same types with runnable examples.
