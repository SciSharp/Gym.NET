# Development and testing

[Documentation index](../README.md)

How to build Gym.NET, run its two test suites, and add to them. The rules for contributors' code are in the
repository's [CLAUDE.md](https://github.com/SciSharp/Gym.NET/blob/master/CLAUDE.md); the parity suite's own guide is
[tests/Gym.Tests.Parity/CLAUDE.md](https://github.com/SciSharp/Gym.NET/blob/master/tests/Gym.Tests.Parity/CLAUDE.md).

## Prerequisites

- Use Windows for the full solution and the unit suite. For the cross-platform replay, build the parity project directly.
- The .NET 11 SDK (11.0.100 or later) with the .NET 8 and .NET 10 runtimes: the libraries target `net8.0`, `net10.0`
  and `net11.0`, the unit tests and the Windows Forms viewer the three `-windows` forms. The .NET 10 SDK builds and tests
  `net8.0` and `net10.0` alone, since `net11.0` joins only on an SDK that can build it (decision D24), and a release
  build (`-p:ContinuousIntegrationBuild=true`) refuses such an SDK (`GYMNET0011`, `Directory.Build.targets`).
- The live parity suite needs the Gymnasium submodule. Initialize it from the repository root.

  ```sh
  git submodule update --init refs/Gymnasium
  ```

  `refs/Gymnasium` is Gymnasium v1.4.0 (`8ba8c3a6`). The default build uses NumSharp 0.81.0 from NuGet.
  Only the optional `-p:NumSharpSource=Submodule` build needs `git submodule update --init refs/NumSharp`.
  Its pinned checkout is v0.80.0.
- For the parity suite only: Python 3.12 with NumPy 2.4.2, pygame-ce 2.5.8, Box2D 2.3.10, OpenCV 4.13.0, MuJoCo
  4.0.0, and JAX 0.12.1 with Flax 0.12.12 for the tabular and phys2d JAX envs: the stack pinned in
  `tools/parity/manifest.json`. The phys2d cells also need an x86-64 CPU with FMA (and, for their vector envs, AVX2
  without AVX-512), where XLA compiles the programs Gym.NET reproduces; elsewhere they report Inconclusive.
  `pwsh tools/parity/setup_venv.ps1` (or `bash tools/parity/setup_venv.sh`) creates it in `tools/parity/.venv`, where
  the suite finds it. A venv made before the MuJoCo envs (2026-11-12) lacks `mujoco`, and one made before the tabular
  envs (2026-11-23) lacks `jax` and `flax`; the stack check then fails every cell: run the script again.
- Set `AVALONIA_TELEMETRY_OPTOUT=1`: building the Avalonia projects otherwise sends Avalonia's build telemetry.

## Build

```sh
dotnet build Gym.NET.sln -c Debug
dotnet build Gym.NET.sln -c Release
```

The solution holds the five packaged libraries (`src/Gym`, `src/Gym.Rendering`, `src/Gym.Environments`,
`src/Gym.Rendering.Avalonia`, `src/Gym.Rendering.WinForm`), the source generator (`src/Gym.SourceGenerators`), the test
projects and all 25 example projects. Building the libraries also packs them (`GeneratePackageOnBuild`): a release build is
`dotnet build src/<project>/<project>.csproj -c Release -p:ContinuousIntegrationBuild=true -p:PackageOutputPath=<folder>`
for each of the five. Build rather than `dotnet pack`: with `GeneratePackageOnBuild` the Pack target skips the build, so
`dotnet pack` on a fresh clone stops with NU5026, the DLLs to pack not existing yet.

## The unit suite: tests/Gym.Tests

MSTest, headless, no Python. It holds Gymnasium's own pytest files rewritten in C# under `tests/Gym.Tests/Gymnasium`
(one file per Python file, `test_core.py` → `TestCore.cs`), plus Gym.NET's own tests.

```sh
# The gate: everything except the viewer tests, which open windows, and the known gaps
dotnet test tests/Gym.Tests/Gym.Tests.csproj --filter "FullyQualifiedName!~AvaloniaEnv&FullyQualifiedName!~WinFormEnv&TestCategory!=OpenBugs"

# One framework, one class, one test
dotnet test tests/Gym.Tests/Gym.Tests.csproj -f net10.0-windows --filter "FullyQualifiedName~ToyTextTests"
dotnet test tests/Gym.Tests/Gym.Tests.csproj --filter "FullyQualifiedName~TestMake.TestMakeWithEnvSpecLevels"
```

`-f net10.0` (without `-windows`) matches no target framework of the unit project and silently runs nothing.

## The parity suite: tests/Gym.Tests.Parity

The suite embeds CPython through pythonnet, imports Gymnasium from `refs/Gymnasium`, and runs both libraries side by
side with the same seeds and actions. Each cell compares dtypes, shapes and bytes of arrays, IEEE-754 bits of floats,
info keys in order, exception types and messages, the PCG64 generator state, and `rgb_array` frames pixel for pixel.
MuJoCo rendering is an exception. The frame tests count differing RGB pixels and depth values against a
[per-state baseline](https://github.com/SciSharp/Gym.NET/blob/master/tests/Gym.Tests.Parity/Baselines/mujoco_frames.json)
plus the variation measured across renders on the reference GPU. These tests report `Inconclusive` if the GPU or
driver differs. Trajectory checks still run without that GPU.

```sh
# The gate
dotnet test tests/Gym.Tests.Parity/Gym.Tests.Parity.csproj --filter "TestCategory!=OpenBugs"

# The known gaps, each printing its first divergence from Gymnasium
dotnet test tests/Gym.Tests.Parity/Gym.Tests.Parity.csproj --filter "TestCategory=OpenBugs" --logger "console;verbosity=detailed"

# The recorded trajectories, replayed without Python (what the Linux CI job runs)
dotnet test tests/Gym.Tests.Parity/Gym.Tests.Parity.csproj --filter "TestCategory=Golden"
```

- **Goldens** (`tests/Golden`): trajectories and frames the live cells verified, recorded with
  `GYMNET_PARITY_RECORD=1` and replayed without Python, so machines without the stack still check the envs.
- **The reverse bridge** (`tests/Gym.Tests.Parity/Bridge`): Gym.NET's envs exposed to Python as Gymnasium envs, so
  Gymnasium's own `check_env` and `check_environments_match` run on them.
- **Failed frames** write `python.png`, `dotnet.png` and `diff.png` to the test results (or `GYMNET_PARITY_ARTIFACTS`).

## Known gaps: [OpenBugs]

A test Gym.NET does not pass yet carries `[OpenBugs("id")]`, NumSharp's convention: the gated runs exclude it, and a
plain `dotnet test` includes it, so a run on the reference stack can fail. The id names the reason: `N-x` a NumSharp gap (docs/plans/COMPLETION_PLAN.md §7;
N-1 to N-4 closed with NumSharp 0.81.0), `DR-xx` a documented divergence such as DR-46's Intel IPP bilinear, `B-xx` the
defect register of the port plan.
The expectation is always Gymnasium's answer, never today's output: when the gap closes, the test passes, and the
attribute is removed so it becomes part of the gate. A deliberate, documented deviation is not an open bug; it is a
gated test that pins the deviation.

## The name inventory

`tests/Gym.Tests/Gymnasium/inventory.expected-missing.txt` lists every public Gymnasium name Gym.NET has no counterpart
for yet, each with its reason. A test fails when a listed name appears (remove the line) or an unlisted one is missing,
so the list only shrinks.

## Writing code here

- Every member is documented with what it does, what it costs and its footguns: each parameter, return value and
  exception. A member based on Gymnasium's source links it as a pinned permalink in `<remarks>`, for example
  `Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/core.py#L28">gymnasium/core.py</see>.`
  The docs describe Gym.NET's own members in its own voice.
- Exceptions: Python's built-ins come from NumSharp (`ValueError`, `TypeError`, `KeyError`, `AssertionError`),
  Gymnasium's from `Gym.Exceptions`; messages are Gymnasium's, verbatim.
- Rewards are `double` everywhere.
- Arrays are disposed by whoever owns them. NumSharp's analyzer reports an array created and dropped (`NDW012`);
  `Gym.Rendering` and `Gym.Tests.Parity` treat warnings as errors, so there it fails the build.
- A behavior change comes with a live parity cell that compares it with Gymnasium, and a new comparison rule in the
  harness with a self-test that plants a defect and checks it is caught (`Tests/Harness/HarnessSelfTests.cs`).

## CI

[CI](https://github.com/SciSharp/Gym.NET/blob/master/.github/workflows/ci.yml) runs on pull requests, pushes to
`master` and `journey1`, and manual dispatch. The Windows job builds and runs the headless unit gate in Debug and
Release, then runs live parity in Release. Ubuntu builds the parity project and replays the goldens without Python.

## Documentation

Build the source generator first so DocFX can resolve generated types. The
[site workflow](https://github.com/SciSharp/Gym.NET/blob/master/.github/workflows/docs.yml) uses DocFX 2.78.4.
On Linux or macOS, run `export EnableWindowsTargeting=true` first so the WinForms project can restore.

```sh
dotnet tool install -g docfx --version 2.78.4
dotnet build src/Gym.SourceGenerators/Gym.SourceGenerators.csproj -c Release
docfx docs/docfx.json
python tools/docs/check_site.py
```

DocFX enables Windows targeting so the Linux site build can include the WinForms viewer. The metadata build
skips NU1701 for the viewer's older ScottPlot dependencies. Regular project restores still report these warnings.
The site checker scans `docs/website-src/_site` for broken internal links, missing media, duplicate anchors
and invalid API links. On Windows, run the environment fact checks and compiled examples with
`dotnet test tests/Gym.Tests/Gym.Tests.csproj -f net10.0-windows --filter "FullyQualifiedName~Gym.Tests.Docs.|FullyQualifiedName~Gym.Docs.EnvPageSamples"`.
