# Gym.Tests.Parity: Gym.NET against live Gymnasium, byte for byte

This project runs **real CPython, NumPy and Gymnasium inside the test process** (through pythonnet) and compares Gym.NET
with them bit for bit and pixel for pixel. Gymnasium is imported from the `refs/Gymnasium` submodule, so the oracle is
exactly the pinned commit, and it computes its answer **now**, for the same seed and the same actions, with nothing
serialized in between.

It is the live half of the parity strategy in [docs/plans/GYM_PARITY_INTEROP_TESTING.md](../../docs/plans/GYM_PARITY_INTEROP_TESTING.md),
modelled on NumSharp's `test/NumSharp.Tests.Interop` (whose `CLAUDE.md` it follows closely).

> **The claim a passing cell makes:** for the same inputs, seed and actions, Gym.NET produced the same dtypes, shapes
> and bytes as Gymnasium (arrays), the same IEEE-754 bits (floats), the same values (integers, booleans, strings), the
> same info keys in the same order, the same exceptions (type mapped per port plan §3.4, message verbatim), the same
> PCG64 generator state after the call, and the same `rgb_array` pixels.

---

## 1. Running

Prerequisites: the reference stack of [`tools/parity/manifest.json`](../../tools/parity/manifest.json) (Python 3.12,
NumPy 2.4.2, pygame-ce 2.5.8 with SDL 2.32.10, Box2D 2.3.10, OpenCV 4.13.0, MuJoCo 4.0.0, and JAX 0.12.1 with jaxlib
0.12.1 and Flax 0.12.12 for the tabular and phys2d JAX envs, DR-122) and the submodules (`git submodule update --init refs/Gymnasium
refs/NumSharp`, not `--recursive`). Either install the stack into an interpreter on `PATH`, or create the venv the suite
finds on its own. An interpreter set up before the MuJoCo envs (2026-11-12) lacks `mujoco==4.0.0`, and one set up before
the tabular envs (2026-11-23) lacks `jax` and `flax`; the stack check then fails every cell: rerun the setup script, or
`pip install -r tools/parity/requirements.txt`.

```bash
pwsh tools/parity/setup_venv.ps1          # Windows; creates tools/parity/.venv (gitignored)
bash tools/parity/setup_venv.sh           # Linux / macOS (needs a shared libpython3.12)
```

```bash
export AVALONIA_TELEMETRY_OPTOUT=1        # the solution's Avalonia projects ping telemetry otherwise

# The gate: every cell that must pass (what CI runs)
dotnet test tests/Gym.Tests.Parity/Gym.Tests.Parity.csproj --filter "TestCategory!=OpenBugs"

# The open gaps: every cell Gym.NET does not pass yet, each printing its first divergence
dotnet test tests/Gym.Tests.Parity/Gym.Tests.Parity.csproj --filter "TestCategory=OpenBugs" --logger "console;verbosity=detailed"

# One area
dotnet test tests/Gym.Tests.Parity/Gym.Tests.Parity.csproj -f net10.0 --filter "FullyQualifiedName~CartPoleLiveParityTests"

# The goldens, replayed without Python (what the Linux CI job runs; works with no stack and no refs/Gymnasium)
dotnet test tests/Gym.Tests.Parity/Gym.Tests.Parity.csproj --filter "TestCategory=Golden"

# Record (or re-record) the goldens from the live cells that verify them; unchanged goldens are left untouched
GYMNET_PARITY_RECORD=1 dotnet test tests/Gym.Tests.Parity/Gym.Tests.Parity.csproj -f net10.0 --filter "FullyQualifiedName~GoldenLiveTests"

# Only some cases (a data row's name holds its key): the MuJoCo goldens, with Gym.NET's frames (DR-71)
GYMNET_PARITY_RECORD=1 dotnet test tests/Gym.Tests.Parity/Gym.Tests.Parity.csproj -f net10.0 --filter "FullyQualifiedName~GoldenLiveTests&Name~mujoco"

# Re-record the MuJoCo frame cells' baseline after a deliberate change to the renderer (the reference GPU only)
GYMNET_PARITY_RECORD_BASELINE=1 dotnet test tests/Gym.Tests.Parity/Gym.Tests.Parity.csproj -f net10.0 --filter "FullyQualifiedName~MujocoFrameLiveParityTests"
```

A plain `dotnet test` (also `dotnet test Gym.NET.sln`) runs the open gaps too, and they fail: that is NumSharp's
convention for `[OpenBugs]`, and the reason gated runs pass the filter. Do **not** move the filter into a `.runsettings`
file: a runsettings `TestCaseFilter` is combined with the command line's `--filter`, so
`--filter "TestCategory=OpenBugs"` would then silently run nothing (measured).

| Variable | Default | Effect |
|---|---|---|
| `PYTHONNET_PYDLL` | discovered | The Python shared library to embed (the base `python312.dll`, also with a venv) |
| `GYMNET_PARITY_VENV` | `tools/parity/.venv` when it exists | The venv whose interpreter is probed for `sys.path`; a broken configured venv fails, it never falls back |
| `GYMNET_PYTHONNET_REQUIRE_ENGINE` | `1` | `0`: no Python means Inconclusive instead of failure |
| `GYMNET_PARITY_ALLOW_STACK_DRIFT` | `0` | `1`: a stack that differs from the manifest no longer fails every test; only `Stack_MatchesTheManifest` reports Inconclusive |
| `GYMNET_PARITY_ARTIFACTS` | the test results directory | Where failed frame comparisons (and every MuJoCo frame cell's measurement) write `python.png`, `dotnet.png`, `diff.png`, `stats.txt`; under a set root, in a folder per target framework (`net10.0/parity/...`), since the frameworks of one `dotnet test` run in parallel |
| `GYMNET_PARITY_RECORD` | unset | `1`: the live golden cells (`GoldenLiveTests`) write what they verified into `tests/Golden` |
| `GYMNET_PARITY_RECORD_BASELINE` | unset | `1`: the MuJoCo frame cells (`MujocoFrameLiveParityTests`) write what they measure, and Gymnasium's render-to-render noise, into `Baselines/mujoco_frames.json` instead of gating on it |

The first thing every run prints (test `Stack_MatchesTheManifest`) is the stack it ran on, including the Gymnasium commit,
where `gymnasium` and `numpy` were imported from, and whether `refs/Gymnasium` has local modifications.

The parity audit ([docs/plans/GYMNASIUM_PARITY_AUDIT.md](../../docs/plans/GYMNASIUM_PARITY_AUDIT.md)) is built from this suite's
results and the unit suite's: run both without the OpenBugs filter with a TRX logger, then
`python tools/parity/audit/parity_matrix.py unit.trx parity.trx` tabulates every result by env and criterion (the audit's
§9 has the commands). A new cell lands in the right column when its class, method or data row names its env.

---

## 2. The moving parts

| Piece | File | Role |
|---|---|---|
| `GymPythonSession` | `Session/GymPythonSession.cs` | One embedded CPython per process (`[AssemblyInitialize]`/`[AssemblyCleanup]`; CPython cannot re-initialize). Discovers Python (`Session/PythonDiscovery.cs`), fixes the process state through the C runtime (`Session/NativeEnvironment.cs`), runs the bootstrap snippet (`refs/Gymnasium` first on `sys.path`), reads the live stack through the tree and checks it against the manifest (`Session/StackManifest.cs`). |
| `PythonRuntime` | `Interop/PythonRuntime.cs` | The pythonic skill's backend: `Initialize`/`Shutdown` (once per process), `Run` (every Python-touching body holds the GIL through it), cached `Import` (never dispose a module handle), `Builtins`, `PythonInteropException`. |
| `Python` | `Interop/Pythonic.cs` | **The pythonic tree**: `Python.gymnasium.make(...)`, `Python.gymnasium.Env.step(env, a)`, `Python.gymnasium.spaces.Discrete(4, seed: 0)`, `Python.gymnasium.spaces.space.Space.sample(space)`, `Python.numpy.random.Generator.uniform(g, ...)`, `Python.pygame.gfxdraw.aapolygon(...)`. One row per fixed Python call; object members are nested classes taking the object; `evalStmts` runs a multi-statement snippet. |
| `ParityTestBase` | `Session/ParityTestBase.cs` | Base class of every cell: requires the session, runs NumSharp's **leak gate** (`Session/LeakGate.cs`) after every test, `SkipUnless`, `SkipOffReferencePlatform`. |
| `ValueFacts` | `Oracle/ValueFacts.cs` | The side-neutral description both halves reduce to: from Python via `FromPython` (arrays through NumSharp's `ToNDArray` import, scalars through NumPy's own `dtype.str`/`int()`, dtypes as their `dtype.str`), from .NET via `ValueFacts.Of` (NDArray bytes through NumSharp's own `data.tobytes`, never through the bridge). `SessionTests.ByteReaders_*` pin both directions against NumPy's own `tobytes()`. |
| `ByteContract` | `Oracle/ByteContract.cs` | The comparer: every difference with both values, their bits, the ulp distance, the element index; exceptions by mapped type (`Oracle/Outcome.cs`, `ExceptionMap`) and message. |
| `Outcome.CapturePython`, `PyRef`, `PyConvert` | `Oracle/Outcome.cs`, `Interop/PyRef.cs`, `Oracle/PyConvert.cs` | Run a tree call under the GIL and describe its result or its exception; hold a Python object across calls (released under the GIL); convert CLR arguments (`None`, ints of any width, floats, strings, `NDArray` as `ToNumpyCopy`, dicts, lists, tuples). |
| `PyGymEnv` | `Oracle/PyGymEnv.cs` | A live Gymnasium env (`gymnasium.make(...)`, optionally `.unwrapped`), driven through the tree; the `cartpole_balance` policy (Python's float64 arithmetic) and Gymnasium's own `lunar_lander.heuristic`. |
| `GymPair` | `Pair/GymPair.cs` | The lockstep runner (plan §5): same seed, same actions (`Pair/ParityAction.cs`), every call verified in a fixed field order, first divergence thrown as `ParityException` (`Pair/Divergence.cs`). |
| `IDotNetEnv`, `GymNetEnv` | `Pair/IDotNetEnv.cs`, `Pair/GymNetEnv.cs` | The .NET half. `GymNetEnv` drives any Gym.NET env, bare or wrapped, through `IEnv`, Gymnasium's own contract (5-tuple, float64 reward, `(obs, info)` resets), so nothing is adapted; attributes go through the unwrapped env by Python name (`PyAttributes`). |
| Action sources | `Pair/ActionSources.cs` | Open-loop, a Python policy on Gymnasium's own observations, or seeded sampling on both sides (samples compared before each step). |
| `RngFacts`, `GeneratorProbe` | `Oracle/RngFacts.cs`, `Oracle/GeneratorProbe.cs` | A NumSharp `Generator`'s PCG64 state in NumPy's `bit_generator.state` shape; finds the generator of a Gym.NET env or space. |
| `FrameDiff` | `Frames/FrameDiff.cs` | Pixel parity (plan §6): differing pixels, bounding box, max channel delta, delta histogram, and PNG artifacts. |
| `MujocoFrameBaseline` | `Frames/MujocoFrameBaseline.cs`, `Baselines/mujoco_frames.json` | The MuJoCo frame cells' bar (DR-71): per id, mode and state, the pixels (or depth values) Gym.NET's frame differed in when recorded, the largest delta, Gymnasium's own render-to-render noise, and the GPU (`GL_RENDERER`, `GL_VERSION`) it was recorded on. |
| `MujocoGpuProbe` | `Frames/MujocoGpuProbe.cs` | Whether Gymnasium can draw MuJoCo frames in this process, and on which GPU: once per process, it builds Gymnasium's own `OffScreenViewer` over a one-geom model and reads `GL_RENDERER \| GL_VERSION`. Every cell that lets Gymnasium draw MuJoCo frames asks it before Gymnasium's first render (`RequireGpu` for the cells gated on the baseline, `RequireRendering` for the goldens' live cells), so a machine without a GPU, such as CI's runner, reports them Inconclusive instead of failing inside Gymnasium's `render()`. |
| `CartPoleReference` | `Reference/CartPoleReference.cs` | A test-local float64 transcription of `cartpole.py`: the harness's positive control, and with a knob its negative controls. Not product code. |
| Golden catalog | `Golden/GoldenCatalog.cs`, `Golden/GoldenCase.cs` | Plan §9's one case catalog (DR-04): each `GoldenCase` (id, kwargs, seed, actions, steps, frames, state attribute, the .NET factory) drives a live cell (`GoldenLiveTests`), its recording, and its Python-free replay (`GoldenReplayTests`, category `Golden`). |
| Recording and replay | `Golden/GoldenRecorder.cs`, `Golden/GoldenAssert.cs`, `Golden/GoldenStore.cs`, `Golden/GoldenTrajectory.cs`, `Golden/GoldenCodec.cs` | `GymPair.Recorder` receives each call and frame **after** it was verified; `GoldenStore` writes `tests/Golden/<suite>/<case>.jsonl.gz` and PNG frames only when their content changed, atomically (a MuJoCo case sets `RecordsGymNetFrames`, and its pair `MeasureFrames`: its frames are Gym.NET's own, measured against Gymnasium's and replayed bit for bit, DR-71); `GoldenAssert.Replay` drives the .NET env through the recording (recorded actions, or re-sampled and checked for a sampled case) with the same `ByteContract`, and refuses a stale golden (other case parameters, or another Gymnasium commit than the manifest pins). Format: `tests/Golden/README.md`. |
| `[OpenBugs]` | `OpenBugsAttribute.cs` | NumSharp's category for known gaps, with the port plan's defect ids attached. |
| `ReverseBridge`, `BridgedEnv` | `Bridge/ReverseBridge.cs`, `Bridge/BridgedEnv.cs` | The reverse bridge (plan §8, P3.5): Gym.NET envs as Gymnasium envs, so Gymnasium's own tools run on them. A `GymNetShim(gymnasium.Env)` snippet class, subclassed per .NET env class and named after it (`CartPoleEnv`), delegates every call to a `BridgedEnv`; `ReverseBridge.Spec` mirrors a Gym.NET spec with that class as its entry point, so `gymnasium.make(spec)` builds Gymnasium's stack over a Gym.NET env. Spaces mirror as the Gymnasium spaces they equal (`Box`, `Discrete`, `Tuple`, `Dict`); observations cross as zero-copy views (`PyConvert.ToPythonShared`), and so do infos, except their 0-d arrays, which cross as the NumPy scalars they stand for (`np.float64(...)`, DR-08: `data_equivalence` compares types); the PCG64 state is mirrored into a NumPy generator after every call; Gym.NET's exceptions are raised as the Python types they stand for (`ExceptionMap.PythonTypeFor`) and its warnings warned in Python (`BridgeCalls`). The bridge owns every .NET env built through it. |

---

## 3. Recipes

### A direct cell (a space, a function)

```csharp
[TestMethod]
public void Sample_MatchesGymnasium() {
    using PyRef python = PyRef.Of(() => Python.gymnasium.spaces.Discrete(4, seed: 0));   // live Gymnasium object
    var dotnet = new Discrete(4, seed: 0);                                                // Gym.NET object
    for (int i = 1; i <= 10; i++)
        ByteContract.AssertSame($"Discrete(4, seed=0).sample() #{i}",
            Outcome.CapturePython(() => Python.gymnasium.spaces.space.Space.sample(python.Object)),  // Gymnasium, described
            Outcome.Capture(() => dotnet.Sample()));                                                // Gym.NET, described, disposed
    ByteContract.AssertSame("generator state",
        RngFacts.OfPythonSpace(python.Object),               // space.np_random.bit_generator.state
        Outcome.Returned(GeneratorProbe.StateOf(dotnet)));
}
```

A Python argument is built through the tree (`Python.numpy.int64(6)`), converted by `PyConvert.ToPython` (plain CLR
values), or crossed from the very NumSharp array the .NET side receives (`point.ToNumpyCopy()`), so both sides get
identical bits. A call the tree lacks gets a row in `Interop/Pythonic.cs` (Python spelling, XML docs, the caller owns
the returned `PyObject`), not a string: only a multi-statement program goes through `Python.evalStmts`.

### A lockstep cell (an env)

```csharp
using var pair = new GymPair(PyGymEnv.Make("CartPole-v1"),               // gymnasium.make(...).unwrapped
                             new GymNetEnv(new CartPoleEnv()),               // any IEnv, bare or wrapped
                             stateAttribute: "state");                     // also compare the float64 state
PairRun run = pair.Run(seed, ActionSources.Policy("cartpole_balance"), maxSteps: 500, frameEvery: 0);
```

State injection (one step of dynamics, isolated from reset and the generator): `pair.InjectState("state", 0.01, -0.02,
0.03, 0.04)` then `pair.Step(ParityAction.Discrete(1))`. Frames: `PyGymEnv.Make(..., renderMode: "rgb_array")`, a Gym.NET env
built with `renderMode: "rgb_array"` (the render mode is fixed at construction, as in Gymnasium), and
`pair.CompareFrame("label")`. A wrapper stack: `PyGymEnv.Make(id, viaMake: true)` keeps `make`'s stack, compared with
Gym.NET's `Gymnasium.Make(id)` (`new GymNetEnv(Gymnasium.Make("CartPole-v1"))`), `PassiveEnvChecker` included.

### A golden case (a trajectory that also replays without Python)

Add a `GoldenCase` to `Golden/GoldenCatalog.cs`; the live cell, its recording and its replay come with it:

```csharp
new GoldenCase {
    Suite = "classic_control", Name = "CartPole-v1.policy.seed0", EnvId = "CartPole-v1", Seed = 0,
    Actions = new GoldenActions.Policy("cartpole_balance"),    // or Sampled(seed), Constant(action)
    MaxSteps = 500, FrameEvery = 100, StateAttribute = "state",
    PlatformDependence = "CartPole's cos/sin",                 // strict on the reference platform only
    CreateDotNet = renderMode => new GymNetEnv(new CartPoleEnv(renderMode: renderMode)),
},
```

A case whose id differs from another only in its registration (CartPole-v0, CartPole-v1's class with a 200-step
limit) sets `ViaMake = true` and builds its .NET side with `Gymnasium.Make(id, ...)`: both sides then run `make`'s
stack, and the golden records the truncation instead of the unwrapped dynamics another case already holds.

Then record it with `GYMNET_PARITY_RECORD=1` (§1) and commit `tests/Golden/<suite>/<name>.jsonl.gz` with its frame
directory. Changing a case's parameters, or re-pinning Gymnasium, makes its golden stale: the replay fails with the
re-record command instead of comparing against another trajectory.

### A Gymnasium tool on a Gym.NET env (the reverse bridge)

```csharp
using var bridge = new ReverseBridge();                                    // owns every .NET env built through it
using PyRef shim = PyRef.Of(() => {
    using PyObject spec = bridge.Spec(Gymnasium.Spec("CartPole-v1"));      // a Gymnasium EnvSpec over the Gym.NET env
    return Python.gymnasium.make(spec, render_mode: "rgb_array");         // Gymnasium's own stack over it
});
Outcome verdict = Outcome.CapturePython(() =>
    Python.gymnasium.utils.env_match.check_environments_match(python.Object, shim.Object, 200, seed));
```

`bridge.Shim(typeof(CartPoleEnv), kwargs)` builds a bare one (no spec, no wrappers); a `create` delegate plants a defect
(`env.Tau = 0.03`). Hold the tool's verdict on the bridged env to its verdict on Gymnasium's own env, and require that
reference to be the expected one first (two equal failures pass any comparison). Both outcomes are Python's, so wrap
the bridged one in `ReverseBridge.AsBridgedSide` (its exception type in .NET spelling, as `ByteContract` expects on the right). Human
mode needs `Gymnasium.HumanViewerFactory = NullEnvViewer.Factory` for the cell.

### Errors

`Outcome` carries exceptions as data, so an error is a compared outcome, not a test failure (`ZeroDivisionError` maps to
`System.DivideByZeroException`, as `OverflowError` maps to `System.OverflowException`):
`Outcome.CapturePython(() => Python.gymnasium.utils.seeding.np_random(seed))` (with `seed` a `PyInt` of -1) against
`Outcome.Capture(() => Seeding.NpRandom(-1))` passes when Gym.NET throws `Gym.Exceptions.Error` with Gymnasium's message. `ExceptionMap` holds the port plan's §3.4 mapping
(`ValueError` → `NumSharp.ValueError`, `gymnasium.error.X` → `Gym.Exceptions.X`, `AssertionError` →
`NumSharp.AssertionError`, `OverflowError` → `NumSharp.OverflowError`, `ZeroDivisionError` →
`NumSharp.ZeroDivisionError`, `NotImplementedError` → `NumSharp.NotImplementedError`): since NumSharp 0.81.0 every Python
and NumPy exception is NumSharp's own class (DR-76), where 0.80.0 threw .NET's `OverflowException` and
`DivideByZeroException` and lacked `NotImplementedError` and `ImportError` (N-3, closed).

---

## 4. Rules

- **MuJoCo's frames are the one measured exception, closing family by family** (DR-71, DR-98): Gymnasium's carry its
  GPU's own rounding, which Gym.NET reproduces as it is measured, so `MujocoFrameLiveParityTests` gates each frame on its
  recorded baseline plus Gymnasium's render-to-render noise, on the reference GPU only; a family whose frames reach 0
  records 0 and is held to equality from then on (InvertedPendulum's and InvertedDoublePendulum's RGB frames since 2026-11-22). The MuJoCo goldens
  hold Gym.NET's own frames, replayed bit for bit, and are re-recorded with the baseline after each deliberate change
  to the renderer. Everything else, the MuJoCo trajectories included, stays byte-exact.
- **Byte-exact is the only default**; there is no tolerance (plan §12). The only equivalences are the ones NumSharp's
  model forces, all in `ByteContract`: a NumPy scalar equals a 0-d NumSharp array of the same dtype (NumSharp has no
  scalar types), and a Python `int` equals a .NET integer of any width with the same value (Python ints have no width).
  Rewards compare as float64 bits (`FieldPolicy.Float64Value`, plan §5), so a float32 reward still shows its ulp distance.
- **The expectation is always Gymnasium's**, never today's Gym.NET output. A cell Gym.NET fails today gets
  `[OpenBugs("B-xx", ...)]` with the ids from the port plan's defect register (Appendix B) or its workstreams (`F6`,
  `P2`); a cell that fails because of a NumSharp gap gets that gap's N-item from docs/plans/COMPLETION_PLAN.md §7
  (`[OpenBugs("N-1")]`, decision DR-01). Lifecycle, as in NumSharp: the port or the NumSharp release lands, the cell
  passes, **remove the attribute** so it becomes a gate. A deliberate, documented deviation is not an open bug.
- **Split a cell where only part diverges**, so the part that matches stays gated (`Contains_MatchesGymnasium` gated,
  `Contains_RequiresCastableDtypes_LikeGymnasium` open).
- **Pin libm-dependent cells to the reference platform** with `SkipOffReferencePlatform(...)` (CartPole's `cos`/`sin`):
  strict on `win-x64`, Inconclusive elsewhere (port plan §14.9).
- **The pythonic skill** (`refs/NumSharp/.claude/skills/pythonic`): Python is reached through the `Python.*` tree only;
  each fixed call is a facade row, an object's members a nested class taking the object, a multi-statement program an
  `evalStmts` snippet. Runtime-dispatched calls (type reflection, `dict.items()` walks) stay in `ValueFacts.FromPython`.
  Inside `Gym.Tests.Parity` the class `Python` shadows the `Python.Runtime` namespace: reach pythonnet types through a
  file-level `using Python.Runtime;`, and never name a member `Python` (it would shadow the tree in its class).
- **GIL discipline** (NumSharp's): every `PyObject` is created and disposed inside `PythonRuntime.Run` (or
  `Outcome.CapturePython`, `PyRef`, which take it themselves); tests keep NumSharp arrays and CLR values outside it. Spell
  chains with `using` locals: an inline `a(b(x))` leaks `b(x)`. Never dispose `PyObject.None` (pythonnet shares it
  process-wide; `PyConvert.ToPython(null)` gives an owned `None`) nor a module from `PythonRuntime.Import`.
- **Dispose every NDArray.** The project builds with warnings as errors, so NumSharp's ownership analyzer (NDW012) fails
  the build on an array that is created and dropped.
- **Test the harness before trusting it.** `Tests/Harness/HarnessSelfTests.cs` plants known defects and checks each is
  reported at the exact call and field (plan §11). A new comparison rule gets a self-test.

---

## 5. What the suite covers (2026-11-12)

| Area | Gated (must pass) | Open (`[OpenBugs]`) |
|---|---|---|
| Session | stack = manifest; Gymnasium from the submodule; deterministic interpreter; both byte readers agree with NumPy's `tobytes()` (export: a strided NumSharp view; import: strided NumPy views of 12 dtypes) | |
| Harness self-tests (§11) | faithful transcription passes 500 steps; `tau = 0.02f` at step 1 in the state; an extra draw at the reset through the generator alone; injected state without unseeded generators; one pixel off by one; info key order; float32 reward ulps; the leak gate; dtype width; the scalar rule; exception mapping; NumSharp's argument exceptions compared by NumPy's text (a live `AxisError`) | |
| Seeding | `Seeding.NpRandom` = `seeding.np_random` for 9 seeds (0 … `long.MaxValue`) and 2^100 + 7: reported seed and PCG64 state; 15 A.6 draw patterns value for value with the state after each; negative seeds raise `Error` with Gymnasium's message; the unseeded 128-bit seed rebuilds the generator in NumPy | |
| `Discrete` | samples (7 cases, `n` up to 2^40, negative and positive `start`) and generator state; masked samples; all-masked returns `start` without a draw; membership (15 candidates); `n`/`start`/dtype; `repr`, with and without `start`; `can_cast` in `contains`, shape `()` (B-03) and `n <= 0` validation (B-10), gated since P2.3 | |
| `Box` | bounds, their classification, dtype, shape, `is_bounded` (8 boxes: every bound category, float/int/uint dtypes); 5 samples and generator state for each × 4 seeds; membership; `can_cast` in `contains`, a list as a point and the double-precision bounds of a float64 box, gated since P2.2 | |
| `MultiBinary`, `MultiDiscrete`, `Tuple`, `Dict`, `Text`, `Sequence`, `Graph`, `OneOf` (`Tests/Spaces/SpaceSpec*.cs`, `SpaceDetailsLiveParityTests`) | a catalog of 84 spaces (this suite's 24, each composite alone, nested and over the simple spaces, plus Gymnasium's own test catalog `tests/spaces/utils.py`, `GymnasiumTestingSpaces`), each: `repr`, 5 seeded samples × 2 seeds with the generator state of the space and of every subspace (`_np_random`, never created by the check), `seed(int)`'s return and stream, own samples as members, `is_np_flattenable`, JSON round trip, `==`, `batch_space`'s `repr`, samples and state; 22 mask/probability cases, 17 refused samples, 26 seed forms (lists, nested lists, dicts, refused forms, `np.int64`, `True`), membership matrices of 8 spaces, `Graph.sample` with node/edge counts and masks, `Graph.contains` of 9 graphs, constructor errors, `MultiDiscrete` indexing | |
| `gymnasium.vector.utils` (`VectorUtilsLiveParityTests`) | `create_empty_array`, `concatenate` into it, `list(iterate(...))` over a batched sample, for the catalog's spaces; `iterate`'s refusals; `batch_differing_spaces` for 7 space types and 6 refused lists; `create_shared_memory`, three seeded samples written with `write_to_shared_memory` and `read_from_shared_memory` over the catalog (views, decoded texts, `OneOf` pairs, the dynamic-shape `TypeError`) | |
| `gymnasium.spaces.utils` (`SpaceUtilsLiveParityTests`) | `flatdim` and `flatten_space` (or their errors), `flatten` of 3 seeded samples, their membership in the flattened space, `unflatten` of each, over the catalog and 10 more flattening cases (a `OneOf` whose index needs a wider dtype, text inside a float tuple); `is_space_dtype_shape_equiv` against every space of the same type and one of each other type | |
| CartPole-v1 | reference transcription: 4 seeds × 500 steps, and through termination. **The port, byte for byte:** reset; 4 × 500-step episodes of the balancing policy and 5 random-action episodes, each past termination; `sutton_barto_reward`; semi-implicit Euler; `tau = 0.05`; 51 steps from an injected state; 17 reset-option cases (seeded and unseeded, `ValueError`/`OverflowError` messages, state and generator after a failed reset); 13 invalid actions and 3 pre-reset steps (`AssertionError` messages); the post-termination warning (text, category, count); frames at A.9's states, along 4 episodes, at 20 extreme states (clipped, Sint16-wrapped, quarter-turn snapped, and pygame's NaN/overflow errors) and before reset (`None`); observation and action spaces; metadata | |
| Rendering (`Gym.Rendering` vs pygame-ce 2.5.8) | `aapolygon`, `filled_polygon`, `aacircle`, `filled_circle` (150 random shapes each, clipping and translucency), `hline`/`vline`, compositions, Sint16 wrap-around polygons, CartPole's shapes, `transform.flip`, `Vector2.rotate_rad` bit for bit (NaN payloads included), pygame's argument errors | |
| Rasterizer of P7 (`PygameDrawLiveParityTests`, D4: Gym.NET's own code, behaviour derived from pygame; `aaline`/`aalines` translated from pygame-ce's `draw.c`, DR-37) | `draw.line` (600 lines: integer and float endpoints, both directions, to ±5,000 off-surface); `draw.rect` widths 0, 1 and -1 (600 rectangles across the edges, the clipped-sliver rule); `image.load` of every PNG the classic_control and toy_text envs load (RGB, alpha, size, per-pixel alpha flag); `image.frombytes` and its errors; blitting per-pixel alpha onto a frame (150 sources of every alpha, across the edges); `transform.scale` (157 size pairs, shrinking and growing) and its error; `transform.smoothscale` shrinking (150 random images on one or both axes, Pendulum's arrow at 26 sizes); `transform.flip` with alpha; every alpha byte compared; `draw.aaline` (300 random segments across the edges, 200 starting in (-1, 0) on their major axis, where the coverage exceeds 1 and pygame's cast keeps the low byte, and 60 of no length); `draw.aalines` (150 random polylines of 2 to 6 points, open and closed, and 100 open ones starting in (-1, 0)); a two-point polyline passes as either of pygame's outcomes of its read past the buffer (§6); P8's primitives, also black-box (D4): `draw.polygon` filled (500 polygons of 4 to 8 vertices and 400 triangles, pygame's own three-point path; clipped, flat, self-intersecting, sliver and far-off shapes), outlined at width 1 and not drawn (200), `draw.lines` at width 1 (200 open and closed polylines, million-pixel endpoints stepped from the closed form) and 40 far `draw.line`s, `draw.circle` filled (every radius 0 to 60 and 300 random, NaN centres and radii), the refusals of too few points | |
| MountainCar-v0, MountainCarContinuous-v0 (P4, one `MountainCarEnv`, DR-32) | resets (5 seeds); 200-step sampled episodes (3 seeds each mode, the continuous mode's float32 NEP 50 arithmetic); the momentum policy to the flag and 5 steps past it; `goal_velocity`; the continuous mode's forces of every dtype (float32/float64 inside and beyond the clamp, int, bool, two elements, NaN), NumPy's `IndexError`s and `math.pow`'s `OverflowError`; unsigned discrete actions (0 wraps, as NumPy's `action - 1`); 13 reset-option cases × 2 modes, seeded and unseeded; 12 invalid discrete actions (`AssertionError` texts); steps before reset (`AttributeError` naming each mode's class); 12 injected states × 2 modes; `None`, short and long states stepped and rendered (Python's `TypeError`/`ValueError`, NumPy's `IndexError`); render before reset; whole frames along episodes and at injected states (the hill pygame's own since DR-37); spaces with seeded samples; metadata; `repr` of the bare env and `make`'s stack; `make`'s stack through truncation (200, 999) | |
| Pendulum-v1 (P4) | resets; 200-step sampled episodes (3 seeds); torques of every dtype and value (float64, beyond the clamp, int, bool, two elements, NaN); NumPy's errors for 0-d and empty torques; step before reset; 14 reset-option cases (`x_init`/`y_init`, the generator's `high - low < 0` and `Range exceeds valid bounds`); 11 injected states; malformed states stepped and rendered; `g=9.81`; frames along 2 episodes (the arrow at every size and both mirrorings) and at injected states after a reset and after 5 torques each; the missing `state`/`last_u` render errors; spaces; metadata; `make`'s stack through truncation | |
| Acrobot-v1 (P4) | resets (the float32 state's NumPy float32 cos/sin); 500-step sampled episodes (3 seeds); the pumping policy through termination and past it; list-indexed actions (negative indices, NumPy integer scalars); 13 refused actions with Python's `TypeError`/`IndexError` texts, before and after reset; 10 reset-option cases; 8 injected states; malformed states (NumPy's `IndexError` in `_dsdt`, the broadcast `ValueError` in `rk4`, the assertion for `None`); `book_or_nips = 'nips'`; `torque_noise_max` (generator draws); frames along 2 episodes and at injected states, and `None` before reset; spaces; metadata; `make`'s stack through truncation | |
| FrozenLake-v1, FrozenLake8x8-v1 (P5) | the transition table `P` of 9 variants (both maps, solid ice, `success_rate`, `reward_schedule`, custom maps of 1x4, 3x3, 2x9 and 16x2); 120-step sampled episodes past termination (2 seeds per variant); actions as Python's dict lookup takes them (`True`, floats equal to a key, NumPy scalars) and refuses them (`KeyError`, `TypeError`), before and after reset; the `ansi` text after the reset and 25 steps, and the caption's `TypeError` after a float action; frames along episodes of every variant; `generate_random_map` (8 cases, redraws, `p` beyond [0, 1]); spaces; metadata; `desc` as NumPy's `S1` array; `make`'s stack through truncation (100, 200) | |
| CliffWalking-v1, CliffWalkingSlippery-v1 (P5) | the transition table, dry and slippery; 200-step sampled episodes (3 seeds each); a walk to the goal and on, and the cliff's -100; the dict lookup of actions; the `ansi` text before reset (`AttributeError`), after it, along episodes and with the agent at every cell; frames along episodes and at every one of the 48 cells; render before reset; spaces; metadata; `make`'s stack | |
| Taxi-v4 (P5) | the transition table dry, rainy and at `rainy_probability=0.6`, and `initial_state_distrib`; 200-step sampled episodes of 5 variants (fickle resets' extra draw, `fickle_step` after each); a scripted delivery with wrong pickups and dropoffs; the fickle passenger at every cell, destination and action, dry and rainy (`np_random.choice` draws); the dict lookup of actions; `encode`, `decode` and `action_mask` of every state; the `ansi` text at all 500 states and along episodes, the caption's `TypeError` after a float action; frames along episodes, at every seventh state, and with each of the 8 taxi sprites; a float move breaking the sprite lookup until an int move; render before reset; spaces; metadata; `desc`; `make`'s stack through truncation; `decode` beyond the grid: the bare assertion's empty message, gated since NumSharp 0.81.0 (N-1 closed) | |
| Blackjack-v1 (P5) | 150 sampled and 150 strategy games under each of 4 rule sets (`sab`, `natural`), the hands, the face-up card's face and its `np.str_` suit after every game; every reward rule on 12 injected hands, stick and hit; `draw_card`/`draw_hand` value for value with the generator's state (4 seeds); the module's hand functions over every hand of up to 3 cards, `cmp` with NaN; admitted actions and steps before reset; frames of 60 seeded games and of injected hands; render before reset; spaces (`Tuple` `repr` and samples); metadata; `make`'s stack (100 games); refused actions: the bare assertion's empty message, gated since NumSharp 0.81.0 (N-1 closed) | |
| tabular/CliffWalking-v0, tabular/Blackjack-v0 (`TabularCliffWalkingLiveParityTests`, `TabularBlackjackLiveParityTests`, DR-121…DR-123) | Gymnasium's JAX envs on JAX 0.12.1 against Gym.NET's C#, whose `JaxRandom` (threefry2x32, `PRNGKey`, `split`, `randint`, `choice`) and `JaxArray` (jit's x32 conversions, weak-type promotion, XLA's selects) stand in for JAX: `JaxRandom` against `jax.random` value for value (`PRNGKey` up to 2^63 - 1 and its `OverflowError` past it, `split` into 2 and 5 keys over 50 keys, `randint` over 200; `choice` through the module's card draws); the key and the state after every call of 8 sampled CliffWalking episodes (200 steps), 150 sampled and 150 strategy Blackjack games; CliffWalking's scripted walk to the goal and on from it, and the cliff's -100; every action form jit takes or refuses (27 for CliffWalking, 33 on 3 hands for Blackjack: int64 and uint64 wrapped, float64 rounded to float32, float16 rewards, bool, complex, NaN, too many elements, 0-d), each with JAX's arithmetic or error text; Python scalars through the untyped step (ints beyond int32: jit's `OverflowError`, after the key was split; `None`); every reward rule on injected hands (`natural`, `sutton_and_barto`), hands past their 21 slots (dropped writes, negative slots wrapping once); the module's functions called eagerly with JAX arrays; the jitted functional envs called directly (`initial`, `transition`, `observation`, `reward`, `terminal`; Blackjack's other params against the un-jitted `BlackjackFunctional`, since the jitted `reward` refuses explicit params with `TracerBoolConversionError`, pinned); seeds (int32 wrapping, 2^63's `OverflowError` after the reseed, a negative seed's `Error`, unseeded resets going on from the key); steps and renders before reset (`AttributeError` for `state`); `rgb_array` frames along episodes, at every CliffWalking cell and on injected Blackjack hands; render errors (`NotImplementedError` outside `rgb_array`, the closed render state's `TypeError`); `options` reaching the functional env's attributes, another keyword's `TypeError` (its class name Gym.NET's, a pinned deviation); spaces; both metadata dicts (Blackjack's misspelt `autoreseet-mode` included); `make`'s stacks (`OrderEnforcing` only) | |
| phys2d/CartPole-v0, phys2d/CartPole-v1, phys2d/Pendulum-v0 (`Phys2dCartPoleLiveParityTests`, `Phys2dPendulumLiveParityTests`, DR-150…DR-152) | Gymnasium's JAX phys2d envs and their vector envs on JAX 0.12.1 against Gym.NET's C#, whose `XlaMath` (XLA's float32 `sin`/`cos`, flush-to-zero, `MathF.FusedMultiplyAdd` where XLA's program fuses) stands in for XLA: the key and the float32 state after every call of 6 sampled CartPole episodes of 300 steps (on past the fall, the cart off the track), 4 balanced ones of 500, 8 sampled Pendulum episodes of 200 and one of 600 steps pumped over the top until the angle passes 50 radians; 40 CartPole action forms (the integers wrapped, float64 rounded or infinite, float16, bool, `sign(0)`'s no force, subnormals, ten complex actions computed in complex64 (DR-132: a fractional force, no force for `0.5 + 1j`, for an infinite imaginary part and where complex64's magnitude overflows), the arrays with dimensions, a complex one among them, and their `Cannot concatenate` error) and 28 Pendulum torque forms (float16's own products, the clip, a longer action's first entry, a `(1, 1)` action growing the state an axis and `float(reward)` failing after it, the 0-d and empty `IndexError`s, complex's `ValueError`), each followed by a step; Python scalars through the untyped step, complex ones included; seeds (int32 wrapping, 2^63's `OverflowError`, a negative seed's `Error`); steps and renders before reset; `rgb_array` frames along episodes and at 20 injected CartPole and 13 Pendulum states, each as float32 and as float64 (which `render_image` draws in float64), with pygame's errors for NaN and infinite ones; render errors; the jitted functional envs called directly, with the defaults compiled in and with traced params (5 CartPole and 6 Pendulum sets: `initial` for 40 keys each, the four step functions from 120 states (CartPole's with a complex action too, DR-132), angles spread to 1e30 through every range reduction, subnormals and the thresholds' edges); `options`, another keyword's `TypeError` (pinned as with the tabular envs); spaces; metadata (CartPole's single env without `autoreset_mode`, its vector env with it; Pendulum the other way round, and `make_vec`'s warning for it); `make`'s stacks through the time limits; the vector envs through `make_vec`'s default at batch sizes 1, 2, 3, 5, 8, 9, 12, 15, 16, 17, 32 and 65 (CartPole, around XLA's remainder rule, DR-152) and 1, 2, 3, 8, 13 and 33 (Pendulum), 250 steps each with the state, key, counters and pending autoresets after every call, CartPole's complex batches at 1, 2, 3, 5, 9, 12, 15, 17, 22, 33, 57 and 100 (60 steps each: the sizes where XLA's complex program places its remainder as the real one does, DR-132), truncations at 25, 30, 200 and never, the reset step that keeps the others' states, `None` and malformed batches, the render's `TypeError`. The single-env cells need an x86-64 CPU with FMA and the vector cells one like the reference (AVX2, no AVX-512); elsewhere they are Inconclusive. Gymnasium's two `ComplexWarning`s at CartPole's first complex step are pinned against Gym.NET's none (DR-133), and three complex actions whose speeds come out NaN are compared as NaN, the position, angle and key exact | |
| `jax.vmap` on the JAX functional envs (`JaxVmapLiveParityTests`, DR-134…DR-137) | Gymnasium's four functional envs transformed with `jax.jit` then `jax.vmap` against Gym.NET's `Jax.Jit` then `Jax.Vmap`, every function called on the same batches and compared whole: CartPole at 18 batch sizes around both remainder rules (1 to 65) with the defaults compiled in and 4 params sets crossed as Gymnasium's per-env params of equal values (6 batches each: `initial`, `transition`, `observation`, `reward`, `terminal`, `state_info`, `step_info`), Pendulum at 6 sizes with 4 params sets; every size from 1 to 140 and 14 larger ones up to 1,025 for both envs' `initial` and `transition` (and Pendulum's `reward`), with the defaults and two params sets each, which holds DR-152's and DR-135's size rules, CartPole's unfused `initial` rows with params among them; CliffWalking and Blackjack through 30 batched steps at 1, 4 and 10 envs; two vmaps over 5 shapes (both phys2d envs' functions, the tabular envs stepped), the three functions Gym.NET refuses twice vmapped pinned against Gymnasium's values; vmap's errors by type (DR-136) and the rows' own errors whole; a params instance, refused by Gymnasium and applied to every row by Gym.NET (pinned); Blackjack's reward with params (Gymnasium's `TracerBoolConversionError` pinned, Gym.NET's equal to the un-jitted function row by row); the vector envs' `func_env` on their own batches, and a zero reward assigned over it on both sides paying the next steps. The phys2d cells need a CPU like the reference one | |
| Box2D engine (P8.1, `Box2DEngineLiveParityTests`, D5, DR-26) | Gym.Box2D against live pybox2d 2.3.10, scenes described once as JSON and built by both engines: every body's position, angle, velocities and awake flag after every step in float32 bits, and the contact listener's begin/end events in order, over LunarLander's hull on an edge, a 15-box pyramid that must fall asleep, a motorized and limited revolute chain, BipedalWalker-like legs under per-step motor schedules, bouncing circles, bullets through time of impact, sensors with filters, groups and a kinematic body, 1/60 s with `SetAllowSleeping(False)`, `doSleep=False` (inert, as in pybox2d) and 12 seeded random scenes; 80 ray casts with every callback answer (clip, all, stop, category filter); 33 error texts (C++'s `b2Assert` conditions, SWIG's float32 `OverflowError`s, the sequence typemap's `TypeError`, both of pybox2d's `Failed on kwargs` formats); the one deviation pinned on both sides (a vector coordinate beyond float32 in a keyword constructor) | |
| LunarLander-v3, LunarLanderContinuous-v3 (P8.2, `LunarLanderLiveParityTests`) | resets of both variants (the terrain, the push, the legs, the no-op step, 16 draws); Gymnasium's heuristic through the landing and 5 steps past it (3 seeds each variant); sampled episodes; wind and turbulence at four power pairs; gravities -3.7 and -11.5; frames along heuristic and sampled episodes (the particles' circles at every life, the flags redrawn per fixture); every continuous action form (float32, float64 beyond the clip, int, bool, NaN, three elements, a 0-d action's scalar `IndexError`, a one-element action's `IndexError` after the main engine fired, each with the step after it); 6 refused discrete actions (Gymnasium's message, trailing space included); the constructor's gravity assertion and power warnings; render before reset; `heuristic` on 2,000 observations of each variant (float32 arithmetic, the float64 promotion after touchdown); spaces; metadata; both `make` stacks; the refusing `LunarLanderContinuous()`; a step before any reset: the bare assertion's empty message, gated since NumSharp 0.81.0 (N-1 closed) | |
| BipedalWalker-v3, BipedalWalkerHardcore-v3 (P8.3, `BipedalWalkerLiveParityTests`) | resets of both variants; the world a reset builds value for value (terrain heights, ground polygons, clouds, every terrain body's colours and Box2D-hulled vertices, the legs' and hull's poses; 7 seeds covering stumps, stairs both ways and pits); Gymnasium's gait (`BipedalWalkerHeuristics`, one per episode) through 1,600 steps or the fall; sampled episodes (float32 rewards) with a second episode in the same world; four same-seed episodes in a row; `check_environments_match`'s loop in lockstep, twice on the same envs; frames along the gait's and sampled episodes (the scrolling, widening surface cropped to 600 columns, the lidar sweep); 11 action forms (float32, float64 beyond ±1, int64, int8's minimum, uint8, NaN, five elements; the refused 0-d, short, 2-d and boolean actions with NumPy's texts), each with the step after it; render before reset; `BipedalWalkerHeuristics` walking Gym.NET's env against Gymnasium's on its own (3 episodes) and on 1,500 random observations (actions and the gait's state after every call); spaces; metadata; both `make` stacks; the refusing `BipedalWalkerHardcore()`; a step before any reset: the bare assertion's empty message, gated since NumSharp 0.81.0 (N-1 closed) | |
| CarRacing-v3 (P8.4, `CarRacingLiveParityTests`) | the score's embedded glyph data (`Assets/fonts/freesansbold-42.json`, DR-48) against a live recording by `tools/parity/record_score_font.py` (font file, metrics, glyphs, kerning, ligatures); the score's text, `ScoreFont` (SDL_ttf 2.24's layout), against pygame's shaded renders of 3,663 strings over the 15 characters a score can show, level for level; the score's box for 32 kinds of value (NaN of both signs, the infinities, both zeros, halves, carries, 1e23's exact digits, 309-digit boxes clipped at both edges) in the `rgb_array` frame and the observation; resets of both action modes (the 96×96 observation's frame); the world a reset builds (start angle, every track step, road and kerb polygons with their colours, the colours, each tile's hulled vertices, the car's bodies; 5 seeds, with and without randomization); sampled episodes of both modes (250 steps); two laps of a track-following driver (1,709 and 1,767 steps: tiles recoloured and paid, the score through every value, `lap_finished=True`); `rgb_array` frames with the 2-pixel skid marks; randomized resets with `{"randomize": False/True}`; 10 action forms and 3 refused discrete actions (`InvalidAction`); leaving the playfield at gas 0.3 (-100, `lap_finished=False`); render before reset (`None`); spaces; metadata; `make`'s stack; a step before any reset: the bare assertion's empty message, gated since NumSharp 0.81.0 (N-1 closed) | |
| MuJoCo, 22 ids (P9, `MujocoLiveParityTests`, DR-61…DR-68) | Gymnasium's MuJoCo envs on MuJoCo 4.0.0 against Gym.NET's classes on its managed engine, bare and in lockstep (the float64 observation, the reward's bits, the flags, every info entry with its NumPy type, the generator after every call): three sampled episodes of each of the 21 ids that run on MuJoCo 3 and later (two seeds, terminations and resets in the same env); 39 keyword variants (frame skips, reward and cost weights, health ranges, the observation switches, `xml_file` set to the bundled models, Ant-v5's `main_body` by name and by index, Ant-v4's `use_contact_forces`); 11 action forms on 11 ids (float32, float64, int64, int32, int8 with wrapping squares, uint8, bool, a NaN, which MuJoCo replaces by zero controls, and the 0-d, too-long and row actions NumPy refuses), each followed by a step; `make`'s stacks through the time limit or the fall; the warnings `make` issues (the v4 ids' colourised out-of-date notice, Pusher-v4's before its refusal, none for v5); `get_state` for `mjSTATE_FULLPHYSICS` and `mjSTATE_INTEGRATION` after 25 steps; spaces with seeded samples; metadata (v5's `render_fps` from the time step); Pusher-v4's `ImportError` from both registries. Frames (`MujocoFrameLiveParityTests`, DR-71): each of the 21 ids' `rgb_array` and `depth_array` frames after a seeded reset and after ten seeded sampled steps (fewer where the episode ends), drawn by Gym.NET (DR-62), measured against Gymnasium's (differing pixels or depth values, the largest delta or ulp distance, a histogram, PNGs of both and of the difference) and gated on `Baselines/mujoco_frames.json`: a frame fails above its recorded count plus Gymnasium's own render-to-render noise (Humanoid and Hopper vary between renders by up to 78 pixels; most ids not at all), on the reference GPU only (Inconclusive elsewhere, and where Gymnasium cannot draw MuJoCo frames at all, such as CI's GPU-less runner: `MujocoGpuProbe` asks before Gymnasium's first render); negative controls plant a textureless floor (HalfCheetah-v5) and a farther camera (Reacher-v5's depth) on Gym.NET's side and fail at both states. Recorded 2026-11-22, after DR-98's first measurements (the resolve, the driver's matrix stack, the vertex transform, the viewport reciprocal, truncated depths, the rasterizer's left-or-bottom tie rule, an exact facing test): 0 pixels for InvertedPendulum and InvertedDoublePendulum (v4 and v5) at both states, 1 for Reacher, then up to 36,367 (Humanoid-v5, its distant checker floor) of 230,400, nearly all by one level; depths bit-equal but for 2 to 855 values (2026-11-12: 49 to 36,576 pixels, 12 to 3,840 depths). The human window (`MujocoWindowLiveParityTests`, DR-70): Gymnasium's own `WindowViewer` (render loop, key, mouse and scroll callbacks, menu, `mjv_moveCamera`) run with only GLFW, the GL calls, the clock and imageio replaced by scripted stand-ins, against Gym.NET's window over the same 25 render calls of Humanoid-v5 (frames per call, every menu text, the camera's bits, the scene options, the float32 alphas, every state field), with a planted clock as its negative control; MuJoCo's `mjr_overlay` over Gymnasium's single-sampled frames against Gym.NET's overlay, byte for byte (7 sets: the window's menus, every printable character at the eight positions, oversized boxes; the reference GPU only); MuJoCo's `mjv_updateScene` contact and frame decorations on 7 ids at up to three states, float32 bit for bit | |
| Registry and checkers (P3) | `str(make("CartPole-v1"))` and the `pprint` of its stack's and unwrapped env's specs, and the same for CartPole-v0, P4's four ids and P5's six (Blackjack's kwargs in Gymnasium's order); MountainCarContinuous-v0's `kwargs` deviation pinned (DR-32); Taxi-v4's float64 threshold pinned (`8.0` for Gymnasium's int `8`); `make`'s errors (a mistyped name with its suggestion, a missing version, an unknown namespace, malformed ids, `a:b:c`); `spec`'s version errors over ids registered on both sides (deprecated, newer, default, namespaced) and a refused versioned/unversioned mix; `EnvSpec.to_json` byte for byte and `from_json` back (every JSON value kind, wrapper specs, defaults, malformed input); `pprint_registry` over example registries (namespaces from entry points, columns, exclusions); `check_obs`'s warnings and assertions over 11 observation/space pairs; the 22 MuJoCo ids' `spec(id)` printed and its kwargs, and for the 21 that build, `str(make(id))` and both printed specs (float thresholds, so nothing differs by type); the two tabular ids' `str(make(id))` and both printed specs (`disable_env_checker=True`, no step limit); the three phys2d
ids' (`TimeLimit` over `OrderEnforcing`, no passive checker); the 19 ids Gymnasium registers only to refuse them (DR-149): `make`'s warnings and its `ImportError`, `spec(id)` printed whole and `to_json`'s refusal of a function entry point, each function's address masked | |
| Gymnasium's tools on Gym.NET's envs (P3.5, `Tests/Bridge`) | `make(spec)` over the bridged CartPole-v1: `str` of the stack, both spaces (`repr`, `==`), metadata, the unwrapped spec; the space mirror against Gymnasium's own construction (float/int `Box`, `Discrete` with start and dtype, `Tuple`, sorted `Dict`); `check_env` on `make("CartPole-v1").unwrapped` (every render mode made through the bridge, the double close), the bare env and the bare `rgb_array` env, held to Gymnasium's verdict on its own env and to Gym.NET's `EnvChecker.CheckEnv`; `check_environments_match` against Gymnasium's CartPole, frames included, 3 seeds × 200 steps, both orders; `check_env` and `check_environments_match` (2 seeds × 200 steps, both orders, every env's frames included, Pendulum's `np.float64` reward through `BridgeReward`) on CartPole-v0, MountainCar-v0, MountainCarContinuous-v0, Pendulum-v1 and Acrobot-v1; the same on P5's six toy_text ids, frames included, the bridge returning the Python ints Gymnasium's envs return (`BridgeObservation.PythonInt`, `BridgeReward.Int`); `make`'s wrapped constructor `TypeError`; the step-past-termination warning crossing into Python's `warnings`; `check_env` with `skip_render_check=True` (as Gymnasium's own MuJoCo tests call it; held to its verdict on its own env, warnings included: every id's infinite observation bounds, the action-space advice of both InvertedPendulums and Pusher-v5, and to Gym.NET's checker) and `check_environments_match` (2 seeds × 200 steps, both orders, through `make`'s stacks, no frames) on the 21 MuJoCo ids that build, the infos' NumPy scalars crossing as NumPy scalars and each reward as its Gymnasium type (`np.float64`; InvertedPendulum-v4's `float`, v5's `int`); negative controls: a planted τ fails `env_match` at step 0, a reused observation buffer and an unseeded reset fail `check_env` with Gymnasium's messages, as Gym.NET's checker does, and a HalfCheetah-v5 whose `x_position` crosses as a `float` instead of `np.float64` fails `env_match` at the reset and at step 0 | |
| Core API (P1) | `make("CartPole-v1")`'s stack against `Gymnasium.Make("CartPole-v1")` through truncation at step 500 (2 seeds); `OrderEnforcing` and `TimeLimit` call by call (`ResetNeeded`/`TypeError`/`ValueError` messages, `has_reset`, `_elapsed_steps`, truncation past the limit, `str`); the attribute protocol through a stack (plain `getattr`/`setattr`, `has/get/set_wrapper_attr`, run-time attributes, read-only properties, a wrapper's `_np_random`); `np_random`/`np_random_seed` (lazy, seeded, -1 once assigned, through a wrapper); `render()` without a render mode on an env with a spec (the warning and `None`); `EnvSpec` repr and `pprint`; `parse_env_id`/`get_env_id`; the single-env step-API conversions, and `step_api_compatibility` over 16 single and vector tuples (Python's operand semantics, both directions, the refusals); dict repr; `render()` without a render mode or spec: the bare `AssertionError`'s empty message, gated since NumSharp 0.81.0 (N-1 closed) | |
| `PyMath` (F3) | `//`, `%`, `divmod` on ints and floats, `min`/`max`, `round` with and without digits, `np.clip` (512 triples), `np.sign`, bit for bit against CPython 3.12 and NumPy 2.4.2 | |
| Vector envs (P6.1, `Tests/Vector`) | `make_vec` sync and vector entry point: `str` with and without a spec, both batched and both single spaces, `num_envs`, the metadata with its `autoreset_mode`, the spec `make_vec` records; its errors (an unknown vectorization or autoreset mode, vector kwargs with the vector entry point, an id without one); `SyncVectorEnv` lockstep (one seeded reset, the batched action space's seeded samples compared before every step, every result compared whole) over CartPole for 300 steps in each autoreset mode (`NEXT_STEP`, `SAME_STEP` with its `final_obs` object array and `final_info`, `DISABLED` resetting through `reset_mask`), FrozenLake's int observations and int/float infos (`_add_info`'s dtypes and `_key` masks), Taxi's int8 action masks, Blackjack's tuple observations batched into a tuple of arrays; seeds (`seed + i`, a list with `None`, the length `ValueError`); `reset_mask` (only the masked sub-envs reset) and its four refusals; `observation_mode="different"` over FrozenLake 4x4 and 8x8 and `"same"` refused; `get_attr`/`set_attr` (per env, broadcast, the length error)/`call` through the sub-envs' wrappers; `render` frames; `CartPoleVectorEnv` for 600 sampled steps of 4 carts with its `state` after every step (terminations, re-draws, truncations, Sutton and Barto's rewards, CartPole-v0), its reset bounds, refusals and frames | |
| `play` (P6.7, `PlayLiveParityTests`, DR-36; `Play.RunAsync`, DR-44) | `display_arr` pixel for pixel against pygame's on 12 combinations (RGB and 2-D palette frames, transposed, not and `None`, scaled up, down and to nothing, centred with odd and even margins, cropped with offsets truncated toward zero) and 4 refusals (pygame's newline-terminated shape message, NumPy's `swapaxes` `AxisError`); `PlayableGame` over CartPole event by event (5 scripts: relevant, irrelevant, repeated and unpressed keys, Escape mapped and not, `QUIT`, resizes rounded half to even) and 10 refusals or lookups (MountainCar-v0's relevant keys 275 and 276); `play` callback by callback over 10 scenarios with the display at each callback (each key form of Gymnasium's test, a wrapper's `get_keys_to_action`, episodes restarting on the seed with the reset's `(obs, info)` as `obs_t`, a held combination, `wait_on_player`, `rgb_array_list`, an explicit no-op without transpose, posted resizes) and 15 refusals, each scenario and refusal also through `Play.RunAsync` (headless, so on the thread pool with awaited pacing); MountainCar's mapping in its order; `PlayPlot` over 7 scenarios through a matplotlib stand-in (titles, scatters, removals, limits, pauses, data, `t`, `zip(strict=True)`'s errors) | |
| Benchmarks and `FuncEnv` (P6.7, `PerformanceLiveParityTests`, DR-36) | `benchmark_vector_step` over two one-step CartPoles in each autoreset mode with both clocks scripted: the rate and the sub-envs' states (float64 values); `benchmark_step`, `benchmark_init` and `benchmark_render` rates; a `FuncEnv` overriding nothing: option attributes, `NotImplementedError` from every function, empty infos, no default params, `transform`'s names | |
| Async vector env (P6.2, `AsyncVectorEnvLiveParityTests`, DR-22) | Gym.NET's threads against Gymnasium's own `AsyncVectorEnv`, whose worker processes are spawned from the embedded interpreter (`multiprocessing.set_executable` names the session's `python.exe`; Inconclusive without one): CartPole x3 in lockstep for 150 steps in every autoreset mode, with and without shared memory, Gym.NET in every execution mode; FrozenLake's ints and Blackjack's tuples in both copy paths; the reset right after an episode end, which clears the pending autoreset in both of Gym.NET's copy paths as in Gymnasium's shared-memory path, and DR-42's deviation pinned (Gymnasium's path without shared memory keeps it: 0 for each sub-env that had just ended, where Gym.NET steps on); a masked reset's no-op answer; `set_attr`/`get_attr`/`call('render')`; the call protocol's errors (waits with nothing pending, calls while one is pending, the warning of a close that interrupts one, calls after the close); `max_concurrency`'s refusals and runs at 1 and 2; a sub-env failing (CartPole's invalid action): the error, the first and last error lines, the dropped worker's `AttributeError`; a custom `worker` on both sides (Gymnasium's `_async_worker` passed explicitly, Gym.NET's `AsyncVectorEnv.AsyncWorker` on pipe workers, DR-38), CartPole in lockstep for 200 steps in both copy paths | |
| Stateful wrappers (P6.3, `Tests/Wrappers`) | 300 sampled steps across episodes over `make`'s stacks: `NormalizeObservation` over CartPole's and Pendulum's float32 observations (float32 statistics) and FrozenLake's integer ones (promoted to float64), `obs_rms` afterwards; `NormalizeReward` over float and int rewards at two discounts, `return_rms` and `discounted_reward` afterwards; `TimeAwareObservation` flattened, normalized and as `{"obs", "time"}` through truncation; `FlattenObservation` of a `Box`, a `Discrete` (one-hot) and Blackjack's `Tuple`; Gymnasium's make-test stack of three; the refusals (`gamma` outside [0, 1], a non-positive `epsilon`, `TimeAwareObservation` without a step limit) | |
| Rendering wrappers and `save_video` (P6.5, `RenderingWrappersLiveParityTests`) | `AddWhiteNoise` (RGB uint8 and gray uint64 noise) and `ObstructView` (three ratio/width/noise cases, patches cut by the frame's edges) over CartPole: the frame after a seeded reset and every fifth of 40 steps, byte for byte, the pair's generator check proving the draws' order; `RecordVideo` through 300 steps under the default schedule, a step trigger with a length, both triggers, and `RenderCollection`'s list mode: each video's name, frames and frame rate and the counters afterwards (moviepy, absent from the stack, replaced by a stand-in `ImageSequenceClip` that records what it would encode); `HumanRendering` over `rgb_array` and `rgb_array_list` (pygame's dummy display against `NullEnvViewer`): results, `render()`, render mode and modes; `save_video` over 30 frames with the default schedule, step triggers, lengths (a negative one) and a starting step; `capped_cubic_video_schedule` for 0 … 3000 and -1's `TypeError`; the refusals of all four | |
| OpenCV's resize (P6.4, `Cv2ResizeLiveParityTests`, DR-23; float32, DR-46) and `ResizeObservation` | float32: the same five families over 1,250 random float32 images, bit for bit, `INTER_LINEAR` against `cv2` with IPP switched off for the cell (the 2×2 area mean's pairwise vector sums and in-order tail included). uint8: `Gym.Utils.Cv2.Resize` against `cv2.resize` 4.13.0 over 1,250 random uint8 images of 1 to 5 channels (one channel as `(H, W)` and `(H, W, 1)`, the dropped axis included): integer-factor area averages (the 2×2 kernel's round-half-up for 1, 3 and 4 channels, the float product otherwise), fractional area decimation, `INTER_AREA`'s bilinear emulation when an axis grows, `INTER_LINEAR`, and exact halving; CartPole- and Atari-sized frames to 84 × 84, 64 × 64 and smaller; five channels by area refused as OpenCV's assertion. `ResizeObservation` over CartPole's frames (shrunk, grown on one axis, grayscale with and without its channel axis), its space and `cv2_shape`, and its refusals (`Tuple` space, 1-D box, float32 and unbounded boxes, shapes of the wrong length or sign) | float32 `INTER_LINEAR` against default `cv2`, which hands it to Intel IPP (`[OpenBugs("DR-46-IPP")]`: IPP's unpublished bilinear differs by a few units in the last place on most outputs) |
| Stateful observation and action wrappers (P6.3, `StatefulObservationLiveParityTests`, `StatefulActionLiveParityTests`) | 150 to 200 sampled steps across episodes: `DelayObservation` (no delay, CartPole's float32 zeros, FrozenLake's `np.int64(0)` beside its ints, Blackjack's tuple of zeros) and its queue afterwards; `FrameStackObservation` padded by the reset, by zeros and by a given array, over arrays, FrozenLake's ints, Blackjack's tuples and a dict, with the stacked space, `padding_type`, `padding_value` and the deque afterwards; `MaxAndSkipObservation` over CartPole (episodes ending inside a skip: the stale buffer), FrozenLake's ints, Pendulum, MountainCar and uint8 frames; `StickyAction` with fixed and drawn run lengths over Discrete and Box actions and FrozenLake's slippery draws (the order of the draws on the shared generator), with the run's state and `last_action` afterwards; `RepeatAction` over five envs; every refusal with its message (`StickyAction`'s probabilities, NaN included, and durations of every wrong kind) | |
| Vector wrappers (P6.6, `VectorWrappersLiveParityTests`, DR-24) | Sync vector envs in lockstep (the seeded reset, the batched action space's seeded samples compared before every step, every result compared whole) through each wrapper of `gymnasium.wrappers.vector`: `NormalizeObservation` over CartPole and Pendulum (200 steps, `obs_rms` afterwards); `NormalizeReward` at `gamma=0.9` under `NEXT_STEP` and `SAME_STEP` (`return_rms` and `accumulated_reward` afterwards); `RecordEpisodeStatistics` under both modes (250 steps, its `t` left out on both sides, the counters and queues afterwards); `FlattenObservation`, `ReshapeObservation`, `DtypeObservation` and `TransformObservation` over CartPole's state and their spaces; `GrayscaleObservation` (both `keep_dim`) and `ResizeObservation` over CartPole's frames (`AddRenderObservation` on each sub-env); `FilterObservation` over `TimeAwareObservation(flatten=False)` sub-envs; `ClipAction`, `RescaleAction` and `TransformAction` over Pendulum with their spaces; `ClipReward` and `TransformReward`; `DictInfoToList` over FrozenLake's infos (Gym.NET's list-returning `Step`/`Reset`); `HumanRendering` of 3 and 4 sub-envs (pygame's dummy display against `NullEnvViewer`) with its grid (`screen_size`, `scaled_subenv_size`, `num_rows`, `num_cols`); `RecordVideo` over the moviepy stand-in: names, mosaics and frame rate under the default schedule, `record_first_only`, a 16:9 aspect and a step trigger with a length | |
| Stateless wrappers (P6.3, `TransformWrappersLiveParityTests`) | Sampled episodes (20 to 200 steps) through each wrapper over the built-in envs whose spaces it takes, with the space's `repr` and the attributes it computes: `TransformObservation` with and without a space; `FilterObservation` of `TimeAwareObservation`'s dict (three key lists) and Blackjack's tuple (negative and reordered indices); `GrayscaleObservation` of CartPole's frames (`keep_dim` both ways, uint8 through float64 weights); `ReshapeObservation` of a state and of frames; `RescaleObservation` of Pendulum, MountainCar and CartPole (infinite bounds kept); `DtypeObservation` over float, int and Discrete spaces (5 pairs); `AddRenderObservation` (pixels only, and both keys over an array and a dict env); `DiscretizeObservation` (one and per-dimension bins, `multidiscrete`, `bin_edges`, `revert_observation`); `TransformAction`, `ClipAction`, `RescaleAction`, `DiscretizeAction` over Pendulum and MountainCarContinuous; `TransformReward`; `ClipReward` with one and two bounds over Sutton and Barto's `-0.0` rewards; every refusal with its message; `create_zero_array` over the space catalog and Gymnasium's testing spaces; `rescale_box` over 5 dtype and bound mixes | |

| Every registered env (`EnvCoverageLiveParityTests`) | each registered id (nineteen with P8.2's and P8.3's two each, CarRacing-v3 and the two tabular JAX envs, and the three phys2d JAX envs; the vector cells also take the 21 MuJoCo ids that build, 43 ids in all; their frames have cells of their own, `MujocoFrameLiveParityTests`, gated on a measured baseline rather than equality, DR-71): `make_vec(id, 3, "sync")` in lockstep with `Gymnasium.MakeVec` for 220 steps under `NEXT_STEP` and `SAME_STEP` (episode ends, autoresets, `final_obs`/`final_info`, truncations); Gymnasium's own `AsyncVectorEnv` against Gym.NET's for 120 steps with and without shared memory; `render_mode="human"` through the seeded reset, 20 steps (6 at toy_text's 4 frames per second) and every reset after an episode end: the calls, the frames shown by the end of each (pygame's `display.flip`/`display.update` counted against the viewer's renders) and the frame on display pixel for pixel; `rgb_array_list` through `make`'s `RenderCollection`: the frames per render after 4 and 3 steps and the empty third render, each frame pixel for pixel; CartPole-v0's `make` stack through its truncation at step 200 (2 seeds) | |

Not built yet (plan §8–§10): Gymnasium's pytest modules run through the bridge (plan §8's third item),
and differential fuzzing.

### 5.1 Coverage by env

Every id Gym.NET registers, against the layers above. "Own suite" is the env's file under `Tests/Envs` (transition
tables or dynamics step by step, injected states, every refused action and malformed state with Gymnasium's message,
spaces, metadata, `rgb_array` frames); "`make` stack" runs Gymnasium's `make(id)` against `Gymnasium.Make(id)` through
the id's step limit; "bridge" is Gymnasium's own `check_env` and `check_environments_match` on Gym.NET's env (P3.5);
"golden" replays without Python (`tests/Golden`); the vector, `human` and `rgb_array_list` columns are
`EnvCoverageLiveParityTests`. Every frame is compared whole: MountainCar's hill gap closed with DR-37 (2026-11-10). The MuJoCo
ids' frames are measured by `MujocoFrameLiveParityTests` against a recorded baseline rather than compared for equality (DR-71), and their goldens replay Gym.NET's own frames bit for bit;
their `make` stacks run seeded sampled actions to the time limit or the fall.

| Id | Own suite | `make` stack | Registration | Bridge | Golden | Sync / async vector | `human` | `rgb_array_list` | `ansi` |
|---|---|---|---|---|---|---|---|---|---|
| CartPole-v0 | CartPole-v1's (one class) | 200 steps | ✓ | ✓ | through `make`, truncating at 200 | ✓ / ✓ | ✓ | ✓ | no such mode |
| CartPole-v1 | ✓ (`CartPoleLiveParityTests`) | 500 steps (`CoreLiveParityTests`) | ✓ | ✓ | 2 cases | ✓ / ✓ | ✓ | ✓ | no such mode |
| MountainCar-v0 | ✓ | 200 steps | ✓ | ✓ | ✓ | ✓ / ✓ | ✓ | ✓ | no such mode |
| MountainCarContinuous-v0 | ✓ | 999 steps | ✓ (DR-32's kwargs pinned) | ✓ | ✓ | ✓ / ✓ | ✓ | ✓ | no such mode |
| Pendulum-v1 | ✓ | 200 steps | ✓ | ✓ | ✓ | ✓ / ✓ | ✓ | ✓ | no such mode |
| Acrobot-v1 | ✓ | 500 steps | ✓ | ✓ | ✓ | ✓ / ✓ | ✓ | ✓ | no such mode |
| phys2d/CartPole-v0 | phys2d/CartPole-v1's (one class) | balanced to the 200-step limit | ✓ | — (its observations are JAX arrays, as the tabular ids') | through phys2d/CartPole-v1's | ✓ / ✓; its own vector env at 12 batch sizes | ✓ | ✓ | no such mode |
| phys2d/CartPole-v1 | ✓ (`Phys2dCartPoleLiveParityTests`) | balanced to the 500-step limit | ✓ | — (as phys2d/CartPole-v0) | ✓ | ✓ / ✓; its own vector env at 12 batch sizes | ✓ | ✓ | no such mode |
| phys2d/Pendulum-v0 | ✓ (`Phys2dPendulumLiveParityTests`) | 200 steps | ✓ | — (as phys2d/CartPole-v0) | ✓ | ✓ / ✓; its own vector env at 6 batch sizes | ✓ | ✓ | no such mode |
| LunarLander-v3 | ✓ (`LunarLanderLiveParityTests`) | heuristic episode | ✓ (int threshold printed as float64) | ✓ | ✓ | ✓ / ✓ | ✓ | ✓ | no such mode |
| LunarLanderContinuous-v3 | LunarLander-v3's (one class) | heuristic episode | ✓ (int threshold printed as float64) | ✓ | ✓ | ✓ / ✓ | ✓ | ✓ | no such mode |
| BipedalWalker-v3 | ✓ (`BipedalWalkerLiveParityTests`) | the gait to the 1,600-step limit | ✓ (int threshold printed as float64) | ✓ | ✓ | ✓ / ✓ | ✓ | ✓ | no such mode |
| BipedalWalkerHardcore-v3 | BipedalWalker-v3's (one class) | the gait to its fall | ✓ (int threshold printed as float64) | ✓ | ✓ | ✓ / ✓ | ✓ | ✓ | no such mode |
| CarRacing-v3 | ✓ (`CarRacingLiveParityTests`) | the driver to the 1,000-step limit | ✓ (int threshold printed as float64) | ✓ | 2 cases (continuous and discrete) | ✓ / ✓ | ✓ | ✓ | no such mode |
| FrozenLake-v1 | ✓ | 100 steps | ✓ | ✓ | ✓ | ✓ / ✓ | ✓ | ✓ | ✓ |
| FrozenLake8x8-v1 | ✓ | 200 steps | ✓ | ✓ | ✓ | ✓ / ✓ | ✓ | ✓ | ✓ |
| CliffWalking-v1 | ✓ | no limit registered | ✓ | ✓ | ✓ | ✓ / ✓ | ✓ | ✓ | ✓ |
| CliffWalkingSlippery-v1 | ✓ | no limit registered | ✓ | ✓ | no frames | ✓ / ✓ | ✓ | ✓ | ✓ |
| Taxi-v4 | ✓ | 200 steps | ✓ (float threshold pinned) | ✓ | ✓ | ✓ / ✓ | ✓ | ✓ | ✓ |
| Blackjack-v1 | ✓ | no limit registered (100 games) | ✓ | ✓ | ✓ | ✓ / ✓ | ✓ | ✓ | no such mode |
| tabular/Blackjack-v0 | ✓ (`TabularBlackjackLiveParityTests`) | no limit registered (100 games) | ✓ | — (its observations are JAX arrays, which `data_equivalence` tells from NumPy's) | ✓ | ✓ / ✓ | ✓ | ✓ | no such mode |
| tabular/CliffWalking-v0 | ✓ (`TabularCliffWalkingLiveParityTests`) | no limit registered (4 × 100 steps) | ✓ | — (as tabular/Blackjack-v0) | ✓ | ✓ / ✓ | ✓ | ✓ | no such mode |
| Reacher-v4 | ✓ (`MujocoLiveParityTests`) | 50 steps | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| Reacher-v5 | ✓ | 50 steps | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| Pusher-v4 | its refusal (`ImportError`, from the constructor and both registries) | refuses, as Gymnasium's does on MuJoCo 3 and later | ✓ (`spec` only) | — | — | — | — | — | no such mode |
| Pusher-v5 | ✓ | 100 steps | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| InvertedPendulum-v4 | ✓ | the fall at step 12 | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| InvertedPendulum-v5 | ✓ | the fall at step 12 | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| InvertedDoublePendulum-v4 | ✓ | the fall at step 6 | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| InvertedDoublePendulum-v5 | ✓ | the fall at step 6 | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| HalfCheetah-v4 | ✓ | 1,000 steps | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| HalfCheetah-v5 | ✓ | 1,000 steps | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| Hopper-v4 | ✓ | the fall at step 12 | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| Hopper-v5 | ✓ | the fall at step 12 | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| Swimmer-v4 | ✓ | 1,000 steps | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| Swimmer-v5 | ✓ | 1,000 steps | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| Walker2d-v4 | ✓ | the fall at step 10 | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| Walker2d-v5 | ✓ | the fall at step 10 | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| Ant-v4 | ✓ | the fall at step 101 | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| Ant-v5 | ✓ | the fall at step 101 | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| Humanoid-v4 | ✓ | the fall at step 22 | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| Humanoid-v5 | ✓ | the fall at step 22 | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| HumanoidStandup-v4 | ✓ | 1,000 steps | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |
| HumanoidStandup-v5 | ✓ | 1,000 steps | ✓ | ✓ | ✓, Gym.NET's frames (DR-71) | ✓ / ✓ | the window's cells (`MujocoWindowLiveParityTests`, DR-70) | measured (`MujocoFrameLiveParityTests`) | no such mode |

The wrapper suites add more per env, each on the envs whose spaces the wrapper takes: CartPole by far the most, then
Pendulum, Blackjack and FrozenLake, and a few cells over both MountainCars, Taxi and Acrobot. `play` runs over CartPole
and both MountainCars.

---

## 6. Pitfalls this project has already paid for

- **pygame-ce's two-point `aalines` reads memory it does not own.** Its first steepness test reads `xlist[2]` and
  `ylist[2]` whatever the length; with two points, `ylist[2]` is the float past the buffer, so for a steep segment ending
  off a whole pixel pygame blends the end column once more or not, depending on what the allocator left there. The
  outcome changed between runs of the same cell (0 to 4 of the corpus's 11 such polylines per run) and even between
  fresh interpreters, so no live comparison can pin it: `PygameDrawLiveParityTests` accepts either outcome for two-point
  polylines (drawn through `Draw`'s private seam `DrawAalines` by reflection) and holds everything else to pygame's
  pixels. Gym.NET's convention is 0 there (pymalloc's null link), documented on `Draw.Aalines`.

- **pygame walks every step of a line to `INT_MIN`.** A NaN, infinite or beyond-32-bit coordinate converts to
  `INT_MIN`, and `draw.line`/`draw.lines`/outlines then step all two billion pixels before reaching the surface, minutes
  per line, which hung a test host for half an hour. Keep such endpoints out of live corpora: Gym.NET's pixels for them
  are pinned from a one-off recording (`DrawFarLinesTests`), and the live cells use endpoints a few million pixels away.
- **pygame's `draw.polygon` has a triangle path of its own.** Three points fill with float32 slopes and truncation; four
  or more by scanline with alternating floor and ceil in the order the edges are met. A model fitted on one kind fails
  on the other: score probes on each kind separately.
- **pybox2d returns live views.** `body.position` and `body.linearVelocity` are views of the body's own vector, not
  copies: CarRacing keeps `w.skid_start = w.position` and reads it a step later, so a skid mark's first two points are the
  wheel's position when the mark is made. Copy such values only where Gymnasium's code would see a copy.
- **pygame truncates float colours.** A colour given as floats (CarRacing's randomized `bg_color`, NumPy arrays) is
  converted channel by channel with C's truncation: 102.9 draws 102.
- **CarRacing's car spins at full gas.** Constant gas 1.0 spins the rear wheels and the car circles at about 11 m/s;
  gas 0.3 straight ahead leaves the playfield at step 310 (seed 17). Pick actions by what Gymnasium's car does.
- **CarRacing's score is recorded data.** Its glyphs ship as `src/Gym.Environments/Assets/fonts/freesansbold-42.json`
  (DR-48), so a pygame-ce re-pin that changes the font fails `GymNet_ScoreFont_EmbeddedDataIsTheLiveRecording`, whose
  message gives the recorder's command. The font's GSUB draws `fi` as one ligature glyph the data does not hold:
  `ScoreFont` refuses texts containing it (no score does), and corpora of random strings leave it out.
- **Python pads `nan` and `inf` with zeros.** `f"{x:04.0f}"` gives `0nan` for a NaN of either sign and `0inf`, where C's
  printf gives ` nan`; and it prints every digit of a large double (1e23 is `99999999999999991611392`), where .NET's
  `"0"` format stops at 15 significant digits. Compare a format with CPython's own output, never with C's or .NET's.
- **BipedalWalker's episodes depend on the env's past.** Its Box2D world outlives resets, and the broad phase hands the
  destroyed bodies' tree nodes to the next episode's fixtures, which orders the new contacts and the contact listener's
  events. Gymnasium's own env, used once and compared with a fresh one after the same `reset(seed)`, diverges (step 96
  of `check_environments_match`'s seed-0 loop). Compare only envs with the same past: fresh ones, or ones that ran the
  same calls.
- **`np.clip` of a 0-d array returns a NumPy scalar.** Indexing it then fails with `invalid index to scalar variable.`,
  not the 0-d array's `too many indices` text (LunarLander's continuous `action[0]`).
- **pybox2d's `doSleep` does nothing.** `b2World(doSleep=False)` assigns `self.allowSleeping`, which names no property
  of pybox2d's world, so bodies still fall asleep (measured: a static ground's awake flag cleared at step 64 of a
  "no sleep" scene). A scene that must not sleep calls `world.SetAllowSleeping(False)` on both sides; Gym.Box2D keeps
  `doSleep` inert too, recorded as `b2World.DoSleep`.
- **pybox2d's keyword constructors rewrite errors.** `polygonShape(vertices=...)`, `fixtureDef(...)`, `b2BodyDef(...)`
  (so `CreateDynamicBody(...)`) and the joint definitions re-raise whatever a setter raises as the same type with
  `Failed on kwargs for b2PolygonShape.vertices: ` in front; `body.CreatePolygonFixture(...)` and its siblings use
  `Failed on kwargs, class="b2PolygonShape" key="box": `. Probe a new error case in live pybox2d before writing its
  expectation.
- **`Environment.SetEnvironmentVariable` does not reach CPython.** It changes the Win32 environment block; CPython's
  `Py_Initialize` reads the C runtime's copy (measured: `PYTHONHASHSEED=0` stayed invisible, `hash_randomization` 1).
  `NativeEnvironment` also calls `_wputenv_s` (UCRT) or `setenv` (libc), and the stack check verifies it took effect.
- **Reading Gymnasium's `np_random` creates a generator** when none exists. `GymPair` compares generator states only
  after a seeded reset; without one it notes the skip instead of reporting two unrelated entropy-seeded generators.
- **NumSharp 0.70's size-less `Generator.choice(array)` returned a one-element array** where NumPy returns a scalar.
  NumSharp 0.80.0 returns a 0-d array like `integers`, so the draw-pattern cells compare `choice` as returned (no
  `np.atleast_1d` any more) and `Discrete.SingleValue` now rejects anything but a 0-d draw, so a regression would surface.
- **MSTest 4.4.1's `TestContext.Current` is experimental** (MSTESTEXP, an error under warnings-as-errors);
  `ParityTestBase.CurrentContext` replaces it (tests run one at a time, `[DoNotParallelize]`).
- **`dotnet sln add` (SDK 10) adds referenced projects and x64/x86 platforms** to the solution; add a project to
  `Gym.NET.sln` by hand.
- **.NET 8's `double %` is not C's `fmod` for non-finite dividends**: it returns its own sign-set NaN for `±inf` and NaN,
  where the C runtime keeps the infinity's sign or the NaN operand. Measured through `Vector2.rotate_rad(inf)` differing
  in one bit on net8.0 only; code that must match C (`Gym.Rendering.Vector2`) handles non-finite values itself.
- **Gymnasium's state attributes change container between calls.** MountainCar's `state` is a float64 array after a
  reset, a tuple after a discrete step and a float32 array after a continuous step; Acrobot's is float32 after a reset
  and float64 after a step. `GymPair` therefore compares the state's float64 values (`PyGymEnv.GetStateValues`:
  `np.asarray(state, dtype=np.float64)` of a tuple, list or float array), exact for float32 and int elements; CartPole's
  float64 array comes back unchanged, so its goldens did not move.
- **A 0-d NumSharp array stands for a NumPy scalar, not a 0-d NumPy array.** Crossed with `ToNumpyCopy` it arrives as
  `array(0, dtype=uint64)`, whose `repr`, type and `contains` verdicts differ from `np.uint64(0)`'s; build such actions
  with `ParityAction.Scalar` (`a[()]` on the Python side).
- **NaN sign bits are not a contract when NaNs of both signs meet.** .NET's `double.NaN` is the negative NaN
  (0xFFF8...), Python's `float('nan')` the positive one; inject Python's. Two NaNs in one operation keep the sign of
  whichever operand the compiled code puts first, and NumPy's build, .NET 8's JIT and .NET 10's disagree: Acrobot's
  `_dsdt` negates a NaN, so a stepped NaN state differed in one sign bit on net8.0 only. Such states are rendered (an
  exception, not bits), not stepped.
- **`make` merges kwargs into the registered ones.** `gymnasium.make("Blackjack-v1", natural=True)` runs with the
  registration's `sab=True` too, which overrides `natural`; a cell that builds Gym.NET's env with the constructor
  must pass every registered kwarg explicitly on Gymnasium's side, or the two sides play different rules (measured:
  identical games for 150 seeds of one variant, then a 1.0 against a 1.5).
- **NumPy's `np.str_` is a `str` pythonnet will not convert.** `np_random.choice` over a list of strings returns one
  (Blackjack's suit); `ValueFacts.FromPython` reads any `str` subclass through `str()`, and compares it with a .NET
  string, as a 0-d array stands for a NumPy number.
- **`check_environments_match` compares reward types** (`data_equivalence`): Gym.NET's reward is always a `double`,
  which the bridge returns as a Python `float` unless told the env's Gymnasium twin returns an `np.float64`
  (`BridgeReward.NumpyFloat64`, Pendulum's `-costs`).
- **It compares info types too.** Gym.NET holds an info's NumPy scalar as a 0-d array (DR-08: the MuJoCo envs'
  `np.float64` terms), which `ToPythonShared` would cross as a 0-d `ndarray`, and `data_equivalence` fails such a value
  with the same bits (`type(np.float64(x)) is not type(np.asarray(x))`). The bridge crosses 0-d info entries as `a[()]`,
  the NumPy scalar (`BridgedEnv.CrossInfo`); `PlantedInfoTypeDefect_FailsGymnasiumsEnvMatch` proves the tool notices a
  `float` where Gymnasium returns an `np.float64`.
- **A planted env defect behind the bridge must be the env, not a wrapper.** `make(spec)` assigns the spec to the env
  the shim stands for (`env.unwrapped.spec = ...`), and a Gym.NET wrapper's `Spec` is read-only, as Gymnasium's
  `Wrapper.spec` is: the call fails with `property 'spec' of 'X' object has no setter` before any check runs. Subclass
  the env's class instead (`PositionAsDouble : HalfCheetahEnvV5`).
- **`multiprocessing` cannot spawn from the embedded interpreter on its own.** There `sys.executable` is the .NET test
  host, so Gymnasium's `AsyncVectorEnv` fails with `[WinError 2]`; the async cells call `multiprocessing.set_executable`
  with the session's interpreter first, resolved to a full path (the session may know it as a bare `python` from `PATH`,
  which `CreateProcess` does not search). The spawned workers get the parent's `sys.path`, `refs/Gymnasium` first.
- **A Windows venv's `python.exe` is a launcher, and multiprocessing's semaphores do not survive it.**
  `Scripts\python.exe` starts the base interpreter as a child of its own, and CPython hands a spawned worker a semaphore
  by duplicating its handle into the process it created, the launcher; the worker, one process further down, then waits
  on a handle it does not own. Gymnasium's `max_concurrency` hung in `reset` (30 minutes, until the workers were ended),
  and its error queue, a `multiprocessing.Queue`, which locks with semaphores, lost a worker's error (`IndexError` in
  Gymnasium's error path). Pipes survive, because the worker takes them from the parent by pid, so every other async
  cell passed. CPython bypasses the launcher only when the executable is `sys.executable` (bpo-35797), which, embedded,
  it never is; `RequireSpawn` therefore spawns the base interpreter named in `pyvenv.cfg` and sets
  `__PYVENV_LAUNCHER__`, as CPython does (measured 2026-11-12, the first gate run in a venv; the earlier ones ran on a
  plain install).
- **A recording rewrites every golden once the manifest gains a key.** Each header carries the stack's versions (D15's
  per-file manifest), and the store compares whole content, so after P6.4 pinned `opencv.version`, recording only the
  new CartPole-v0 case rewrote all twelve older goldens with nothing but that header key changed (their calls and frames
  identical, checked line by line). Restore such files (`git checkout -- tests/Golden/...`) unless re-pinning every
  golden is the point of the change; the replay checks the case parameters and the Gymnasium commit, not `stack`. It
  happened again when P9 pinned `mujoco.version` (2026-11-12): the 19 older goldens were restored after a script showed
  that only their headers' `stack` had changed.
- **`Python.numpy.ndarray.tobytes_t` (pythonnet's `As<byte[]>()`) is slow for large buffers**: about 84 ms for a 600 × 400 × 3 frame (measured once, JIT
  warm-up included). Fine for a handful of frames per test; for a frame every step of long trajectories, read the bytes
  through NumSharp's buffer import instead.
- **Gymnasium's MuJoCo frames come from a GL context current on the test's thread.** Gymnasium's offscreen viewer
  makes its GLFW context current when it is created and never again (unless one env holds viewers of two modes), so a
  render of an older env after a newer env's first render would draw into the newer env's context. The frame cells use
  one Gymnasium env per test, and read `GL_RENDERER`/`GL_VERSION` right after its render, while its context is current.
- **A machine without a GPU cannot draw Gymnasium's MuJoCo frames, and Gymnasium raises rather than reports it.**
  MuJoCo's renderer requires OpenGL 1.5 with `ARB_framebuffer_object`, and Windows without a GPU driver (GitHub's
  hosted runners) offers only its own OpenGL 1.1 software renderer, so Gymnasium's first MuJoCo render raises there,
  from GLFW or from `MjrContext`. Reading the GPU after that render came too late: on such a machine all 66 cells that
  let Gymnasium draw MuJoCo frames failed, where DR-71 rules them Inconclusive (measured 2026-11-13 by making Gymnasium
  refuse its backend with `MUJOCO_GL=wgl`, which fails its first render on a machine that has a GPU; the whole gate
  under it: 2,850 passed, those 66 Inconclusive, none failed, so no other cell lets Gymnasium draw MuJoCo frames). Such a
  cell asks `MujocoGpuProbe` first: `RequireGpu(baseline.Gpu, ...)` where a measurement on one GPU is the gate,
  `RequireRendering(...)` where Gymnasium's frames only feed a note. The probe frees its viewer with `free()`, never
  `close()`: Gymnasium's `close()` also calls `glfw.terminate()`, which destroys every GLFW window in the process.
- **Gymnasium's MuJoCo window takes the screen.** `WindowViewer.__init__` opens a visible GLFW window, which this suite
  never does. `MujocoWindowLiveParityTests` builds the viewer with `WindowViewer.__new__`, gives it the state `__init__`
  sets, and swaps `mujoco_rendering`'s `glfw`, `mujoco`, `time` and `imageio` for stand-ins only while its script runs
  (restored in a `finally`, and the viewer's `window` set to `None` so its `__del__` frees nothing). The overlay cell
  sets `model.vis.quality.offsamples = 0` before the env's first render, since the context reads it once when it is
  created; a later change does nothing.
- **Recording every golden rewrites the older headers again.** The goldens recorded before `mujoco.version` and
  `opencv.version` joined the manifest gain those keys whenever `GoldenLiveTests` records them (2026-11-12, again, while
  recording the MuJoCo frame goldens; their calls and frames were unchanged). Record one suite with
  `&Name~mujoco` (§1), or restore the others with `git checkout -- tests/Golden/<suite>`. `jax.version` and
  `flax.version` joined the manifest on 2026-11-23: the tabular goldens were recorded alone (`&Name~tabular`).
- **Gymnasium's JAX envs return `jax.Array`s, not NumPy arrays.** `ValueFacts.FromPython` describes one through
  `np.asarray` (same dtype, shape and bytes), so a JAX observation compares with a NumSharp array as a NumPy one does;
  Gymnasium's own `data_equivalence` compares types first and tells the two apart, which is why the bridge does not
  run on the tabular ids.
- **The module functions of `gymnasium.envs.tabular` need JAX arrays when called eagerly.** They write with
  `hand.at[i].set(card)`, which a NumPy array lacks (`AttributeError`); a cell calling them directly converts its
  inputs with `jax.numpy.asarray` first, as Gymnasium's own tests do.
- **JAX turns `bool * x` into a select, not a multiplication**, eagerly as under jit. Blackjack's
  `done = is_bust(hand) * action` selects (a NaN or infinite action that does not bust gives 0), while the reward's
  `is_bust(hand) * -1 * action`, whose left factor is an int by then, multiplies (0 × NaN is NaN, 0 × infinity the
  default NaN). Probe JAX itself before writing an expectation for an odd action: NumPy's reading of the same line
  differs (`np.False_ * np.nan` is NaN).
- **The jitted `reward` refuses explicit params.** `FunctionalJaxEnv` jits the functional env's methods, so
  `func_env.reward(..., BlackJackParams(natural=True))` traces the params and `if params.natural` raises
  `TracerBoolConversionError`. The cells compare other params against the un-jitted `BlackjackFunctional()`, which
  applies them, and pin the jitted refusal; Gym.NET's functional env applies them as the un-jitted one does (DR-123).
- **XLA's float32 is not the C runtime's, and jitted code fuses.** `jax.jit` compiles each function into one XLA
  program: its `sin` and `cos` are XLA's own (`SinCosF32`, double arithmetic, one rounding; they differ from `ucrtbase`'s
  `sinf`/`cosf` on 514 of 550,014 inputs), every operation flushes subnormals (eagerly too), divisions by a constant become
  products by its float32 reciprocal (`/ 1.1` is `* 0.909090877`), and multiply-adds fuse where LLVM's rules say (a
  single-use product feeding an add, on a CPU with FMA). Read a program from XLA's own optimized output
  (`XLA_FLAGS=--xla_dump_to=<dir>`, then `*.cpu_after_optimizations.txt`, the compiled kernels' object files beside it),
  apply LLVM's contraction rules to each candidate site and test every alternative against JAX, never guess from the
  Python: the same line fuses differently with and without traced params, and Gymnasium's un-jitted functional env fuses
  nothing. On a CPU without FMA XLA fuses nothing, so the phys2d cells are Inconclusive there.
- **XLA's vectorized loop computes its last value in a scalar remainder.** The vmapped CartPole step runs the batch's
  flat elements through a vector loop and its remainder through scalar code, which fuses `thetaacc`'s numerator the other
  way round: env n-1's `theta_dot` differs in the last bit for most batch sizes, none for 9 to 15, measured on the
  reference CPU (AVX2, no AVX-512; DR-152). Another vector width moves the remainder, so the vector cells require a CPU
  like the reference one.
- **A complex action reaches CartPole's state only through its complex64 sign's real part.** jit makes the action
  complex64, and the float32 array Gymnasium stacks the state into keeps the real parts of the speeds. XLA's complex64
  magnitude is `max * sqrt(fma(min / max, min / max, 1))`, a NaN result replaced by `min`, so it overflows where complex128
  would not (`3e38 + 3e38j` pushes with no force); rounding the square on its own misses about one step in 200 (DR-132). A
  complex batch compiles the vmapped loop otherwise, so its scalar remainder falls as the real program's only at some sizes:
  `CartPoleJaxVectorEnv`'s remarks list them, and the complex vector cells take only those. Gymnasium's step issues NumPy's
  `ComplexWarning` twice at the first complex step of each env and input kind, while jit traces, and Gym.NET none (DR-133):
  catch warnings around Python's step to compare them, and expect none after the first.
- **XLA's vmapped programs depend on the batch's shape beyond the remainder.** CartPole's vmapped `initial` with traced
  params rounds `u * span` on its own (`max(minval, u * span + minval)`) for the first `4 * (n / 4)` carts at 4 carts and
  at 20 to 47 where `n % 8` is 4 to 7, and fuses it at every other size measured (1 to 140, and 14 larger ones up to
  1,025); twice vmapped, Pendulum's reward moves values at `(4, 2)` to `(4, 8)` and CartPole's `initial` with params at
  every `(n, 4)`. A rule read from a few sizes held for both transitions but not for `initial`: sweep every size before
  trusting one (`GymNet_VmappedSizes_MatchGymnasium` lists every differing batch before it fails).
- **`jax.vmap` maps keyword arguments too.** A params instance passed by keyword is mapped over its leading axis and
  fails on its 0-d fields; Gymnasium's own vector envs never pass params. Cross params as per-env arrays of equal values
  (`jax.tree.map(lambda x: jnp.full(shape, x), params)`) to compare them with Gym.NET's one value for every row (DR-135).
- **`render_image` is not jitted.** The phys2d envs' frames compute on the state as Python holds it: JAX's float32 for the
  env's own states, NumPy's float64 for a float64 array assigned to `state`. Inject float32 states to compare a frame of
  the env's own kind, and float64 ones to test that path; `pair.InjectState` writes float64.
- **A JAX env's constructor takes no `viewer_factory`.** It renders only `rgb_array`, so `make` adds `HumanRendering`
  for `render_mode="human"`; the coverage cell passes its viewer to `Gymnasium.Make(id, "human", factory)`, which
  hands it to the env or to that wrapper (DR-89), instead of as a kwarg.
