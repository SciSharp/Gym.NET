using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Gym.Environments.Envs.Phys2d;
using Gym.Envs;
using Gym.Observations;
using Gym.Tests.Parity.Frames;
using Gym.Tests.Parity.Interop;
using Gym.Tests.Parity.Oracle;
using Gym.Tests.Parity.Pair;
using Gym.Tests.Parity.Session;
using Gym.Tests.Parity.Tests.Vector;
using Gym.Utils;
using Gym.Vector;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp;
using NumSharp.Interop.PythonNet;
using Python.Runtime;

namespace Gym.Tests.Parity.Tests.Envs {
    /// <summary>
    ///     phys2d/Pendulum-v0 against Gymnasium's <c>PendulumJaxEnv</c> and <c>PendulumJaxVectorEnv</c> on JAX 0.12.1
    ///     (DR-125, DR-126), live and in lockstep with Gym.NET's <see cref="PendulumJaxEnv"/> and
    ///     <see cref="PendulumJaxVectorEnv"/>: sampled episodes with the key and the float32 state after every call; every
    ///     torque form jit takes or refuses (float16's own arithmetic, the clip, the first entry of a longer action, the state
    ///     an extra axis grows); Python scalars through the untyped step; seeds; frames at the states the env makes and at
    ///     injected float32 and float64 ones; the render errors; the jitted functional env with the defaults compiled in and
    ///     with traced params; options, spaces, metadata, <c>make</c>'s stack; and the vector env's batches, truncations,
    ///     autoresets, errors and <c>make_vec</c>'s warning.
    /// </summary>
    /// <remarks>
    ///     Gymnasium's numbers are XLA's compiled program on this CPU; Gym.NET computes the program measured on the reference
    ///     CPU (DR-126), so these cells need FMA and report Inconclusive elsewhere. Reference:
    ///     <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/pendulum.py#L240">gymnasium/envs/phys2d/pendulum.py</see>.
    /// </remarks>
    [TestClass]
    public sealed class Phys2dPendulumLiveParityTests : ParityTestBase {
        /// <summary>The id compared.</summary>
        private const string Id = "phys2d/Pendulum-v0";

        /// <summary>Episodes of seeded sampled torques, 200 steps each, the key and the state compared after every call.</summary>
        [TestMethod]
        public void GymNet_SampledEpisodes_MatchGymnasium() {
            SkipOffXlaFmaCpu("Pendulum's transition and reward");
            var dotnet = new PendulumJaxEnv();
            using var pair = new GymPair(PyGymEnv.Make(Id), new GymNetEnv(dotnet));
            for (long seed = 0; seed < 8; seed++) {
                pair.Reset(seed);
                AssertKeyAndStateSame($"seed {seed}, after the reset", pair, dotnet);
                IActionSource actions = ActionSources.Sampled(seed);
                actions.Start(pair);
                while (pair.StepsTaken < 200) {
                    using ParityAction action = actions.Next(pair);
                    pair.Step(action);
                    AssertKeyAndStateSame($"seed {seed}, after step {pair.StepsTaken}", pair, dotnet);
                }
            }
        }

        /// <summary>
        ///     Full torque the way the pendulum swings, for 600 steps (on Gym.NET's state, which the pair holds equal to
        ///     Gymnasium's): it pumps itself over the top and spins at the speed limit, so its angle grows to hundreds of radians,
        ///     through the reward's floor modulo and the wider ranges of the observation's <c>sin</c>/<c>cos</c>.
        /// </summary>
        [TestMethod]
        public void GymNet_WindingUp_MatchesGymnasium() {
            SkipOffXlaFmaCpu("Pendulum's transition and reward");
            var dotnet = new PendulumJaxEnv();
            using var pair = new GymPair(PyGymEnv.Make(Id), new GymNetEnv(dotnet));
            pair.Reset(3);
            for (int step = 1; step <= 600; step++) {
                float speed = dotnet.State!.ToArray<float>()[1];
                using ParityAction action = ParityAction.Continuous(np.array(new[] { speed >= 0 ? 2f : -2f }));
                pair.Step(action);
                AssertKeyAndStateSame($"after step {step}", pair, dotnet);
            }

            float theta = dotnet.State!.ToArray<float>()[0];
            Assert.IsTrue(Math.Abs(theta) > 50, $"the pendulum wound up (theta = {theta})");
        }

        /// <summary>
        ///     Every torque form, each on a fresh seeded reset and followed by a step with <c>[0.0]</c>: the dtypes jit converts
        ///     (float64 rounded or infinite, float16 kept in float16 by the weak constants, the integers and bools as float32
        ///     after the clip, int64 and uint64 wrapped), values beyond the clip and NaN, a longer action (its first entry), an
        ///     action of two dimensions (the state grows an axis and <c>float(reward)</c> fails, after the state moved), and the
        ///     ones JAX refuses (0-d and empty: <c>IndexError</c>; complex: <c>clip</c>'s <c>ValueError</c>).
        /// </summary>
        [TestMethod]
        public void GymNet_TorqueForms_MatchGymnasium() {
            SkipOffXlaFmaCpu("Pendulum's transition and reward");
            var forms = new (string Text, Func<NDArray> Action)[] {
                ("float32 [0.5]", () => np.array(new[] { 0.5f })), ("float32 [3.0]", () => np.array(new[] { 3f })), ("float32 [-2.5]", () => np.array(new[] { -2.5f })),
                ("float32 [2.0]", () => np.array(new[] { 2f })), ("float32 [-0.0]", () => np.array(new[] { -0f })), ("float32 [1e-40]", () => np.array(new[] { 1e-40f })),
                ("float64 [1.0000000001]", () => np.array(new[] { 1.0000000001 })), ("float64 [0.3]", () => np.array(new[] { 0.3 })),
                ("float64 [1e300]", () => np.array(new[] { 1e300 })), ("float64 [-inf]", () => np.array(new[] { double.NegativeInfinity })),
                ("float16 [1.5]", () => np.array(new[] { (Half)1.5 })), ("float16 [0.3]", () => np.array(new[] { (Half)0.3 })), ("float16 [3.0]", () => np.array(new[] { (Half)3 })),
                ("float16 [-1.999]", () => np.array(new[] { (Half)(-1.999) })), ("int32 [1]", () => np.array(new[] { 1 })), ("int64 [-5]", () => np.array(new[] { -5L })),
                ("int64 [2**40] (wraps to 0)", () => np.array(new[] { 1099511627776L })), ("uint8 [255]", () => np.array(new byte[] { 255 })),
                ("int8 [-128]", () => np.array(new sbyte[] { -128 })), ("uint64 [2**64 - 1]", () => np.array(new[] { ulong.MaxValue })),
                ("bool [True]", () => np.array(new[] { true })), ("bool [False]", () => np.array(new[] { false })),
                ("float32 [0.5, 7.0]", () => np.array(new[] { 0.5f, 7f })), ("float32 [[0.5]]", () => np.array(new[,] { { 0.5f } })),
                ("float32 [[0.5, -1.0]]", () => np.array(new[,] { { 0.5f, -1f } })), ("float32 0-d 0.5", () => NDArray.Scalar(0.5f)),
                ("float32 []", () => np.array(Array.Empty<float>())), ("complex64 [1+1j]", () => np.array(new[] { new Complex(1, 1) })),
            };
            var dotnet = new PendulumJaxEnv();
            using var pair = new GymPair(PyGymEnv.Make(Id), new GymNetEnv(dotnet));
            foreach ((string text, Func<NDArray> form) in forms) {
                pair.Reset(5);
                NDArray value = form();
                using ParityAction action = value.ndim == 0 ? ParityAction.Scalar(value) : ParityAction.Continuous(value);
                pair.Step(action);
                AssertKeyAndStateSame($"step({text})", pair, dotnet);
                using (ParityAction after = ParityAction.Continuous(np.array(new[] { 0f })))
                    pair.Step(after);
                AssertKeyAndStateSame($"the step after step({text})", pair, dotnet);
            }
        }

        /// <summary>
        ///     Python scalars through the untyped step: every number is 0-d, so <c>clip(action)[0]</c> raises JAX's
        ///     <c>IndexError</c>; an int beyond int32 fails at jit's parsing and <c>None</c> in <c>clip</c>; each after the key was split.
        /// </summary>
        [TestMethod]
        public void GymNet_PythonScalars_RaiseAsGymnasium() {
            var values = new (string Text, object? Value)[] { ("1.0", 1.0), ("0", 0L), ("True", true), ("2**31", 2147483648L), ("None", null) };
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.phys2d.pendulum.PendulumJaxEnv());
            using var dotnet = new PendulumJaxEnv();
            IEnv untyped = dotnet;
            Outcome.CapturePython(() => Python.gymnasium.Env.reset(python.Object, 7)).Expect("reset(seed=7)");
            ((IDisposable)dotnet.Reset(7).Observation).Dispose();
            foreach ((string text, object? value) in values) {
                Outcome pythonStep = Outcome.CapturePython(() => {
                    using PyObject action = PyConvert.ToPython(value);
                    return Python.gymnasium.Env.step(python.Object, action);
                });
                FrozenLakeLiveParityTests.AssertStepSame($"step({text})", pythonStep, Outcome.Capture(() => FrozenLakeLiveParityTests.StepTuple(untyped.Step(value))));
                AssertKeyAndStateSame($"after step({text})", python.Object, dotnet);
            }
        }

        /// <summary>A step before any reset raises Python's <c>AttributeError</c> for <c>state</c>, after the key was split.</summary>
        [TestMethod]
        public void GymNet_StepBeforeReset_RaisesAsGymnasium() {
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.phys2d.pendulum.PendulumJaxEnv());
            using var dotnet = new PendulumJaxEnv();
            Phys2dCartPoleLiveParityTests.SameKey(python.Object, key => dotnet.Rng = key);
            using (NDArray action = np.array(new[] { 1f })) {
                Outcome pythonStep = Outcome.CapturePython(() => {
                    using PyObject value = action.ToNumpyCopy();
                    return Python.gymnasium.Env.step(python.Object, value);
                });
                ByteContract.AssertSame("step([1.0]) before reset", pythonStep, Outcome.Capture(() => dotnet.Step(action)));
            }

            ByteContract.AssertSame("rng after the failed step", Outcome.CapturePython(() => python.Object.GetAttr("rng")), Outcome.Capture(() => dotnet.Rng));
        }

        /// <summary>Seeds through <c>PRNGKey</c>'s int64 path, the <c>OverflowError</c> from 2^63, a negative seed's error, an unseeded reset.</summary>
        [TestMethod]
        public void GymNet_Seeds_MatchGymnasium() {
            BigInteger[] seeds = { 0, 1, 42, int.MaxValue, 2147483648L, uint.MaxValue, 4294967301L, long.MaxValue, BigInteger.Pow(2, 63), -1 };
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.phys2d.pendulum.PendulumJaxEnv());
            using var dotnet = new PendulumJaxEnv();
            Outcome.CapturePython(() => Python.gymnasium.Env.reset(python.Object, 3)).Expect("reset(seed=3)");
            ((IDisposable)dotnet.Reset(3).Observation).Dispose();
            foreach (BigInteger seed in seeds) {
                Outcome pythonReset = Outcome.CapturePython(() => {
                    using PyObject value = PyConvert.ToPython(seed);
                    return Python.gymnasium.Env.reset(python.Object, value);
                });
                ByteContract.AssertSame($"reset(seed={seed})", pythonReset, Outcome.Capture(() => ResetTuple(dotnet.Reset(seed))));
                AssertKeyAndStateSame($"after reset(seed={seed})", python.Object, dotnet);
            }

            ByteContract.AssertSame("reset() unseeded", Outcome.CapturePython(() => Python.gymnasium.Env.reset(python.Object)), Outcome.Capture(() => ResetTuple(dotnet.Reset())));
            AssertKeyAndStateSame("after reset()", python.Object, dotnet);
        }

        /// <summary>
        ///     <c>rgb_array</c> frames after the reset and every step of two seeded episodes, and at injected float32 and float64
        ///     states (every quarter turn, wound up, subnormal, huge), and the angles pygame cannot draw (NaN, the infinities).
        /// </summary>
        [TestMethod]
        public void GymNet_Frames_MatchGymnasium() {
            SkipOffReferencePlatform("pygame's rotate_rad cos/sin");
            var dotnet = new PendulumJaxEnv(renderMode: "rgb_array");
            using var pair = new GymPair(PyGymEnv.Make(Id, renderMode: "rgb_array"), new GymNetEnv(dotnet));
            foreach (long seed in new long[] { 9, 10 }) {
                PairRun run = pair.Run(seed, ActionSources.Sampled(seed), maxSteps: 40, frameEvery: 1);
                TestContext.WriteLine(run.ToString());
            }

            double[] angles = {
                0, Math.PI / 2, Math.PI, -Math.PI / 2, 3 * Math.PI / 2, 0.123456789, -2.5, 1000, -1e-40, 1e30, double.NaN, double.PositiveInfinity, double.NegativeInfinity,
            };
            foreach (double theta in angles) {
                foreach (bool single in new[] { true, false }) {
                    string label = $"render() at the {(single ? "float32" : "float64")} angle {ValueFacts.FormatNumber(theta)}";
                    InjectState(pair, dotnet, new[] { theta, 0.25 }, single);
                    RenderOutcome.AssertSame(label, pair.Python.TryRender(), RenderOutcome.Capture(() => RenderGymNet(dotnet)));
                }
            }
        }

        /// <summary>
        ///     The render errors: before a reset (<c>AttributeError</c>), after <c>close()</c> (<c>cannot unpack non-iterable
        ///     NoneType object</c>), and without <c>rgb_array</c> (<c>NotImplementedError</c>); a second close does nothing.
        /// </summary>
        [TestMethod]
        public void GymNet_RenderErrors_MatchGymnasium() {
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.phys2d.pendulum.PendulumJaxEnv("rgb_array"));
            using var dotnet = new PendulumJaxEnv(renderMode: "rgb_array");
            ByteContract.AssertSame("render() before reset", Outcome.CapturePython(() => Python.gymnasium.Env.render(python.Object)), Outcome.Capture(() => RenderFrame(dotnet)));
            Outcome.CapturePython(() => Python.gymnasium.Env.reset(python.Object, 2)).Expect("reset(seed=2)");
            ((IDisposable)dotnet.Reset(2).Observation).Dispose();
            ByteContract.AssertSame("render() after reset", Outcome.CapturePython(() => Python.gymnasium.Env.render(python.Object)), Outcome.Capture(() => RenderFrame(dotnet)));
            PythonRuntime.Run(() => Python.gymnasium.Env.close(python.Object));
            dotnet.Close();
            ByteContract.AssertSame("render() after close", Outcome.CapturePython(() => Python.gymnasium.Env.render(python.Object)), Outcome.Capture(() => RenderFrame(dotnet)));
            PythonRuntime.Run(() => Python.gymnasium.Env.close(python.Object));
            dotnet.Close();

            foreach (string? mode in new[] { null, "human" }) {
                using PyRef other = PyRef.Of(() => Python.gymnasium.envs.phys2d.pendulum.PendulumJaxEnv(mode));
                using var otherDotNet = new PendulumJaxEnv(renderMode: mode);
                Outcome.CapturePython(() => Python.gymnasium.Env.reset(other.Object, 2)).Expect("reset(seed=2)");
                ((IDisposable)otherDotNet.Reset(2).Observation).Dispose();
                ByteContract.AssertSame($"render() with render_mode={mode ?? "None"}", Outcome.CapturePython(() => Python.gymnasium.Env.render(other.Object)),
                    Outcome.Capture(() => otherDotNet.Render()));
            }
        }

        /// <summary>
        ///     The jitted functional env called directly, with the defaults compiled in and with params traced: <c>initial</c>
        ///     for 40 keys per params, then <c>transition</c>, <c>observation</c>, <c>reward</c> and <c>terminal</c> from 120 random
        ///     float32 states and torques (beyond the clip too), the angles spread to 1e30, subnormals and the speed limit included.
        /// </summary>
        [TestMethod]
        public void GymNet_FunctionalEnv_MatchesGymnasium() {
            SkipOffXlaFmaCpu("Pendulum's functions");
            var paramSets = new (string Text, Dictionary<string, object?>? Kwargs)[] {
                ("compiled defaults", null), ("PendulumParams()", new Dictionary<string, object?>()),
                ("g=9.81", new Dictionary<string, object?> { ["g"] = 9.81 }),
                ("m=2.0, l=0.5", new Dictionary<string, object?> { ["m"] = 2.0, ["l"] = 0.5 }),
                ("dt=0.1, max_speed=4.0", new Dictionary<string, object?> { ["dt"] = 0.1, ["max_speed"] = 4.0 }),
                ("high_x=1.0, high_y=0.5", new Dictionary<string, object?> { ["high_x"] = 1.0, ["high_y"] = 0.5 }),
            };
            using PyRef python = PyRef.Of(() => {
                using PyObject env = Python.gymnasium.envs.phys2d.pendulum.PendulumJaxEnv();
                return Python.gymnasium.envs.tabular.FunctionalJaxEnv.func_env(env);
            });
            using var env = new PendulumJaxEnv();
            PendulumFunctional dotnet = env.FuncEnv;
            var random = new Random(125);
            foreach ((string text, Dictionary<string, object?>? kwargs) in paramSets) {
                using PyRef pythonParams = kwargs is null ? PyRef.Of(() => PyConvert.ToPython(null)) : PyRef.Of(() => Python.gymnasium.envs.phys2d.pendulum.PendulumParams(kwargs));
                PendulumParams? dotnetParams = kwargs is null ? null : dotnet.GetDefaultParams(kwargs);
                for (int k = 0; k < 40; k++) {
                    using NDArray key = np.array(new[] { (uint)random.NextInt64(0, 1L << 32), (uint)random.NextInt64(0, 1L << 32) });
                    ByteContract.AssertSame($"{text}: initial(key #{k})", Outcome.CapturePython(() => {
                        using PyObject rng = key.ToNumpyCopy();
                        return Python.gymnasium.envs.phys2d.FuncEnv.initial(python.Object, rng, Params(pythonParams));
                    }), Outcome.Capture(() => dotnet.Initial(key, dotnetParams)));
                }

                using NDArray stepKey = np.array(new uint[] { 3, 4 });
                for (int i = 0; i < 120; i++) {
                    (float[] values, float torque) = RandomState(random, i);
                    using NDArray state = np.array(values);
                    using NDArray action = np.array(new[] { torque });
                    string what = $"{text}: state #{i} [{string.Join(", ", values.Select(v => ValueFacts.FormatNumber(v)))}] torque {ValueFacts.FormatNumber(torque)}";
                    AssertFunctionsSame(what, python.Object, pythonParams, dotnet, dotnetParams, state, action, stepKey);
                }
            }
        }

        /// <summary>
        ///     <c>options</c> reach the functional env's attributes (here <c>max_torque</c>, which clips the torque and sets
        ///     nothing else, and a new name); another keyword is <c>make</c>'s wrapped <c>TypeError</c> naming the class it failed
        ///     on (Gymnasium's text names <c>FuncEnv.__init__()</c>; the deviation pinned with the tabular envs).
        /// </summary>
        [TestMethod]
        public void GymNet_Options_MatchGymnasium() {
            SkipOffXlaFmaCpu("Pendulum's transition and reward");
            var options = new Dictionary<string, object?> { ["max_torque"] = 1.0, ["note"] = "n" };
            var kwargs = new Dictionary<string, object?> { ["options"] = options };
            IEnv stack = Gymnasium.Make(Id, kwargs);
            var dotnet = (PendulumJaxEnv)stack.Unwrapped;
            using (var pair = new GymPair(PyGymEnv.Make(Id, kwargs, viaMake: true), new GymNetEnv(stack))) {
                pair.Reset(4);
                foreach (float torque in new[] { 1.5f, -0.5f, -3f }) {
                    using ParityAction action = ParityAction.Continuous(np.array(new[] { torque }));
                    pair.Step(action);
                    AssertKeyAndStateSame($"after torque {torque} with max_torque=1.0", pair, dotnet);
                }

                Assert.AreEqual("n", PyAttributes.GetAttr(dotnet.FuncEnv, "note"));
            }

            Outcome pythonError = Outcome.CapturePython(() => {
                using var id = new PyString(Id);
                return Python.evalStmts("result = gym.make(env_id, foo=1)\n", "result", ("gym", PythonRuntime.Import("gymnasium")), ("env_id", id));
            });
            Outcome dotnetError = Outcome.Capture(() => Gymnasium.Make(Id, new Dictionary<string, object?> { ["foo"] = 1L }));
            Assert.AreEqual(ExceptionMap.DotNetTypeFor(pythonError.Raised!.Type), dotnetError.Raised!.Type, $"the unexpected keyword's error type: python {pythonError.Raised} vs dotnet {dotnetError.Raised}");
            Assert.AreEqual($"FuncEnv.__init__() got an unexpected keyword argument 'foo' was raised from the environment creator for {Id} with kwargs ({{'foo': 1}})", pythonError.Raised.Message);
            Assert.AreEqual($"PendulumJaxEnv.__init__() got an unexpected keyword argument 'foo' was raised from the environment creator for {Id} with kwargs ({{'foo': 1}})", dotnetError.Raised.Message);
        }

        /// <summary>The spaces: <c>Box(-inf, inf, (3,), float32)</c> observations and <c>Box(-2, 2, (1,), float32)</c> torques (<c>repr</c>, bounds, seeded samples).</summary>
        [TestMethod]
        public void GymNet_Spaces_MatchGymnasium() {
            using IEnv stack = Gymnasium.Make(Id);
            IEnv env = stack.Unwrapped;
            ClassicSpaces.AssertBoxSame("observation_space", Id, made => Python.gymnasium.Env.observation_space(made), (Gym.Spaces.Box)env.ObservationSpace);
            ClassicSpaces.AssertActionSpaceSame(Id, env.ActionSpace);
        }

        /// <summary><c>metadata</c>: the single env's, at 30 frames a second and with <c>autoreset_mode</c> (the vector env's has none).</summary>
        [TestMethod]
        public void GymNet_Metadata_MatchesGymnasium() {
            ValueFacts python = Outcome.CapturePython(() => {
                using PyObject env = Python.gymnasium.envs.phys2d.pendulum.PendulumJaxEnv();
                return Python.builtins.getattr(env, "metadata");
            }).Expect("metadata");
            using var dotnet = new PendulumJaxEnv();
            ByteContract.AssertSame("metadata", Outcome.Returned(python), Outcome.Returned(ValueFacts.Of(dotnet.Metadata)));
        }

        /// <summary><c>make(id)</c>'s stack (<c>TimeLimit(OrderEnforcing(env))</c>): its <c>str</c>, and seeded sampled episodes through the truncation at 200.</summary>
        [TestMethod]
        public void GymNet_MakeStack_MatchesGymnasium() {
            SkipOffXlaFmaCpu("Pendulum's transition and reward");
            ValueFacts python = Outcome.CapturePython(() => {
                using PyObject made = Python.gymnasium.make(Id);
                return Python.builtins.str(made);
            }).Expect("str(make(id))");
            using (IEnv made = Gymnasium.Make(Id))
                ByteContract.AssertSame("str(make(id))", Outcome.Returned(python), Outcome.Returned(ValueFacts.FromText(made.ToString()!)));
            using var pair = new GymPair(PyGymEnv.Make(Id, viaMake: true), new GymNetEnv(Gymnasium.Make(Id)));
            for (long seed = 300; seed < 302; seed++) {
                PairRun run = pair.Run(seed, ActionSources.Sampled(seed), maxSteps: 250);
                Assert.AreEqual(200, run.Steps, "the episode truncates at 200");
                Assert.IsTrue(run.Ended, "by the time limit");
            }
        }

        /// <summary>
        ///     The vector env through <c>make_vec</c>'s default (the vector entry point), several batch sizes: 250 steps of the
        ///     batched action space's seeded samples, every result whole (rewards as float64) and the state, key, counters and
        ///     pending autoresets after every call, through the truncations at 200 and their autoresets.
        /// </summary>
        /// <param name="numEnvs">The batch size.</param>
        [TestMethod]
        [DataRow(1)]
        [DataRow(2)]
        [DataRow(3)]
        [DataRow(8)]
        [DataRow(13)]
        [DataRow(33)]
        public void GymNet_VectorEpisodes_MatchGymnasium(int numEnvs) {
            SkipOffXlaVectorReferenceCpu("the vmapped Pendulum step");
            using PyRef python = PyRef.Of(() => Python.gymnasium.make_vec(Id, numEnvs));
            using IVectorEnv dotnet = Gymnasium.MakeVec(Id, numEnvs: numEnvs);
            Assert.IsTrue(dotnet is PendulumJaxVectorEnv, "make_vec's default for phys2d/Pendulum is its vector entry point.");
            Phys2dCartPoleLiveParityTests.VectorLockstep($"{Id} x{numEnvs}", python, dotnet, seed: numEnvs, steps: 250);
        }

        /// <summary>Truncation and its autoresets at a 25-step limit, and a limit of 0, which never truncates.</summary>
        /// <param name="maxEpisodeSteps">The <c>max_episode_steps</c> keyword.</param>
        /// <param name="steps">How many steps to run.</param>
        [TestMethod]
        [DataRow(25, 120)]
        [DataRow(0, 60)]
        public void GymNet_VectorTruncations_MatchGymnasium(int maxEpisodeSteps, int steps) {
            SkipOffXlaVectorReferenceCpu("the vmapped Pendulum step");
            var kwargs = new Dictionary<string, object?> { ["max_episode_steps"] = (long)maxEpisodeSteps };
            using PyRef python = PyRef.Of(() => Python.gymnasium.make_vec(Id, 4, null, null, kwargs));
            using IVectorEnv dotnet = Gymnasium.MakeVec(Id, numEnvs: 4, kwargs: new Info(kwargs));
            Phys2dCartPoleLiveParityTests.VectorLockstep($"{Id} x4 max_episode_steps={maxEpisodeSteps}", python, dotnet, seed: 23, steps: steps);
        }

        /// <summary>
        ///     The vector env's own surface: <c>make_vec</c>'s warning for its metadata without <c>autoreset_mode</c>, <c>str</c>,
        ///     the spaces, the metadata, a step before reset, <c>None</c> and <c>(num_envs,)</c> torques (JAX's
        ///     <c>ValueError</c> and <c>IndexError</c>), a float16 batch and a batch of longer rows, and the render's errors.
        /// </summary>
        [TestMethod]
        public void GymNet_VectorSurface_MatchesGymnasium() {
            const string makeVecWithWarnings =
                "import warnings\n" +
                "import gymnasium as gym\n" +
                "with warnings.catch_warnings(record=True) as caught:\n" +
                "    warnings.simplefilter('always')\n" +
                "    made = gym.make_vec(env_id, 3, render_mode='rgb_array')\n" +
                "result = (made, [(w.category.__name__, str(w.message)) for w in caught])\n";
            using PyRef made = PyRef.Of(() => {
                using var id = new PyString(Id);
                return Python.evalStmts(makeVecWithWarnings, "result", ("env_id", id));
            });
            using PyRef python = PyRef.Of(() => made.Object[0]);
            IVectorEnv dotnet;
            List<(string, string)> dotnetWarnings;
            using (WarningCatcher catcher = Warnings.Catch()) {
                dotnet = Gymnasium.MakeVec(Id, numEnvs: 3, kwargs: new Info { ["render_mode"] = "rgb_array" });
                dotnetWarnings = catcher.Records.Select(w => (w.Category.ToString(), w.Message)).ToList();
            }

            using (dotnet) {
                ByteContract.AssertSame("make_vec's warnings", Outcome.CapturePython(() => made.Object[1]),
                    Outcome.Returned(ValueFacts.Of(dotnetWarnings.Select(w => (object?)new object?[] { w.Item1, w.Item2 }).ToList())));
                ByteContract.AssertSame("str", Outcome.CapturePython(() => Python.builtins.str(python.Object)), Outcome.Returned(ValueFacts.FromText(dotnet.ToString()!)));
                foreach (string space in new[] { "observation_space", "action_space", "single_observation_space", "single_action_space" }) {
                    ByteContract.AssertSame($"repr({space})", Outcome.CapturePython(() => {
                        using PyObject value = Python.builtins.getattr(python.Object, space);
                        return Python.builtins.repr(value);
                    }), Outcome.Returned(ValueFacts.FromText(PyAttributes.GetAttr(dotnet, space)!.ToString()!)));
                }

                ByteContract.AssertSame("metadata", Outcome.CapturePython(() => Python.builtins.getattr(python.Object, "metadata")), Outcome.Returned(ValueFacts.Of(dotnet.Metadata)));
                Phys2dCartPoleLiveParityTests.SameKey(python.Object, key => ((PendulumJaxVectorEnv)dotnet).Rng = key);
                using (NDArray early = np.array(new[,] { { 0.5f }, { 1f }, { -1f } }))
                    AssertVectorStepSame("step before reset", python, dotnet, early);
                Phys2dCartPoleLiveParityTests.AssertVectorAttributesSame("after the step before reset", python, dotnet);
                ByteContract.AssertSame("render() before reset", Outcome.CapturePython(() => Python.gymnasium.Env.render(python.Object)), Outcome.Capture(() => dotnet.Render()));
                ByteContract.AssertSame("reset(seed=4)", Outcome.CapturePython(() => Python.gymnasium.Env.reset(python.Object, 4)),
                    Outcome.Capture(() => VectorEnvLiveParityTests.ResetTuple(dotnet.Reset(4))));

                ByteContract.AssertSame("step(None)", Outcome.CapturePython(() => {
                    using PyObject none = PyConvert.ToPython(null);
                    return Python.gymnasium.Env.step(python.Object, none);
                }), Outcome.Capture(() => VectorEnvLiveParityTests.StepTuple(dotnet.Step(null))));
                using (NDArray flat = np.array(new[] { 0.5f, 1f, -1f }))
                    AssertVectorStepSame("step of (3,) torques", python, dotnet, flat);
                using (NDArray half = np.array(new[,] { { (Half)1.5 }, { (Half)0.3 }, { (Half)(-3) } }))
                    AssertVectorStepSame("step of float16 torques", python, dotnet, half);
                using (NDArray rows = np.array(new[,] { { 0.5f, 9f }, { 1f, 9f }, { -1f, 9f } }))
                    AssertVectorStepSame("step of (3, 2) torques", python, dotnet, rows);
                Phys2dCartPoleLiveParityTests.AssertVectorAttributesSame("after the odd steps", python, dotnet);
                ByteContract.AssertSame("render() after reset", Outcome.CapturePython(() => Python.gymnasium.Env.render(python.Object)), Outcome.Capture(() => dotnet.Render()));
                PythonRuntime.Run(() => Python.gymnasium.Env.close(python.Object));
                dotnet.Close();
            }
        }

        /// <summary>Steps both vector envs with the same torques and compares the results whole, the rewards widened to float64.</summary>
        /// <param name="what">The call, for the report.</param>
        /// <param name="python">Gymnasium's vector env.</param>
        /// <param name="dotnet">Gym.NET's vector env.</param>
        /// <param name="actions">The torques.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        private static void AssertVectorStepSame(string what, PyRef python, IVectorEnv dotnet, NDArray actions) {
            const string stepFloat64Rewards =
                "import numpy as np\n" +
                "o, r, te, tr, i = env.step(actions)\n" +
                "result = (o, np.asarray(r, dtype=np.float64), te, tr, i)\n";
            ByteContract.AssertSame(what, Outcome.CapturePython(() => {
                using PyObject value = actions.ToNumpyCopy();
                return Python.evalStmts(stepFloat64Rewards, "result", ("env", python.Object), ("actions", value));
            }), Outcome.Capture(() => VectorEnvLiveParityTests.StepTuple(dotnet.Step(actions))));
        }

        /// <summary>
        ///     Calls the four step functions on both sides for one state and torque and compares each result: <c>transition</c>,
        ///     then <c>observation</c> and <c>terminal</c> of its next state, and <c>reward</c> of the transition.
        /// </summary>
        /// <param name="what">The case, for the report.</param>
        /// <param name="python">Gymnasium's jitted functional env.</param>
        /// <param name="pythonParams">Gymnasium's params, or <c>None</c> to leave the keyword out.</param>
        /// <param name="dotnet">Gym.NET's functional env.</param>
        /// <param name="dotnetParams">Gym.NET's params, or <see langword="null"/> for the compiled defaults.</param>
        /// <param name="state">The float32 state.</param>
        /// <param name="action">The torque.</param>
        /// <param name="key">The key.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        private static void AssertFunctionsSame(string what, PyObject python, PyRef pythonParams, PendulumFunctional dotnet, PendulumParams? dotnetParams,
            NDArray state, NDArray action, NDArray key) {
            using PyRef pythonNext = PyRef.Of(() => {
                using PyObject s = state.ToNumpyCopy();
                using PyObject a = action.ToNumpyCopy();
                using PyObject k = key.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.transition(python, s, a, k, Params(pythonParams));
            });
            using NDArray next = dotnet.Transition(state, action, key, dotnetParams);
            ValueFacts pythonState = PythonRuntime.Run(() => ValueFacts.FromPython(pythonNext.Object));
            ByteContract.AssertSame($"{what}: transition", Outcome.Returned(pythonState), Outcome.Returned(ValueFacts.Of(next)));
            ByteContract.AssertSame($"{what}: observation", Outcome.CapturePython(() => {
                using PyObject k = key.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.observation(python, pythonNext.Object, k, Params(pythonParams));
            }), Outcome.Capture(() => dotnet.Observation(next, key, dotnetParams)));
            ByteContract.AssertSame($"{what}: reward", Outcome.CapturePython(() => {
                using PyObject s = state.ToNumpyCopy();
                using PyObject a = action.ToNumpyCopy();
                using PyObject k = key.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.reward(python, s, a, pythonNext.Object, k, Params(pythonParams));
            }), Outcome.Capture(() => dotnet.Reward(state, action, next, key, dotnetParams)));
            ByteContract.AssertSame($"{what}: terminal", Outcome.CapturePython(() => {
                using PyObject k = key.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.terminal(python, pythonNext.Object, k, Params(pythonParams));
            }), Outcome.Capture(() => dotnet.Terminal(next, key, dotnetParams)));
        }

        /// <summary>The params to pass, or <see langword="null"/> to leave the keyword out (a held <c>None</c> stands for that).</summary>
        /// <param name="params">The held params or <c>None</c>.</param>
        /// <returns>The params object, or <see langword="null"/>. Must run under the GIL.</returns>
        private static PyObject? Params(PyRef @params) => @params.Object.IsNone() ? null : @params.Object;

        /// <summary>
        ///     A float32 state and torque for the functional cells: the first ones at the edges (zero, the speed limit, subnormals,
        ///     the angle at multiples of pi, huge), then random speeds and torques in [-3, 3] with angles spread log-uniformly
        ///     from 1e-3 to 1e30, either sign.
        /// </summary>
        /// <param name="random">The generator.</param>
        /// <param name="index">The state's index.</param>
        /// <returns>The two state values and the torque.</returns>
        private static (float[] State, float Torque) RandomState(Random random, int index) {
            (float[], float)[] edges = {
                (new[] { 0f, 0f }, 0f), (new[] { 3.1415927f, 8f }, 2f), (new[] { -3.1415927f, -8f }, -2f), (new[] { 1e-40f, -1e-40f }, 1e-40f),
                (new[] { 6.2831855f, 7.99f }, 2.5f), (new[] { -9.424778f, 0.5f }, -1f), (new[] { 1e30f, -1f }, 0.5f), (new[] { 3.4e38f, 3f }, -3f),
            };
            if (index < edges.Length)
                return edges[index];
            double magnitude = Math.Pow(10, -3 + random.NextDouble() * 33);
            float theta = (float)(random.Next(2) == 0 ? magnitude : -magnitude);
            return (new[] { theta, (float)((random.NextDouble() * 2 - 1) * 9) }, (float)((random.NextDouble() * 2 - 1) * 3));
        }

        /// <summary>Compares both sides' key and state after a call of a pair (the unwrapped envs' <c>rng</c> and <c>state</c>).</summary>
        /// <param name="what">Where in the run, for the report.</param>
        /// <param name="pair">The pair.</param>
        /// <param name="dotnet">Gym.NET's env in the pair.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        private static void AssertKeyAndStateSame(string what, GymPair pair, PendulumJaxEnv dotnet) {
            ByteContract.AssertSame($"{what}: rng", pair.Python.GetAttribute("rng"), Outcome.Capture(() => dotnet.Rng));
            ByteContract.AssertSame($"{what}: state", pair.Python.GetAttribute("state"), Outcome.Capture(() => dotnet.State, disposeResult: false));
        }

        /// <summary>Compares both sides' key and state after a call on a bare Gymnasium env.</summary>
        /// <param name="what">Where in the run, for the report.</param>
        /// <param name="python">Gymnasium's env, unwrapped.</param>
        /// <param name="dotnet">Gym.NET's env.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        private static void AssertKeyAndStateSame(string what, PyObject python, PendulumJaxEnv dotnet) {
            ByteContract.AssertSame($"{what}: rng", Outcome.CapturePython(() => python.GetAttr("rng")), Outcome.Capture(() => dotnet.Rng));
            ByteContract.AssertSame($"{what}: state", Outcome.CapturePython(() => python.GetAttr("state")), Outcome.Capture(() => dotnet.State, disposeResult: false));
        }

        /// <summary>Writes the same state into both envs, float32 (as the env's own states are) or float64 (drawn in float64).</summary>
        /// <param name="pair">The pair; Gymnasium's env is reached through it.</param>
        /// <param name="dotnet">Gym.NET's env in the pair.</param>
        /// <param name="values">The state's values.</param>
        /// <param name="single">Whether the state is float32.</param>
        /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
        private static void InjectState(GymPair pair, PendulumJaxEnv dotnet, double[] values, bool single) {
            using NDArray state = single ? np.array(values.Select(v => (float)v).ToArray()) : np.array(values);
            pair.Python.WithUnwrapped(env => {
                using PyObject value = state.ToNumpyCopy();
                Python.gymnasium.envs.tabular.FunctionalJaxEnv.state(env, value);
            });
            // The env keeps the array it is given as its own.
            dotnet.State = state.copy();
        }

        /// <summary>A reset's result as Gymnasium's <c>(obs, info)</c> tuple, the observation handed over to the caller.</summary>
        /// <param name="reset">The reset's result.</param>
        /// <returns>The tuple.</returns>
        private static object?[] ResetTuple(ResetResult<NDArray> reset) => new object?[] { reset.Observation, reset.Info };

        /// <summary>The env's frame, the array of its <c>rgb_array</c> render.</summary>
        /// <param name="env">The env.</param>
        /// <returns>The frame.</returns>
        /// <exception cref="InvalidCastException">Thrown when the render returned no frame.</exception>
        private static NDArray RenderFrame(PendulumJaxEnv env) => ((RenderResult.Rgb)env.Render()).Frame;

        /// <summary>Gym.NET's <c>render()</c> of an <c>rgb_array</c> env as a harness frame.</summary>
        /// <param name="env">The env.</param>
        /// <returns>The frame.</returns>
        /// <exception cref="InvalidCastException">Thrown when the render returned no frame.</exception>
        private static Frame? RenderGymNet(PendulumJaxEnv env) {
            using NDArray frame = RenderFrame(env);
            return new Frame((int)frame.shape[0], (int)frame.shape[1], frame.ToArray<byte>());
        }
    }
}
