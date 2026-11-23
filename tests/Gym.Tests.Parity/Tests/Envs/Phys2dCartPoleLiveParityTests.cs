using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Gym.Environments.Envs.Phys2d;
using Gym.Envs;
using Gym.Exceptions;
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
    ///     phys2d/CartPole-v0 and -v1 against Gymnasium's <c>CartPoleJaxEnv</c> and <c>CartPoleJaxVectorEnv</c> on JAX 0.12.1
    ///     (DR-125…DR-127), live and in lockstep with Gym.NET's <see cref="CartPoleJaxEnv"/> and
    ///     <see cref="CartPoleJaxVectorEnv"/>: sampled episodes past the pole's fall and balanced ones, with the key and the
    ///     float32 state after every call; every action form jit takes; Python scalars through the untyped step; seeds; frames
    ///     at the states the env makes and at injected float32 and float64 ones; the render errors; the jitted functional env
    ///     with the defaults compiled in and with traced params; options, spaces, metadata, <c>make</c>'s stacks; and the
    ///     vector env at the batch sizes around XLA's remainder rule, its truncations, autoresets and errors.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     Gymnasium's numbers are XLA's compiled program on this CPU; Gym.NET computes the program measured on the reference
    ///     CPU (DR-126), so the single-env cells need FMA and the vector cells a CPU like the reference one (DR-127):
    ///     elsewhere they report Inconclusive. Gymnasium's states and observations are JAX arrays, which the harness describes
    ///     through <c>np.asarray</c>.
    ///     </para>
    ///     Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L264">gymnasium/envs/phys2d/cartpole.py</see>.
    /// </remarks>
    [TestClass]
    public sealed class Phys2dCartPoleLiveParityTests : ParityTestBase {
        /// <summary>The id compared (CartPole-v0 differs only in its registration).</summary>
        private const string Id = "phys2d/CartPole-v1";

        /// <summary>Steps a vector env and returns the step with its float32 rewards widened to float64 (Gym.NET's rewards are float64, DR-08).</summary>
        private const string StepFloat64RewardsStatements =
            "import numpy as np\n" +
            "o, r, te, tr, i = env.step(actions)\n" +
            "result = (o, np.asarray(r, dtype=np.float64), te, tr, i)\n";

        /// <summary>The vector env's attributes compared after every call: the batched state, the key, the counters, the pending autoresets.</summary>
        private static readonly string[] VectorAttributes = { "state", "rng", "steps", "prev_done" };

        /// <summary>
        ///     Episodes of seeded sampled actions, 300 steps each, on past the pole's fall (the unwrapped env goes on, so the
        ///     angle grows and the cart leaves the track), the key and the state compared after every call.
        /// </summary>
        [TestMethod]
        public void GymNet_SampledEpisodes_MatchGymnasium() {
            SkipOffXlaFmaCpu("CartPole's transition");
            var dotnet = new CartPoleJaxEnv();
            using var pair = new GymPair(PyGymEnv.Make(Id), new GymNetEnv(dotnet));
            for (long seed = 0; seed < 6; seed++) {
                pair.Reset(seed);
                AssertKeyAndStateSame($"seed {seed}, after the reset", pair, dotnet);
                IActionSource actions = ActionSources.Sampled(seed);
                actions.Start(pair);
                while (pair.StepsTaken < 300) {
                    using ParityAction action = actions.Next(pair);
                    pair.Step(action);
                    AssertKeyAndStateSame($"seed {seed}, after step {pair.StepsTaken}", pair, dotnet);
                }
            }
        }

        /// <summary>
        ///     Long balanced episodes (500 steps, a proportional-derivative controller on Gym.NET's state, which the pair holds
        ///     equal to Gymnasium's): small angles over hundreds of fused steps, the key and the state after every call.
        /// </summary>
        [TestMethod]
        public void GymNet_BalancedEpisodes_MatchGymnasium() {
            SkipOffXlaFmaCpu("CartPole's transition");
            var dotnet = new CartPoleJaxEnv();
            using var pair = new GymPair(PyGymEnv.Make(Id), new GymNetEnv(dotnet));
            foreach (long seed in new long[] { 0, 1, 7, 42 }) {
                pair.Reset(seed);
                for (int step = 1; step <= 500; step++) {
                    using ParityAction action = ParityAction.Discrete(Balance(dotnet));
                    pair.Step(action);
                    AssertKeyAndStateSame($"seed {seed}, after step {step}", pair, dotnet);
                }
            }
        }

        /// <summary>
        ///     Every action form jit takes, each on a fresh seeded reset after one push and followed by another: the dtypes jit
        ///     converts (int64 and uint64 wrapped, float64 rounded to float32 or to infinity, float16, bool, the small integers),
        ///     values whose <c>sign(action - 0.5)</c> is 0 (no force) or follows the wrap, complex actions computed in complex64
        ///     (DR-132: a fractional force, no force for <c>0.5 + 1j</c>, for an infinite imaginary part and where complex64's
        ///     magnitude overflows), and the arrays with dimensions, whose state cannot be stacked (<c>Cannot concatenate
        ///     arrays...</c>); the state and the key after each. Complex actions with NaN parts or an infinite real part make NaN
        ///     speeds whose sign bits are no contract, so <see cref="GymNet_ComplexActions_MatchGymnasium_WithoutTheWarning"/>
        ///     takes those.
        /// </summary>
        [TestMethod]
        public void GymNet_ActionForms_MatchGymnasium() {
            SkipOffXlaFmaCpu("CartPole's transition");
            var forms = new (string Text, Func<NDArray> Action)[] {
                ("int64 1", () => NDArray.Scalar(1L)), ("int64 0", () => NDArray.Scalar(0L)), ("int32 1", () => NDArray.Scalar(1)),
                ("uint8 1", () => NDArray.Scalar((byte)1)), ("int8 -1", () => NDArray.Scalar((sbyte)-1)), ("int16 7", () => NDArray.Scalar((short)7)),
                ("uint16 0", () => NDArray.Scalar((ushort)0)), ("uint32 2**32 - 1", () => NDArray.Scalar(uint.MaxValue)),
                ("bool True", () => NDArray.Scalar(true)), ("bool False", () => NDArray.Scalar(false)),
                ("int64 2**32 (wraps to 0)", () => NDArray.Scalar(4294967296L)), ("int64 2**32 + 1", () => NDArray.Scalar(4294967297L)),
                ("uint64 2**64 - 1", () => NDArray.Scalar(ulong.MaxValue)), ("int64 -2**63", () => NDArray.Scalar(long.MinValue)),
                ("float16 0.5", () => NDArray.Scalar((Half)0.5)), ("float16 0.75", () => NDArray.Scalar((Half)0.75)),
                ("float32 0.5", () => NDArray.Scalar(0.5f)), ("float32 0.50000006", () => NDArray.Scalar(BitConverter.UInt32BitsToSingle(0x3F000001))),
                ("float32 0.49999997", () => NDArray.Scalar(BitConverter.UInt32BitsToSingle(0x3EFFFFFF))), ("float64 0.5000000001 (rounds to 0.5)", () => NDArray.Scalar(0.5000000001)),
                ("float64 0.7", () => NDArray.Scalar(0.7)), ("float64 -3.5", () => NDArray.Scalar(-3.5)), ("float64 1e300 (infinite as float32)", () => NDArray.Scalar(1e300)),
                ("float64 -inf", () => NDArray.Scalar(double.NegativeInfinity)), ("float32 1e-40 (subnormal)", () => NDArray.Scalar(1e-40f)),
                ("int64 [1]", () => np.array(new[] { 1L })), ("int64 [0, 1]", () => np.array(new[] { 0L, 1L })), ("float32 [[1]]", () => np.array(new[,] { { 1f } })),
                ("int64 []", () => np.array(Array.Empty<long>())),
                ("complex 1+1j", () => NDArray.Scalar(new Complex(1, 1))), ("complex 0.2-3j", () => NDArray.Scalar(new Complex(0.2, -3))),
                ("complex 0.5+1j (no force)", () => NDArray.Scalar(new Complex(0.5, 1))), ("complex 1+0j", () => NDArray.Scalar(new Complex(1, 0))),
                ("complex -7.5+7.5j", () => NDArray.Scalar(new Complex(-7.5, 7.5))), ("complex 0.123456789+0.987654321j", () => NDArray.Scalar(new Complex(0.123456789, 0.987654321))),
                ("complex 3e38+3e38j (complex64's |z| overflows: no force)", () => NDArray.Scalar(new Complex(3e38, 3e38))),
                ("complex 1+inf j (no force)", () => NDArray.Scalar(new Complex(1, double.PositiveInfinity))),
                ("complex 1e-40+0j (a subnormal part)", () => NDArray.Scalar(new Complex(1e-40, 0))), ("complex 1e10+1j", () => NDArray.Scalar(new Complex(1e10, 1))),
                ("complex [1+1j, 0.2-3j]", () => np.array(new[] { new Complex(1, 1), new Complex(0.2, -3) })),
            };
            var dotnet = new CartPoleJaxEnv();
            using var pair = new GymPair(PyGymEnv.Make(Id), new GymNetEnv(dotnet));
            foreach ((string text, Func<NDArray> form) in forms) {
                pair.Reset(5);
                using (ParityAction push = ParityAction.Discrete(1))
                    pair.Step(push);
                NDArray value = form();
                using ParityAction action = value.ndim == 0 ? ParityAction.Scalar(value) : ParityAction.Continuous(value);
                pair.Step(action);
                AssertKeyAndStateSame($"step({text})", pair, dotnet);
                using (ParityAction after = ParityAction.Discrete(0))
                    pair.Step(after);
                AssertKeyAndStateSame($"the step after step({text})", pair, dotnet);
            }
        }

        /// <summary>
        ///     Complex actions on one env, from its first complex step on: the step's whole result and the key and state after it
        ///     equal Gymnasium's (DR-132), while Gymnasium also issues NumPy's <c>ComplexWarning</c> twice at that first step (jit
        ///     traces the program then; later steps run the cached one) and Gym.NET issues none (DR-133, pinned). Then the complex
        ///     actions whose speeds come out NaN (an infinite real part, a NaN part): NaN on both sides, the position, the angle
        ///     and the key exact, the NaN's sign bit no contract.
        /// </summary>
        [TestMethod]
        public void GymNet_ComplexActions_MatchGymnasium_WithoutTheWarning() {
            SkipOffXlaFmaCpu("CartPole's transition");
            const string stepCatchingWarnings =
                "import warnings\n" +
                "with warnings.catch_warnings(record=True) as caught:\n" +
                "    warnings.simplefilter('always')\n" +
                "    out = env.step(action)\n" +
                "result = (out, [(w.category.__name__, str(w.message)) for w in caught])\n";
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.phys2d.cartpole.CartPoleJaxEnv());
            using var dotnet = new CartPoleJaxEnv();
            Outcome.CapturePython(() => Python.gymnasium.Env.reset(python.Object, 2)).Expect("reset(seed=2)");
            ((IDisposable)dotnet.Reset(2).Observation).Dispose();
            var actions = new[] { new Complex(1, 1), new Complex(0.2, -3), new Complex(-1, 0.5) };
            for (int i = 0; i < actions.Length; i++) {
                using NDArray action = NDArray.Scalar(actions[i]);
                ValueFacts pythonResult = Outcome.CapturePython(() => {
                    using PyObject value = action.ToNumpyCopy();
                    return Python.evalStmts(stepCatchingWarnings, "result", ("env", python.Object), ("action", value));
                }).Expect($"step({actions[i]}) catching warnings");
                ValueFacts dotnetResult = Outcome.Capture(() => {
                    using WarningCatcher catcher = Warnings.Catch();
                    object?[] step = FrozenLakeLiveParityTests.StepTuple(((IEnv)dotnet).Step(action));
                    return new object?[] { step, catcher.Records.Select(w => (object?)new object?[] { w.Category.ToString(), w.Message }).ToList() };
                }).Expect($"Gym.NET's step({actions[i]}) catching warnings");
                IReadOnlyList<ValueFacts> pythonParts = pythonResult.Items;
                IReadOnlyList<ValueFacts> dotnetParts = dotnetResult.Items;
                ByteContract.AssertSame($"step({actions[i]})", pythonParts[0], dotnetParts[0]);
                // DR-133: Gymnasium's jit warns while tracing the complex program, at the first complex step; Gym.NET never.
                ValueFacts expectedWarnings = ValueFacts.Of(i == 0
                    ? new List<object?> {
                        new object?[] { "ComplexWarning", "Casting complex values to real discards the imaginary part" },
                        new object?[] { "ComplexWarning", "Casting complex values to real discards the imaginary part" },
                    }
                    : new List<object?>());
                ByteContract.AssertSame($"step({actions[i]}): Gymnasium's warnings", pythonParts[1], expectedWarnings);
                ByteContract.AssertSame($"step({actions[i]}): Gym.NET's warnings (none, DR-133)", ValueFacts.Of(new List<object?>()), dotnetParts[1]);
                AssertKeyAndStateSame($"after step({actions[i]})", python.Object, dotnet);
            }

            // Python's float('nan') is the positive quiet NaN and .NET's double.NaN the negative one: build Python's from its bits.
            double pythonNan = BitConverter.Int64BitsToDouble(0x7FF8000000000000L);
            Complex[] nanMakers = { new(double.PositiveInfinity, 0), new(pythonNan, 0), new(1, pythonNan) };
            foreach (Complex nanMaker in nanMakers) {
                Outcome.CapturePython(() => Python.gymnasium.Env.reset(python.Object, 2)).Expect("reset(seed=2)");
                ((IDisposable)dotnet.Reset(2).Observation).Dispose();
                using NDArray action = NDArray.Scalar(nanMaker);
                Outcome.CapturePython(() => {
                    using PyObject value = action.ToNumpyCopy();
                    return Python.gymnasium.Env.step(python.Object, value);
                }).Expect($"step({nanMaker})");
                ((IDisposable)dotnet.Step(action).Observation).Dispose();
                float[] pythonState = PythonRuntime.Run(() => {
                    using PyObject state = python.Object.GetAttr("state");
                    using NDArray values = state.ToNDArray();
                    return values.ToArray<float>();
                });
                float[] dotnetState = dotnet.State!.ToArray<float>();
                Assert.AreEqual(BitConverter.SingleToUInt32Bits(pythonState[0]), BitConverter.SingleToUInt32Bits(dotnetState[0]), $"step({nanMaker}): x");
                Assert.AreEqual(BitConverter.SingleToUInt32Bits(pythonState[2]), BitConverter.SingleToUInt32Bits(dotnetState[2]), $"step({nanMaker}): theta");
                Assert.IsTrue(float.IsNaN(pythonState[1]) && float.IsNaN(pythonState[3]), $"step({nanMaker}): Gymnasium's speeds are NaN");
                Assert.IsTrue(float.IsNaN(dotnetState[1]) && float.IsNaN(dotnetState[3]), $"step({nanMaker}): Gym.NET's speeds are NaN");
                ByteContract.AssertSame($"rng after step({nanMaker})", Outcome.CapturePython(() => python.Object.GetAttr("rng")), Outcome.Capture(() => dotnet.Rng));
            }
        }

        /// <summary>
        ///     Python scalars through the untyped step (a .NET number is the Python scalar jit makes a weak 0-d array of): ints,
        ///     bools and floats push as their sign says, complex numbers by their complex64 sign's real part (DR-132), an int beyond int32 fails at jit's parsing and <c>None</c> at the
        ///     subtraction, each after the key was split; the step result, the key and the state after each.
        /// </summary>
        [TestMethod]
        public void GymNet_PythonScalars_MatchGymnasium() {
            SkipOffXlaFmaCpu("CartPole's transition");
            var values = new (string Text, object? Value)[] {
                ("1", 1L), ("0", 0L), ("True", true), ("False", false), ("0.5", 0.5), ("1.5", 1.5), ("-3", -3L), ("2**31", 2147483648L),
                ("-2**31 - 1", -2147483649L), ("None", null), ("1+1j", new Complex(1, 1)), ("0.5-2j (no force)", new Complex(0.5, -2)), ("1 again", 1L),
            };
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.phys2d.cartpole.CartPoleJaxEnv());
            using var dotnet = new CartPoleJaxEnv();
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
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.phys2d.cartpole.CartPoleJaxEnv());
            using var dotnet = new CartPoleJaxEnv();
            SameKey(python.Object, key => dotnet.Rng = key);
            using (NDArray action = NDArray.Scalar(1L)) {
                Outcome pythonStep = Outcome.CapturePython(() => {
                    using PyObject value = action.ToNumpyCopy();
                    return Python.gymnasium.Env.step(python.Object, value);
                });
                ByteContract.AssertSame("step(1) before reset", pythonStep, Outcome.Capture(() => dotnet.Step(action)));
            }

            ByteContract.AssertSame("rng after the failed step", Outcome.CapturePython(() => python.Object.GetAttr("rng")), Outcome.Capture(() => dotnet.Rng));
        }

        /// <summary>
        ///     Seeds through <c>PRNGKey</c>'s int64 path (int32 wrapping, 2^63 - 1), the <c>OverflowError</c> from 2^63 (after the
        ///     generator was reseeded), Gymnasium's error for a negative seed, and an unseeded reset going on from the key; the
        ///     observation, the key and the state after each.
        /// </summary>
        [TestMethod]
        public void GymNet_Seeds_MatchGymnasium() {
            BigInteger[] seeds = {
                0, 1, 42, int.MaxValue, 2147483648L, uint.MaxValue, 4294967296L, 4294967301L, long.MaxValue, BigInteger.Pow(2, 63), -1,
            };
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.phys2d.cartpole.CartPoleJaxEnv());
            using var dotnet = new CartPoleJaxEnv();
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
        ///     <c>rgb_array</c> frames after the reset and every step of two seeded episodes, and at injected states: float32
        ///     ones (the cart at the edges, beyond them and far away, the pole at every quarter turn and wound up) and float64 ones
        ///     (a NumPy array, which <c>render_image</c> draws in float64), and the states pygame refuses (a NaN or infinite
        ///     position, an infinite angle).
        /// </summary>
        [TestMethod]
        public void GymNet_Frames_MatchGymnasium() {
            SkipOffReferencePlatform("pygame's rotate_rad cos/sin");
            var dotnet = new CartPoleJaxEnv(renderMode: "rgb_array");
            using var pair = new GymPair(PyGymEnv.Make(Id, renderMode: "rgb_array"), new GymNetEnv(dotnet));
            foreach (long seed in new long[] { 9, 10 }) {
                PairRun run = pair.Run(seed, ActionSources.Sampled(seed), maxSteps: 40, frameEvery: 1);
                TestContext.WriteLine(run.ToString());
            }

            double[][] states = {
                new[] { 0.0, 0, 0, 0 }, new[] { 2.4, 0, 0.2, 0 }, new[] { -2.4, 0, -0.2, 0 }, new[] { 2.39, 0, 0.21, 0 }, new[] { 2.6, 0, 1.0, 0 },
                new[] { -2.75, 0, -1.2, 0 }, new[] { 3.5, 0, 0, 0 }, new[] { -40.0, 0, 0, 0 }, new[] { 1e6, 0, 0, 0 }, new[] { 0.0, 0, Math.PI / 2, 0 },
                new[] { 0.0, 0, Math.PI, 0 }, new[] { 0.0, 0, -Math.PI / 2, 0 }, new[] { 0.3, 0, 3 * Math.PI / 2, 0 }, new[] { 0.1, 0, 1000.0, 0 },
                new[] { 0.123456789, 0, 0.0123456789, 0 }, new[] { -1.0e-40, 0, 1.0e-40, 0 }, new[] { 0.0, 0, 1e30, 0 },
                new[] { double.NaN, 0, 0, 0 }, new[] { double.PositiveInfinity, 0, 0, 0 }, new[] { 0.0, 0, double.NegativeInfinity, 0 },
            };
            foreach (double[] state in states) {
                foreach (bool single in new[] { true, false }) {
                    string label = $"render() at the {(single ? "float32" : "float64")} state [{string.Join(", ", state.Select(ValueFacts.FormatNumber))}]";
                    InjectState(pair, dotnet, state, single);
                    // A frame, or the same exception with pygame's message where it cannot draw the state.
                    RenderOutcome.AssertSame(label, pair.Python.TryRender(), RenderOutcome.Capture(() => RenderGymNet(dotnet)));
                }
            }
        }

        /// <summary>
        ///     The render errors: before a reset (<c>AttributeError</c> for <c>state</c>), after <c>close()</c> (the render state is
        ///     gone: <c>cannot unpack non-iterable NoneType object</c>), and without <c>rgb_array</c> (<c>NotImplementedError</c>,
        ///     no render mode and <c>"human"</c> alike); a second close does nothing.
        /// </summary>
        [TestMethod]
        public void GymNet_RenderErrors_MatchGymnasium() {
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.phys2d.cartpole.CartPoleJaxEnv("rgb_array"));
            using var dotnet = new CartPoleJaxEnv(renderMode: "rgb_array");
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
                using PyRef other = PyRef.Of(() => Python.gymnasium.envs.phys2d.cartpole.CartPoleJaxEnv(mode));
                using var otherDotNet = new CartPoleJaxEnv(renderMode: mode);
                Outcome.CapturePython(() => Python.gymnasium.Env.reset(other.Object, 2)).Expect("reset(seed=2)");
                ((IDisposable)otherDotNet.Reset(2).Observation).Dispose();
                ByteContract.AssertSame($"render() with render_mode={mode ?? "None"}", Outcome.CapturePython(() => Python.gymnasium.Env.render(other.Object)),
                    Outcome.Capture(() => otherDotNet.Render()));
            }
        }

        /// <summary>
        ///     The jitted functional env called directly (the env's <c>func_env</c>), with the defaults compiled in and with
        ///     params traced (Gymnasium's other program): <c>initial</c> for 200 keys, then <c>transition</c>, <c>observation</c>,
        ///     <c>reward</c> and <c>terminal</c> from 600 random float32 states with both actions and a complex one (DR-132: the
        ///     real part of its complex64 sign through either program, <c>force_mag=5.0</c>'s too), the angles spread over every
        ///     range XLA's <c>sin</c>/<c>cos</c> reduce differently (to 1e30), subnormals and both thresholds' edges included.
        /// </summary>
        [TestMethod]
        public void GymNet_FunctionalEnv_MatchesGymnasium() {
            SkipOffXlaFmaCpu("CartPole's functions");
            var paramSets = new (string Text, Dictionary<string, object?>? Kwargs)[] {
                ("compiled defaults", null), ("CartPoleParams()", new Dictionary<string, object?>()),
                ("gravity=9.0, masspole=0.2, total_mass=1.2, length=0.6, polemass_length=0.12", new Dictionary<string, object?> {
                    ["gravity"] = 9.0, ["masspole"] = 0.2, ["total_mass"] = 1.2, ["length"] = 0.6, ["polemass_length"] = 0.12,
                }),
                ("force_mag=5.0, tau=0.05, x_init=0.2", new Dictionary<string, object?> { ["force_mag"] = 5.0, ["tau"] = 0.05, ["x_init"] = 0.2 }),
                ("sutton_barto_reward=True, x_threshold=1.0, theta_threshold_radians=0.1",
                    new Dictionary<string, object?> { ["sutton_barto_reward"] = true, ["x_threshold"] = 1.0, ["theta_threshold_radians"] = 0.1 }),
            };
            using PyRef python = PyRef.Of(() => {
                using PyObject env = Python.gymnasium.envs.phys2d.cartpole.CartPoleJaxEnv();
                return Python.gymnasium.envs.tabular.FunctionalJaxEnv.func_env(env);
            });
            using var env = new CartPoleJaxEnv();
            CartPoleFunctional dotnet = env.FuncEnv;
            var random = new Random(126);
            // The complex actions draw from their own generator, so the states stay the ones the real actions were checked on.
            var complexRandom = new Random(132);
            foreach ((string text, Dictionary<string, object?>? kwargs) in paramSets) {
                using PyRef pythonParams = kwargs is null ? PyRef.Of(() => PyConvert.ToPython(null)) : PyRef.Of(() => Python.gymnasium.envs.phys2d.cartpole.CartPoleParams(kwargs));
                CartPoleParams? dotnetParams = kwargs is null ? null : dotnet.GetDefaultParams(kwargs);
                for (int k = 0; k < 40; k++) {
                    using NDArray key = np.array(new[] { (uint)random.NextInt64(0, 1L << 32), (uint)random.NextInt64(0, 1L << 32) });
                    ByteContract.AssertSame($"{text}: initial(key #{k})", Outcome.CapturePython(() => {
                        using PyObject rng = key.ToNumpyCopy();
                        return Python.gymnasium.envs.phys2d.FuncEnv.initial(python.Object, rng, Params(pythonParams));
                    }), Outcome.Capture(() => dotnet.Initial(key, dotnetParams)));
                }

                using NDArray stepKey = np.array(new uint[] { 3, 4 });
                for (int i = 0; i < 120; i++) {
                    using NDArray state = np.array(RandomState(random, i));
                    foreach (long move in new long[] { 0, 1 }) {
                        using NDArray action = NDArray.Scalar(move);
                        string what = $"{text}: state #{i} [{string.Join(", ", state.ToArray<float>().Select(v => ValueFacts.FormatNumber(v)))}] action {move}";
                        AssertFunctionsSame(what, python.Object, pythonParams, dotnet, dotnetParams, state, action, stepKey);
                    }

                    // Both parts in [-3, 3]: a finite complex64 sign, so every result is finite and compared whole.
                    var complexMove = new Complex(complexRandom.NextDouble() * 6 - 3, complexRandom.NextDouble() * 6 - 3);
                    using NDArray complexAction = NDArray.Scalar(complexMove);
                    AssertFunctionsSame($"{text}: state #{i} [{string.Join(", ", state.ToArray<float>().Select(v => ValueFacts.FormatNumber(v)))}] action {complexMove}",
                        python.Object, pythonParams, dotnet, dotnetParams, state, complexAction, stepKey);
                }
            }
        }

        /// <summary>
        ///     <c>options</c> reach the functional env's attributes as Gymnasium's <c>self.__dict__.update(options)</c> does: an
        ///     observation space replaced through them becomes the env's, a new name becomes an attribute; another keyword is
        ///     <c>make</c>'s wrapped <c>TypeError</c>, naming the class it failed on (Gymnasium's text names
        ///     <c>FuncEnv.__init__()</c>; Gym.NET's binds on its own constructor, the deviation pinned with the tabular envs).
        /// </summary>
        [TestMethod]
        public void GymNet_Options_MatchGymnasium() {
            ValueFacts python = Outcome.CapturePython(() => {
                using var id = new PyString(Id);
                return Python.evalStmts(
                    "env = gym.make(env_id, options={'observation_space': gym.spaces.Box(-1.0, 1.0, (4,)), 'note': 'n'})\n" +
                    "result = (repr(env.unwrapped.observation_space), env.unwrapped.func_env.note)\n",
                    "result", ("gym", PythonRuntime.Import("gymnasium")), ("env_id", id));
            }).Expect("make with options");
            IEnv made = Gymnasium.Make(Id, new { options = new Dictionary<string, object?> { ["observation_space"] = new Gym.Spaces.Box(-1.0, 1.0, new Shape(4)), ["note"] = "n" } });
            var unwrapped = (CartPoleJaxEnv)made.Unwrapped;
            ByteContract.AssertSame("options", Outcome.Returned(python),
                Outcome.Returned(ValueFacts.Of(new object?[] { made.ObservationSpace.ToString(), PyAttributes.GetAttr(unwrapped.FuncEnv, "note") })));
            made.Dispose();

            Outcome pythonError = Outcome.CapturePython(() => {
                using var id = new PyString(Id);
                return Python.evalStmts("result = gym.make(env_id, foo=1)\n", "result", ("gym", PythonRuntime.Import("gymnasium")), ("env_id", id));
            });
            Outcome dotnetError = Outcome.Capture(() => Gymnasium.Make(Id, new Dictionary<string, object?> { ["foo"] = 1L }));
            Assert.AreEqual(ExceptionMap.DotNetTypeFor(pythonError.Raised!.Type), dotnetError.Raised!.Type, $"the unexpected keyword's error type: python {pythonError.Raised} vs dotnet {dotnetError.Raised}");
            Assert.AreEqual($"FuncEnv.__init__() got an unexpected keyword argument 'foo' was raised from the environment creator for {Id} with kwargs ({{'foo': 1}})", pythonError.Raised.Message);
            Assert.AreEqual($"CartPoleJaxEnv.__init__() got an unexpected keyword argument 'foo' was raised from the environment creator for {Id} with kwargs ({{'foo': 1}})", dotnetError.Raised.Message);
        }

        /// <summary>The spaces: <c>Box(-inf, inf, (4,), float32)</c> observations and <c>Discrete(2)</c> actions (<c>repr</c>, seeded samples).</summary>
        [TestMethod]
        public void GymNet_Spaces_MatchGymnasium() {
            using IEnv stack = Gymnasium.Make(Id);
            IEnv env = stack.Unwrapped;
            ClassicSpaces.AssertBoxSame("observation_space", Id, made => Python.gymnasium.Env.observation_space(made), (Gym.Spaces.Box)env.ObservationSpace);
            ClassicSpaces.AssertActionSpaceSame(Id, env.ActionSpace);
        }

        /// <summary><c>metadata</c>: the single env's <c>{'render_modes': ['rgb_array'], 'render_fps': 50, 'jax': True}</c>, without an <c>autoreset_mode</c>.</summary>
        [TestMethod]
        public void GymNet_Metadata_MatchesGymnasium() {
            ValueFacts python = Outcome.CapturePython(() => {
                using PyObject env = Python.gymnasium.envs.phys2d.cartpole.CartPoleJaxEnv();
                return Python.builtins.getattr(env, "metadata");
            }).Expect("metadata");
            using var dotnet = new CartPoleJaxEnv();
            ByteContract.AssertSame("metadata", Outcome.Returned(python), Outcome.Returned(ValueFacts.Of(dotnet.Metadata)));
        }

        /// <summary>
        ///     <c>make(id)</c>'s whole stack for both ids (<c>TimeLimit(OrderEnforcing(env))</c>, no passive checker) against
        ///     <c>Gymnasium.Make</c>: its <c>str</c>, then a balanced episode through the truncation at 500 (v1) and 200 (v0) steps.
        /// </summary>
        /// <param name="id">The id.</param>
        /// <param name="limit">Its registered step limit.</param>
        [TestMethod]
        [DataRow("phys2d/CartPole-v1", 500)]
        [DataRow("phys2d/CartPole-v0", 200)]
        public void GymNet_MakeStack_MatchesGymnasium(string id, int limit) {
            SkipOffXlaFmaCpu("CartPole's transition");
            ValueFacts python = Outcome.CapturePython(() => {
                using PyObject made = Python.gymnasium.make(id);
                return Python.builtins.str(made);
            }).Expect("str(make(id))");
            using (IEnv made = Gymnasium.Make(id))
                ByteContract.AssertSame("str(make(id))", Outcome.Returned(python), Outcome.Returned(ValueFacts.FromText(made.ToString()!)));

            IEnv stack = Gymnasium.Make(id);
            var dotnet = (CartPoleJaxEnv)stack.Unwrapped;
            using var pair = new GymPair(PyGymEnv.Make(id, viaMake: true), new GymNetEnv(stack));
            pair.Reset(11);
            while (!pair.Ended) {
                using ParityAction action = ParityAction.Discrete(Balance(dotnet));
                pair.Step(action);
                Assert.IsTrue(pair.StepsTaken <= limit, $"{id} truncates at {limit}");
            }

            Assert.AreEqual(limit, pair.StepsTaken, "the balanced episode runs to the time limit");
        }

        /// <summary>
        ///     The vector env through <c>make_vec</c>'s default (the vector entry point) at the batch sizes around XLA's remainder
        ///     rule (DR-127: 1 is the single env's program, 9 to 15 have no remainder value, the others compute the last cart's
        ///     <c>theta_dot</c> there): 250 steps of the batched action space's seeded samples, every result whole (rewards as
        ///     float64) and the state, key, counters and pending autoresets after every call, through falls and autoresets.
        /// </summary>
        /// <param name="numEnvs">The batch size.</param>
        [TestMethod]
        [DataRow(1)]
        [DataRow(2)]
        [DataRow(3)]
        [DataRow(5)]
        [DataRow(8)]
        [DataRow(9)]
        [DataRow(12)]
        [DataRow(15)]
        [DataRow(16)]
        [DataRow(17)]
        [DataRow(32)]
        [DataRow(65)]
        public void GymNet_VectorEpisodes_MatchGymnasium(int numEnvs) {
            SkipOffXlaVectorReferenceCpu("the vmapped CartPole step");
            using PyRef python = PyRef.Of(() => Python.gymnasium.make_vec(Id, numEnvs));
            using IVectorEnv dotnet = Gymnasium.MakeVec(Id, numEnvs: numEnvs);
            Assert.IsTrue(dotnet is CartPoleJaxVectorEnv, "make_vec's default for phys2d/CartPole is its vector entry point.");
            VectorLockstep($"{Id} x{numEnvs}", python, dotnet, seed: numEnvs, steps: 250);
        }

        /// <summary>
        ///     Truncation and its autoresets: a 30-step limit given to <c>make_vec</c> (so carts are cut off mid-episode, their
        ///     counters restart, and a reset step keeps the others' states), CartPole-v0's 200, and a limit of 0, which never
        ///     truncates.
        /// </summary>
        /// <param name="id">The id.</param>
        /// <param name="maxEpisodeSteps">The <c>max_episode_steps</c> keyword, or -1 for the spec's.</param>
        /// <param name="steps">How many steps to run.</param>
        [TestMethod]
        [DataRow(Id, 30, 150)]
        [DataRow("phys2d/CartPole-v0", -1, 450)]
        [DataRow(Id, 0, 120)]
        public void GymNet_VectorTruncations_MatchGymnasium(string id, int maxEpisodeSteps, int steps) {
            SkipOffXlaVectorReferenceCpu("the vmapped CartPole step");
            Dictionary<string, object?>? kwargs = maxEpisodeSteps < 0 ? null : new Dictionary<string, object?> { ["max_episode_steps"] = (long)maxEpisodeSteps };
            using PyRef python = PyRef.Of(() => Python.gymnasium.make_vec(id, 4, null, null, kwargs));
            using IVectorEnv dotnet = Gymnasium.MakeVec(id, numEnvs: 4, kwargs: kwargs is null ? null : new Info(kwargs));
            // A balancing push would keep the carts up until the limit; sampled pushes mix falls with truncations.
            VectorLockstep($"{id} x4 max_episode_steps={maxEpisodeSteps}", python, dotnet, seed: 21, steps: steps);
        }

        /// <summary>
        ///     Batches of complex actions (DR-132), at the batch sizes where XLA's complex program places its scalar remainder as
        ///     the real program does (the vector env's remarks list the sizes where it does not): 60 steps of seeded complex
        ///     actions with both parts in [-3, 3], every result whole (rewards as float64) and the state, key, counters and
        ///     pending autoresets after every call, through falls and autoresets.
        /// </summary>
        /// <param name="numEnvs">The batch size.</param>
        [TestMethod]
        [DataRow(1)]
        [DataRow(2)]
        [DataRow(3)]
        [DataRow(5)]
        [DataRow(9)]
        [DataRow(12)]
        [DataRow(15)]
        [DataRow(17)]
        [DataRow(22)]
        [DataRow(33)]
        [DataRow(57)]
        [DataRow(100)]
        public void GymNet_VectorComplexActions_MatchGymnasium(int numEnvs) {
            SkipOffXlaVectorReferenceCpu("the vmapped CartPole step with complex actions");
            using PyRef python = PyRef.Of(() => Python.gymnasium.make_vec(Id, numEnvs));
            using IVectorEnv dotnet = Gymnasium.MakeVec(Id, numEnvs: numEnvs);
            string label = $"{Id} x{numEnvs}, complex actions";
            ByteContract.AssertSame($"{label}: reset(seed={numEnvs})", Outcome.CapturePython(() => Python.gymnasium.Env.reset(python.Object, numEnvs)),
                Outcome.Capture(() => VectorEnvLiveParityTests.ResetTuple(dotnet.Reset(numEnvs))));
            var random = new Random(numEnvs);
            for (int i = 1; i <= 60; i++) {
                using NDArray actions = np.array(Enumerable.Range(0, numEnvs).Select(_ => new Complex(random.NextDouble() * 6 - 3, random.NextDouble() * 6 - 3)).ToArray());
                ByteContract.AssertSame($"{label}: step #{i}",
                    Outcome.CapturePython(() => {
                        using PyObject value = actions.ToNumpyCopy();
                        return Python.evalStmts(StepFloat64RewardsStatements, "result", ("env", python.Object), ("actions", value));
                    }),
                    Outcome.Capture(() => VectorEnvLiveParityTests.StepTuple(dotnet.Step(actions))));
                AssertVectorAttributesSame($"{label}: after step #{i}", python, dotnet);
            }
        }

        /// <summary>
        ///     The vector env's own surface: <c>str</c>, both batched and both single spaces, its metadata (with
        ///     <c>autoreset_mode</c>), a step before reset (<c>AttributeError</c>, after the counters and the key moved),
        ///     <c>None</c> actions, the render's <c>TypeError</c> (its <c>render_image</c> is not vmapped) and
        ///     <c>NotImplementedError</c> without <c>rgb_array</c>, and close.
        /// </summary>
        [TestMethod]
        public void GymNet_VectorSurface_MatchesGymnasium() {
            var kwargs = new Dictionary<string, object?> { ["render_mode"] = "rgb_array" };
            using PyRef python = PyRef.Of(() => Python.gymnasium.make_vec(Id, 3, null, null, kwargs));
            using IVectorEnv dotnet = Gymnasium.MakeVec(Id, numEnvs: 3, kwargs: new Info { ["render_mode"] = "rgb_array" });
            ByteContract.AssertSame("str", Outcome.CapturePython(() => Python.builtins.str(python.Object)), Outcome.Returned(ValueFacts.FromText(dotnet.ToString()!)));
            foreach (string space in new[] { "observation_space", "action_space", "single_observation_space", "single_action_space" }) {
                ByteContract.AssertSame($"repr({space})", Outcome.CapturePython(() => {
                    using PyObject value = Python.builtins.getattr(python.Object, space);
                    return Python.builtins.repr(value);
                }), Outcome.Returned(ValueFacts.FromText(PyAttributes.GetAttr(dotnet, space)!.ToString()!)));
            }

            ByteContract.AssertSame("metadata", Outcome.CapturePython(() => Python.builtins.getattr(python.Object, "metadata")), Outcome.Returned(ValueFacts.Of(dotnet.Metadata)));
            SameKey(python.Object, key => ((CartPoleJaxVectorEnv)dotnet).Rng = key);
            using (NDArray early = np.array(new[] { 0L, 1L, 0L })) {
                ByteContract.AssertSame("step before reset", Outcome.CapturePython(() => {
                    using PyObject actions = early.ToNumpyCopy();
                    return Python.gymnasium.Env.step(python.Object, actions);
                }), Outcome.Capture(() => VectorEnvLiveParityTests.StepTuple(dotnet.Step(early))));
            }

            AssertVectorAttributesSame("after the step before reset", python, dotnet);
            ByteContract.AssertSame("render() before reset", Outcome.CapturePython(() => Python.gymnasium.Env.render(python.Object)), Outcome.Capture(() => dotnet.Render()));
            ByteContract.AssertSame("reset(seed=4)", Outcome.CapturePython(() => Python.gymnasium.Env.reset(python.Object, 4)),
                Outcome.Capture(() => VectorEnvLiveParityTests.ResetTuple(dotnet.Reset(4))));
            ByteContract.AssertSame("step(None)", Outcome.CapturePython(() => {
                using PyObject none = PyConvert.ToPython(null);
                return Python.gymnasium.Env.step(python.Object, none);
            }), Outcome.Capture(() => VectorEnvLiveParityTests.StepTuple(dotnet.Step(null))));
            AssertVectorAttributesSame("after step(None)", python, dotnet);
            ByteContract.AssertSame("render() after reset", Outcome.CapturePython(() => Python.gymnasium.Env.render(python.Object)), Outcome.Capture(() => dotnet.Render()));
            PythonRuntime.Run(() => Python.gymnasium.Env.close(python.Object));
            dotnet.Close();

            using PyRef unrendered = PyRef.Of(() => Python.gymnasium.envs.phys2d.cartpole.CartPoleJaxVectorEnv(2));
            using var bare = new CartPoleJaxVectorEnv(2);
            Outcome.CapturePython(() => Python.gymnasium.Env.reset(unrendered.Object, 1)).Expect("reset(seed=1)");
            bare.Reset(1).Dispose();
            ByteContract.AssertSame("render() without a render mode", Outcome.CapturePython(() => Python.gymnasium.Env.render(unrendered.Object)), Outcome.Capture(() => bare.Render()));
            ByteContract.AssertSame("time_limit of the bare class", Outcome.CapturePython(() => Python.builtins.getattr(unrendered.Object, "time_limit")),
                Outcome.Returned(ValueFacts.Of(bare.TimeLimit)));
        }

        /// <summary>
        ///     Runs both vector envs in lockstep: one seeded reset, then <paramref name="steps"/> steps of the batched action
        ///     spaces' seeded samples (compared before each step), every result compared whole with the rewards as float64, and
        ///     the state, key, counters and pending autoresets after every call.
        /// </summary>
        /// <param name="label">What runs, for the reports.</param>
        /// <param name="python">Gymnasium's vector env.</param>
        /// <param name="dotnet">Gym.NET's vector env.</param>
        /// <param name="seed">The reset seed and the action spaces' seed.</param>
        /// <param name="steps">How many steps.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        internal static void VectorLockstep(string label, PyRef python, IVectorEnv dotnet, long seed, int steps) {
            ByteContract.AssertSame($"{label}: reset(seed={seed})", Outcome.CapturePython(() => Python.gymnasium.Env.reset(python.Object, seed)),
                Outcome.Capture(() => VectorEnvLiveParityTests.ResetTuple(dotnet.Reset(seed))));
            AssertVectorAttributesSame($"{label}: after reset(seed={seed})", python, dotnet);
            using PyRef pythonSpace = PyRef.Of(() => Python.gymnasium.Env.action_space(python.Object));
            Outcome.CapturePython(() => Python.gymnasium.spaces.space.Space.seed(pythonSpace.Object, seed)).Expect($"{label}: action_space.seed({seed})");
            dotnet.ActionSpace.Seed(seed);
            for (int i = 1; i <= steps; i++) {
                using ParityAction action = PythonRuntime.Run(() => ParityAction.Sampled(Python.gymnasium.spaces.space.Space.sample(pythonSpace.Object), dotnet.ActionSpace.Sample()!));
                ByteContract.AssertSame($"{label}: action_space.sample() #{i}", Outcome.Returned(action.Facts), Outcome.Returned(ValueFacts.Of(action.DotNet)));
                ByteContract.AssertSame($"{label}: step #{i}",
                    Outcome.CapturePython(() => Python.evalStmts(StepFloat64RewardsStatements, "result", ("env", python.Object), ("actions", action.PythonValue()))),
                    Outcome.Capture(() => VectorEnvLiveParityTests.StepTuple(dotnet.Step(action.DotNet))));
                AssertVectorAttributesSame($"{label}: after step #{i}", python, dotnet);
            }
        }

        /// <summary>
        ///     Compares a vector env's <see cref="VectorAttributes"/> on both sides. Before the first reset Python has no
        ///     <c>state</c> attribute and Gym.NET's <c>State</c> is <see langword="null"/> (the single envs' contract too): that
        ///     pair is checked as such, every other value compared whole.
        /// </summary>
        /// <param name="what">Where in the run, for the report.</param>
        /// <param name="python">Gymnasium's vector env.</param>
        /// <param name="dotnet">Gym.NET's vector env.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        /// <exception cref="AssertFailedException">Thrown when only one side has a state.</exception>
        internal static void AssertVectorAttributesSame(string what, PyRef python, IVectorEnv dotnet) {
            foreach (string attribute in VectorAttributes) {
                Outcome pythonValue = Outcome.CapturePython(() => Python.builtins.getattr(python.Object, attribute));
                Outcome dotnetValue = Outcome.Capture(() => PyAttributes.GetAttr(dotnet, attribute));
                if (attribute == "state" && pythonValue.Raised is { } missing) {
                    Assert.IsTrue(missing.Message.EndsWith("object has no attribute 'state'", StringComparison.Ordinal), $"{what}: Python's state: {missing}");
                    Assert.IsTrue(dotnetValue.Raised is null && PyAttributes.GetAttr(dotnet, attribute) is null, $"{what}: Gym.NET has a state where Python has none");
                    continue;
                }

                ByteContract.AssertSame($"{what}: {attribute}", pythonValue, dotnetValue);
            }
        }

        /// <summary>
        ///     Calls the four step functions on both sides for one state and action (with the key the env would split, ignored by
        ///     CartPole) and compares each result: <c>transition</c>, then <c>observation</c>, <c>reward</c> and <c>terminal</c> of
        ///     its next state.
        /// </summary>
        /// <param name="what">The case, for the report.</param>
        /// <param name="python">Gymnasium's jitted functional env.</param>
        /// <param name="pythonParams">Gymnasium's params, or <c>None</c> to leave the keyword out.</param>
        /// <param name="dotnet">Gym.NET's functional env.</param>
        /// <param name="dotnetParams">Gym.NET's params, or <see langword="null"/> for the compiled defaults.</param>
        /// <param name="state">The float32 state.</param>
        /// <param name="action">The action.</param>
        /// <param name="key">The key.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        private static void AssertFunctionsSame(string what, PyObject python, PyRef pythonParams, CartPoleFunctional dotnet, CartPoleParams? dotnetParams,
            NDArray state, NDArray action, NDArray key) {
            using PyRef pythonNext = PyRef.Of(() => {
                using PyObject s = state.ToNumpyCopy();
                using PyObject a = action.ToNumpyCopy();
                using PyObject k = key.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.transition(python, s, a, k, Params(pythonParams));
            });
            using NDArray next = dotnet.Transition(state, action, key, dotnetParams);
            // The held state described in place: returning it from CapturePython would release the reference.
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
        ///     A float32 state for the functional cells: the first ones at the edges (zero, the thresholds, subnormals, a
        ///     quarter turn), then random positions and speeds with angles spread log-uniformly from 1e-3 to 1e30, either sign.
        /// </summary>
        /// <param name="random">The generator.</param>
        /// <param name="index">The state's index.</param>
        /// <returns>The four values.</returns>
        private static float[] RandomState(Random random, int index) {
            float[][] edges = {
                new[] { 0f, 0f, 0f, 0f }, new[] { 2.4f, 0.1f, 0.2094395f, -0.1f }, new[] { -2.4f, -0.1f, -0.2094395f, 0.1f },
                new[] { 2.4000003f, 0f, 0.20943953f, 0f }, new[] { 1e-40f, -1e-40f, 1e-40f, -1e-40f }, new[] { 0.01f, 0.02f, 1.5707964f, -3f },
                new[] { 1e5f, -1e5f, 3.4e38f, -3.4e38f },
            };
            if (index < edges.Length)
                return edges[index];
            float Speed() => (float)((random.NextDouble() * 2 - 1) * 4);
            double magnitude = Math.Pow(10, -3 + random.NextDouble() * 33);
            float theta = (float)(random.Next(2) == 0 ? magnitude : -magnitude);
            return new[] { (float)((random.NextDouble() * 2 - 1) * 3), Speed(), theta, Speed() };
        }

        /// <summary>The balancing controller's push for Gym.NET's state (which the pair holds equal to Gymnasium's).</summary>
        /// <param name="env">The env.</param>
        /// <returns>1 to push right, 0 to push left.</returns>
        /// <exception cref="InvalidOperationException">Thrown before the first reset.</exception>
        private static long Balance(CartPoleJaxEnv env) {
            NDArray state = env.State ?? throw new InvalidOperationException("Reset first.");
            float[] s = state.ToArray<float>();
            return 0.1 * s[0] + 0.5 * s[1] + 10.0 * s[2] + 2.0 * s[3] > 0.0 ? 1 : 0;
        }

        /// <summary>Compares both sides' key and state after a call of a pair (the unwrapped envs' <c>rng</c> and <c>state</c>).</summary>
        /// <param name="what">Where in the run, for the report.</param>
        /// <param name="pair">The pair.</param>
        /// <param name="dotnet">Gym.NET's env in the pair.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        private static void AssertKeyAndStateSame(string what, GymPair pair, CartPoleJaxEnv dotnet) {
            ByteContract.AssertSame($"{what}: rng", pair.Python.GetAttribute("rng"), Outcome.Capture(() => dotnet.Rng));
            ByteContract.AssertSame($"{what}: state", pair.Python.GetAttribute("state"), Outcome.Capture(() => dotnet.State, disposeResult: false));
        }

        /// <summary>Compares both sides' key and state after a call on a bare Gymnasium env.</summary>
        /// <param name="what">Where in the run, for the report.</param>
        /// <param name="python">Gymnasium's env, unwrapped.</param>
        /// <param name="dotnet">Gym.NET's env.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        private static void AssertKeyAndStateSame(string what, PyObject python, CartPoleJaxEnv dotnet) {
            ByteContract.AssertSame($"{what}: rng", Outcome.CapturePython(() => python.GetAttr("rng")), Outcome.Capture(() => dotnet.Rng));
            ByteContract.AssertSame($"{what}: state", Outcome.CapturePython(() => python.GetAttr("state")), Outcome.Capture(() => dotnet.State, disposeResult: false));
        }

        /// <summary>
        ///     Gives both sides the same key, <c>[0, 99]</c>, where each drew its own from entropy, so a call before any seeded
        ///     reset compares the split too.
        /// </summary>
        /// <param name="python">Gymnasium's env or vector env.</param>
        /// <param name="assign">Assigns the key on Gym.NET's side (the env copies it).</param>
        internal static void SameKey(PyObject python, Action<NDArray> assign) {
            using NDArray key = np.array(new uint[] { 0, 99 });
            PythonRuntime.Run(() => {
                using PyObject value = key.ToNumpyCopy();
                python.SetAttr("rng", value);
            });
            assign(key);
        }

        /// <summary>
        ///     Writes the same state into both envs: a float32 array (as the env's own states are) or a float64 one (a NumPy array
        ///     assigned by a user, which <c>render_image</c> draws in float64).
        /// </summary>
        /// <param name="pair">The pair; Gymnasium's env is reached through it.</param>
        /// <param name="dotnet">Gym.NET's env in the pair.</param>
        /// <param name="values">The state's values.</param>
        /// <param name="single">Whether the state is float32.</param>
        /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
        private static void InjectState(GymPair pair, CartPoleJaxEnv dotnet, double[] values, bool single) {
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
        private static NDArray RenderFrame(CartPoleJaxEnv env) => ((RenderResult.Rgb)env.Render()).Frame;

        /// <summary>Gym.NET's <c>render()</c> of an <c>rgb_array</c> env as a harness frame.</summary>
        /// <param name="env">The env.</param>
        /// <returns>The frame.</returns>
        /// <exception cref="InvalidCastException">Thrown when the render returned no frame.</exception>
        private static Frame? RenderGymNet(CartPoleJaxEnv env) {
            using NDArray frame = RenderFrame(env);
            return new Frame((int)frame.shape[0], (int)frame.shape[1], frame.ToArray<byte>());
        }
    }
}
