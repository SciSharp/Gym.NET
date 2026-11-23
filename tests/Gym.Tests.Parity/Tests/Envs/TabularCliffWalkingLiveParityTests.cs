using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Gym.Environments.Envs.Tabular;
using Gym.Envs;
using Gym.Observations;
using Gym.Tests.Parity.Interop;
using Gym.Tests.Parity.Oracle;
using Gym.Tests.Parity.Pair;
using Gym.Tests.Parity.Session;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp;
using NumSharp.Interop.PythonNet;
using Python.Runtime;

namespace Gym.Tests.Parity.Tests.Envs {
    /// <summary>
    ///     tabular/CliffWalking-v0 against Gymnasium's <c>CliffWalkingJaxEnv</c> on JAX 0.12.1 (DR-121…DR-123), live and in
    ///     lockstep with Gym.NET's <see cref="CliffWalkingJaxEnv"/>: sampled and scripted walks with the key and the state after
    ///     every call, every action form JAX takes or refuses, Python scalars through the untyped step, seeds up to and past
    ///     int64, frames at every cell, the render errors, the jitted functional env called directly, options, spaces, metadata
    ///     and <c>make</c>'s stack.
    /// </summary>
    /// <remarks>
    ///     Gymnasium's observations and states are JAX arrays, which the harness describes through <c>np.asarray</c> (as
    ///     Gymnasium's own <c>JaxToNumpy</c> converts them); Gym.NET's are NumSharp arrays of the same dtype, shape and bytes.
    ///     Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/cliffwalking.py#L343">gymnasium/envs/tabular/cliffwalking.py</see>.
    /// </remarks>
    [TestClass]
    public sealed class TabularCliffWalkingLiveParityTests : ParityTestBase {
        /// <summary>The id compared.</summary>
        private const string Id = "tabular/CliffWalking-v0";

        /// <summary>Episodes of seeded sampled <c>(1,)</c> int32 actions, 200 steps each, the key and the state compared after every call.</summary>
        [TestMethod]
        public void GymNet_SampledEpisodes_MatchGymnasium() {
            var dotnet = new CliffWalkingJaxEnv();
            using var pair = new GymPair(PyGymEnv.Make(Id), new GymNetEnv(dotnet));
            for (long seed = 0; seed < 8; seed++) {
                pair.Reset(seed);
                AssertKeyAndStateSame($"seed {seed}, after the reset", pair, dotnet);
                IActionSource actions = ActionSources.Sampled(seed);
                actions.Start(pair);
                while (pair.StepsTaken < 200 && !pair.Ended) {
                    using ParityAction action = actions.Next(pair);
                    pair.Step(action);
                    AssertKeyAndStateSame($"seed {seed}, after step {pair.StepsTaken}", pair, dotnet);
                }
            }
        }

        /// <summary>
        ///     A scripted walk: up, along row 2 to the goal, then steps from the goal (right and down keep it there, up leaves
        ///     it, down returns), and left into the cliff from the goal's side (-100 and back to the start).
        /// </summary>
        [TestMethod]
        public void GymNet_WalkToTheGoalAndBeyond_MatchesGymnasium() {
            var dotnet = new CliffWalkingJaxEnv();
            using var pair = new GymPair(PyGymEnv.Make(Id), new GymNetEnv(dotnet));
            int[] walk = new[] { 0 }.Concat(Enumerable.Repeat(1, 11)).Concat(new[] { 2, 1, 2, 0, 2, 3, 3, 0, 0, 0, 0, 2, 2, 2, 2 }).ToArray();
            pair.Reset(4);
            foreach (int move in walk) {
                using ParityAction action = ParityAction.Continuous(np.array(new[] { move }));
                pair.Step(action);
                AssertKeyAndStateSame($"after step {pair.StepsTaken} ({move})", pair, dotnet);
            }
        }

        /// <summary>
        ///     Every action form JAX takes, each on a fresh seeded reset: the dtypes jit converts (int64 and uint64 wrapped,
        ///     float64 rounded to float32, float16, bool, the small integers, complex), values that match no direction, a NaN,
        ///     and the shapes that move and then fail in <c>float(reward)</c> or fail in the position's reshape, each with the
        ///     state and the key after it.
        /// </summary>
        [TestMethod]
        public void GymNet_ActionForms_MatchGymnasium() {
            var forms = new (string Text, Func<NDArray> Action)[] {
                ("int32 [1]", () => np.array(new[] { 1 })), ("int64 [0]", () => np.array(new long[] { 0 })),
                ("int64 [2**32 + 2]", () => np.array(new[] { 4294967298L })), ("uint64 [2**64 - 1]", () => np.array(new[] { ulong.MaxValue })),
                ("uint8 [3]", () => np.array(new byte[] { 3 })), ("int8 [-1]", () => np.array(new sbyte[] { -1 })), ("int16 [2]", () => np.array(new short[] { 2 })),
                ("uint16 [1]", () => np.array(new ushort[] { 1 })), ("uint32 [3]", () => np.array(new uint[] { 3 })),
                ("bool [True]", () => np.array(new[] { true })), ("bool [False]", () => np.array(new[] { false })),
                ("float16 [2]", () => np.array(new[] { (Half)2 })), ("float32 [1.5]", () => np.array(new[] { 1.5f })),
                ("float64 [2.0]", () => np.array(new[] { 2.0 })), ("float64 [1.0000000001]", () => np.array(new[] { 1.0000000001 })),
                ("float64 [1e300]", () => np.array(new[] { 1e300 })), ("float64 [nan]", () => np.array(new[] { double.NaN })),
                ("complex [1+0j]", () => np.array(new[] { new Complex(1, 0) })), ("complex [1+1j]", () => np.array(new[] { new Complex(1, 1) })),
                ("int32 [[1]]", () => np.array(new[,] { { 1 } })), ("int32 [[[2]]]", () => np.array(new[,,] { { { 2 } } })),
                ("int32 []", () => np.array(Array.Empty<int>())), ("int32 [1, 2]", () => np.array(new[] { 1, 2 })),
                ("int32 [[1, 2]]", () => np.array(new[,] { { 1, 2 } })), ("int32 [[1], [2]]", () => np.array(new[,] { { 1 }, { 2 } })),
                ("int32 0-d", () => NDArray.Scalar(1)), ("float64 0-d", () => NDArray.Scalar(2.0)),
            };
            var dotnet = new CliffWalkingJaxEnv();
            using var pair = new GymPair(PyGymEnv.Make(Id), new GymNetEnv(dotnet));
            foreach ((string text, Func<NDArray> form) in forms) {
                pair.Reset(5);
                // A first move up, so the forms that do not move leave a position other than the start.
                using (ParityAction up = ParityAction.Continuous(np.array(new[] { 0 })))
                    pair.Step(up);
                using ParityAction action = ParityAction.Continuous(form());
                pair.Step(action);
                AssertKeyAndStateSame($"step({text})", pair, dotnet);
            }
        }

        /// <summary>
        ///     Python scalars through the untyped step (a .NET number is the Python scalar jit makes a weak 0-d array of): every
        ///     one fails at <c>action[0]</c>, an int beyond int32 already at jit's parsing, <c>None</c> at the subscript; the key
        ///     was split before each failure.
        /// </summary>
        [TestMethod]
        public void GymNet_PythonScalars_RaiseAsGymnasium() {
            var values = new (string Text, object? Value)[] {
                ("1", 1L), ("0", 0L), ("True", true), ("1.5", 1.5), ("2**31", 2147483648L), ("-2**31 - 1", -2147483649L), ("None", null),
            };
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.tabular.cliffwalking.CliffWalkingJaxEnv());
            using var dotnet = new CliffWalkingJaxEnv();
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
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.tabular.cliffwalking.CliffWalkingJaxEnv());
            using var dotnet = new CliffWalkingJaxEnv();
            // Both keys are entropy-drawn here: make them the same one first, so the split before the failure is compared too.
            using (NDArray key = np.array(new uint[] { 0, 99 })) {
                PythonRuntime.Run(() => {
                    using PyObject value = key.ToNumpyCopy();
                    Python.gymnasium.envs.tabular.FunctionalJaxEnv.rng(python.Object, value);
                });
                dotnet.Rng = key;
            }

            using (NDArray action = np.array(new[] { 1 })) {
                Outcome pythonStep = Outcome.CapturePython(() => {
                    using PyObject value = action.ToNumpyCopy();
                    return Python.gymnasium.Env.step(python.Object, value);
                });
                ByteContract.AssertSame("step([1]) before reset", pythonStep, Outcome.Capture(() => dotnet.Step(action)));
            }

            ByteContract.AssertSame("rng after the failed step", Outcome.CapturePython(() => python.Object.GetAttr("rng")), Outcome.Capture(() => dotnet.Rng));
        }

        /// <summary>
        ///     Seeds through <c>PRNGKey</c>'s int64 path: small and large ones (int32 wrapping, 2^63 - 1), the <c>OverflowError</c>
        ///     from 2^63 (after the generator was reseeded), Gymnasium's error for a negative seed, and an unseeded reset going on
        ///     from the key; the observation, the key and the state after each.
        /// </summary>
        [TestMethod]
        public void GymNet_Seeds_MatchGymnasium() {
            BigInteger[] seeds = {
                0, 1, 42, int.MaxValue, 2147483648L, uint.MaxValue, 4294967296L, 4294967301L, (BigInteger)1099511627779L, long.MaxValue,
                BigInteger.Pow(2, 63), BigInteger.Pow(2, 64) + 1, -1,
            };
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.tabular.cliffwalking.CliffWalkingJaxEnv());
            using var dotnet = new CliffWalkingJaxEnv();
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
        ///     <c>rgb_array</c> frames after the reset and every step of a seeded sampled episode, and with the player injected at
        ///     each of the 48 cells (the cliff's and the goal's included).
        /// </summary>
        [TestMethod]
        public void GymNet_Frames_MatchGymnasium() {
            var dotnet = new CliffWalkingJaxEnv(renderMode: "rgb_array");
            using var pair = new GymPair(PyGymEnv.Make(Id, renderMode: "rgb_array"), new GymNetEnv(dotnet));
            PairRun run = pair.Run(9, ActionSources.Sampled(9), maxSteps: 30, frameEvery: 1);
            TestContext.WriteLine(run.ToString());
            for (int cell = 0; cell < 48; cell++) {
                (int row, int column) = (cell / 12, cell % 12);
                InjectPosition(pair, dotnet, row, column);
                pair.CompareFrame($"player at ({row}, {column})");
            }
        }

        /// <summary>
        ///     The render errors: before a reset (<c>AttributeError</c> for <c>state</c>), after <c>close()</c> (the render state is
        ///     gone: <c>cannot unpack non-iterable NoneType object</c>), and without <c>rgb_array</c> (<c>NotImplementedError</c>,
        ///     no render mode and <c>"ansi"</c> alike); a second close does nothing.
        /// </summary>
        [TestMethod]
        public void GymNet_RenderErrors_MatchGymnasium() {
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.tabular.cliffwalking.CliffWalkingJaxEnv("rgb_array"));
            using var dotnet = new CliffWalkingJaxEnv(renderMode: "rgb_array");
            ByteContract.AssertSame("render() before reset", Outcome.CapturePython(() => Python.gymnasium.Env.render(python.Object)), Outcome.Capture(() => Frame(dotnet)));
            Outcome.CapturePython(() => Python.gymnasium.Env.reset(python.Object, 2)).Expect("reset(seed=2)");
            ((IDisposable)dotnet.Reset(2).Observation).Dispose();
            ByteContract.AssertSame("render() after reset", Outcome.CapturePython(() => Python.gymnasium.Env.render(python.Object)), Outcome.Capture(() => Frame(dotnet)));
            PythonRuntime.Run(() => Python.gymnasium.Env.close(python.Object));
            dotnet.Close();
            ByteContract.AssertSame("render() after close", Outcome.CapturePython(() => Python.gymnasium.Env.render(python.Object)), Outcome.Capture(() => Frame(dotnet)));
            // A second close finds no render state and does nothing on either side.
            PythonRuntime.Run(() => Python.gymnasium.Env.close(python.Object));
            dotnet.Close();

            foreach (string? mode in new[] { null, "ansi" }) {
                using PyRef other = PyRef.Of(() => Python.gymnasium.envs.tabular.cliffwalking.CliffWalkingJaxEnv(mode));
                using var otherDotNet = new CliffWalkingJaxEnv(renderMode: mode);
                Outcome.CapturePython(() => Python.gymnasium.Env.reset(other.Object, 2)).Expect("reset(seed=2)");
                ((IDisposable)otherDotNet.Reset(2).Observation).Dispose();
                ByteContract.AssertSame($"render() with render_mode={mode ?? "None"}", Outcome.CapturePython(() => Python.gymnasium.Env.render(other.Object)),
                    Outcome.Capture(() => otherDotNet.Render()));
            }
        }

        /// <summary>
        ///     The jitted functional env called directly (the env's <c>func_env</c>): <c>initial</c>, then each direction's
        ///     <c>transition</c>, <c>observation</c>, <c>reward</c> and <c>terminal</c> from every cell, and <c>reward</c> of the
        ///     initial state (its 0-d <c>fallen</c> raises); and the module's <c>fell_off</c> over single and stacked positions.
        /// </summary>
        [TestMethod]
        public void GymNet_FunctionalEnv_MatchesGymnasium() {
            using PyRef python = PyRef.Of(() => {
                using PyObject env = Python.gymnasium.envs.tabular.cliffwalking.CliffWalkingJaxEnv();
                return Python.gymnasium.envs.tabular.FunctionalJaxEnv.func_env(env);
            });
            using var env = new CliffWalkingJaxEnv();
            CliffWalkingFunctional dotnet = env.FuncEnv;
            using NDArray key = np.array(new uint[] { 7, 11 });
            ByteContract.AssertSame("initial(key)", Outcome.CapturePython(() => {
                using PyObject k = key.ToNumpyCopy();
                return Python.gymnasium.envs.tabular.FuncEnv.initial(python.Object, k);
            }), Outcome.Capture(() => dotnet.Initial(key)));

            for (int cell = 0; cell < 48; cell++) {
                (int row, int column) = (cell / 12, cell % 12);
                for (int move = 0; move < 4; move++) {
                    using var state = new CliffWalkingState(np.array(new[] { row, column }), NDArray.Scalar(-1), NDArray.Scalar(false));
                    using NDArray action = np.array(new[] { move });
                    string what = $"({row}, {column}) move {move}";
                    using PyRef pythonNext = PyRef.Of(() => {
                        using PyObject p = state.PlayerPosition.ToNumpyCopy();
                        using PyObject l = state.LastAction.ToNumpyCopy();
                        using PyObject f = state.Fallen.ToNumpyCopy();
                        using PyObject s = Python.gymnasium.envs.tabular.cliffwalking.EnvState(p, l, f);
                        using PyObject a = action.ToNumpyCopy();
                        using PyObject k = key.ToNumpyCopy();
                        return Python.gymnasium.envs.tabular.FuncEnv.transition(python.Object, s, a, k);
                    });
                    using CliffWalkingState next = dotnet.Transition(state, action, key);
                    // The held state described in place: returning it from CapturePython would release the pair's reference.
                    ValueFacts pythonState = PythonRuntime.Run(() => ValueFacts.FromPython(pythonNext.Object));
                    ByteContract.AssertSame($"{what}: transition", Outcome.Returned(pythonState), Outcome.Returned(ValueFacts.Of(next)));
                    ByteContract.AssertSame($"{what}: observation", Outcome.CapturePython(() => {
                        using PyObject k = key.ToNumpyCopy();
                        return Python.gymnasium.envs.tabular.FuncEnv.observation(python.Object, pythonNext.Object, k);
                    }), Outcome.Capture(() => dotnet.Observation(next, key)));
                    ByteContract.AssertSame($"{what}: reward", Outcome.CapturePython(() => {
                        using PyObject a = action.ToNumpyCopy();
                        using PyObject k = key.ToNumpyCopy();
                        return Python.gymnasium.envs.tabular.FuncEnv.reward(python.Object, pythonNext.Object, a, pythonNext.Object, k);
                    }), Outcome.Capture(() => dotnet.Reward(next, action, next, key)));
                    ByteContract.AssertSame($"{what}: terminal", Outcome.CapturePython(() => {
                        using PyObject k = key.ToNumpyCopy();
                        return Python.gymnasium.envs.tabular.FuncEnv.terminal(python.Object, pythonNext.Object, k);
                    }), Outcome.Capture(() => dotnet.Terminal(next, key)));
                }
            }

            using (CliffWalkingState initial = dotnet.Initial(key)) {
                using NDArray action = np.array(new[] { 1 });
                ByteContract.AssertSame("reward of the initial state", Outcome.CapturePython(() => {
                    using PyObject k = key.ToNumpyCopy();
                    using PyObject s = Python.gymnasium.envs.tabular.FuncEnv.initial(python.Object, k);
                    using PyObject a = action.ToNumpyCopy();
                    return Python.gymnasium.envs.tabular.FuncEnv.reward(python.Object, s, a, s, k);
                }), Outcome.Capture(() => dotnet.Reward(initial, action, initial, key)));
            }

            var positions = new List<NDArray> { np.array(new[,] { { 3, 3, 0, 3 }, { 0, 1, 5, 10 } }), np.array(new[] { 3.0f, 10.5f }) };
            for (int cell = 0; cell < 48; cell++)
                positions.Add(np.array(new[] { cell / 12, cell % 12 }));
            foreach (NDArray position in positions) {
                using (position)
                    ByteContract.AssertSame($"fell_off({string.Join(",", position.shape)})", Outcome.CapturePython(() => {
                        using PyObject p = position.ToNumpyCopy();
                        return Python.gymnasium.envs.tabular.cliffwalking.fell_off(p);
                    }), Outcome.Capture(() => CliffWalkingFunctional.FellOff(position)));
            }
        }

        /// <summary>
        ///     <c>options</c> reach the functional env's attributes as Gymnasium's <c>self.__dict__.update(options)</c> does: an
        ///     observation space replaced through them becomes the env's, a new name becomes an attribute; another keyword is
        ///     <c>make</c>'s wrapped <c>TypeError</c>, which names the class the keyword failed on (Gymnasium's text names
        ///     <c>FuncEnv.__init__()</c>, where its env forwards <c>**kwargs</c>; Gym.NET's binds them on its own constructor, a
        ///     documented deviation pinned here).
        /// </summary>
        [TestMethod]
        public void GymNet_Options_MatchGymnasium() {
            ValueFacts python = Outcome.CapturePython(() => {
                using var id = new PyString(Id);
                return Python.evalStmts(
                    "env = gym.make(env_id, options={'observation_space': gym.spaces.Discrete(3), 'goal_note': 'g'})\n" +
                    "result = (repr(env.unwrapped.observation_space), env.unwrapped.func_env.goal_note)\n",
                    "result", ("gym", PythonRuntime.Import("gymnasium")), ("env_id", id));
            }).Expect("make with options");
            IEnv made = Gymnasium.Make(Id, new { options = new Dictionary<string, object?> { ["observation_space"] = new Gym.Spaces.Discrete(3), ["goal_note"] = "g" } });
            var unwrapped = (CliffWalkingJaxEnv)made.Unwrapped;
            ByteContract.AssertSame("options", Outcome.Returned(python),
                Outcome.Returned(ValueFacts.Of(new object?[] { made.ObservationSpace.ToString(), Gym.Utils.PyAttributes.GetAttr(unwrapped.FuncEnv, "goal_note") })));
            made.Dispose();

            // gym.make(id, foo=1) exactly as a user writes it (the tree's make row also passes render_mode=None, which make's
            // message would print among the kwargs).
            Outcome pythonError = Outcome.CapturePython(() => {
                using var id = new PyString(Id);
                return Python.evalStmts("result = gym.make(env_id, foo=1)\n", "result", ("gym", PythonRuntime.Import("gymnasium")), ("env_id", id));
            });
            Outcome dotnetError = Outcome.Capture(() => Gymnasium.Make(Id, new Dictionary<string, object?> { ["foo"] = 1L }));
            Assert.AreEqual(ExceptionMap.DotNetTypeFor(pythonError.Raised!.Type), dotnetError.Raised!.Type, $"the unexpected keyword's error type: python {pythonError.Raised} vs dotnet {dotnetError.Raised}");
            Assert.AreEqual("FuncEnv.__init__() got an unexpected keyword argument 'foo' was raised from the environment creator for tabular/CliffWalking-v0 with kwargs ({'foo': 1})", pythonError.Raised.Message);
            Assert.AreEqual("CliffWalkingJaxEnv.__init__() got an unexpected keyword argument 'foo' was raised from the environment creator for tabular/CliffWalking-v0 with kwargs ({'foo': 1})", dotnetError.Raised.Message);
        }

        /// <summary>
        ///     The spaces: <c>Box(0, 47, (1,), int32)</c> observations and <c>Box(0, 3, (1,), int32)</c> actions (<c>repr</c>,
        ///     seeded samples), the action space's samples being what the env takes.
        /// </summary>
        [TestMethod]
        public void GymNet_Spaces_MatchGymnasium() {
            using IEnv stack = Gymnasium.Make(Id);
            IEnv env = stack.Unwrapped;
            ClassicSpaces.AssertBoxSame("observation_space", Id, made => Python.gymnasium.Env.observation_space(made), (Gym.Spaces.Box)env.ObservationSpace);
            ClassicSpaces.AssertActionSpaceSame(Id, env.ActionSpace);
        }

        /// <summary>
        ///     <c>metadata</c>: the env's <c>{'render_modes': ['rgb_array'], 'render_fps': 50, 'jax': True}</c> and the functional
        ///     env's own, at 4 frames a second with its <c>autoreset_mode</c>.
        /// </summary>
        [TestMethod]
        public void GymNet_Metadata_MatchesGymnasium() {
            ValueFacts python = Outcome.CapturePython(() => {
                using var id = new PyString(Id);
                return Python.evalStmts("env = gym.make(env_id).unwrapped\nresult = (env.metadata, env.func_env.metadata)\n",
                    "result", ("gym", PythonRuntime.Import("gymnasium")), ("env_id", id));
            }).Expect("metadata");
            using var dotnet = new CliffWalkingJaxEnv();
            ByteContract.AssertSame("metadata", Outcome.Returned(python), Outcome.Returned(ValueFacts.Of(new object?[] { dotnet.Metadata, dotnet.FuncEnv.Metadata })));
        }

        /// <summary>
        ///     <c>make(id)</c>'s whole stack (<c>OrderEnforcing</c> only: no time limit, no passive checker) against
        ///     <c>Gymnasium.Make</c>: its <c>str</c> and seeded sampled episodes, and render before reset through it.
        /// </summary>
        [TestMethod]
        public void GymNet_MakeStack_MatchesGymnasium() {
            ValueFacts python = Outcome.CapturePython(() => {
                using PyObject made = Python.gymnasium.make(Id);
                return Python.builtins.str(made);
            }).Expect("str(make(id))");
            using IEnv made = Gymnasium.Make(Id);
            ByteContract.AssertSame("str(make(id))", Outcome.Returned(python), Outcome.Returned(ValueFacts.FromText(made.ToString()!)));
            using var pair = new GymPair(PyGymEnv.Make(Id, viaMake: true), new GymNetEnv(Gymnasium.Make(Id)));
            for (long seed = 300; seed < 304; seed++)
                pair.Run(seed, ActionSources.Sampled(seed), maxSteps: 100);
        }

        /// <summary>Compares both sides' key and state after a call of a pair (the unwrapped envs' <c>rng</c> and <c>state</c>).</summary>
        /// <param name="what">Where in the run, for the report.</param>
        /// <param name="pair">The pair.</param>
        /// <param name="dotnet">Gym.NET's env in the pair.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        private static void AssertKeyAndStateSame(string what, GymPair pair, CliffWalkingJaxEnv dotnet) {
            ByteContract.AssertSame($"{what}: rng", pair.Python.GetAttribute("rng"), Outcome.Capture(() => dotnet.Rng));
            ByteContract.AssertSame($"{what}: state", pair.Python.GetAttribute("state"), Outcome.Capture(() => dotnet.State, disposeResult: false));
        }

        /// <summary>Compares both sides' key and state after a call on a bare Gymnasium env.</summary>
        /// <param name="what">Where in the run, for the report.</param>
        /// <param name="python">Gymnasium's env, unwrapped.</param>
        /// <param name="dotnet">Gym.NET's env.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        internal static void AssertKeyAndStateSame(string what, PyObject python, CliffWalkingJaxEnv dotnet) {
            ByteContract.AssertSame($"{what}: rng", Outcome.CapturePython(() => python.GetAttr("rng")), Outcome.Capture(() => dotnet.Rng));
            ByteContract.AssertSame($"{what}: state", Outcome.CapturePython(() => python.GetAttr("state")), Outcome.Capture(() => dotnet.State, disposeResult: false));
        }

        /// <summary>Writes the same position into both envs' state (last action -1, not fallen), as a reset would leave it.</summary>
        /// <param name="pair">The pair; Gymnasium's env is reached through it.</param>
        /// <param name="dotnet">Gym.NET's env in the pair.</param>
        /// <param name="row">The row.</param>
        /// <param name="column">The column.</param>
        /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
        private static void InjectPosition(GymPair pair, CliffWalkingJaxEnv dotnet, int row, int column) {
            // The env keeps the injected state (its arrays included) as its own.
            var injected = new CliffWalkingState(np.array(new[] { row, column }), NDArray.Scalar(-1), NDArray.Scalar(false));
            pair.Python.WithUnwrapped(env => {
                using PyObject p = injected.PlayerPosition.ToNumpyCopy();
                using PyObject a = injected.LastAction.ToNumpyCopy();
                using PyObject f = injected.Fallen.ToNumpyCopy();
                using PyObject state = Python.gymnasium.envs.tabular.cliffwalking.EnvState(p, a, f);
                Python.gymnasium.envs.tabular.FunctionalJaxEnv.state(env, state);
            });
            dotnet.State = injected;
        }

        /// <summary>A reset's result as Gymnasium's <c>(obs, info)</c> tuple, the observation handed over to the caller.</summary>
        /// <param name="reset">The reset's result.</param>
        /// <returns>The tuple.</returns>
        private static object?[] ResetTuple(ResetResult<NDArray> reset) => new object?[] { reset.Observation, reset.Info };

        /// <summary>The env's frame, the array of its <c>rgb_array</c> render.</summary>
        /// <param name="env">The env.</param>
        /// <returns>The frame.</returns>
        /// <exception cref="InvalidCastException">Thrown when the render returned no frame.</exception>
        private static NDArray Frame(CliffWalkingJaxEnv env) => ((RenderResult.Rgb)env.Render()).Frame;
    }
}
