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
    ///     tabular/Blackjack-v0 against Gymnasium's <c>BlackJackJaxEnv</c> on JAX 0.12.1 (DR-121…DR-123), live and in lockstep
    ///     with Gym.NET's <see cref="BlackJackJaxEnv"/>: the inlined JAX random functions against <c>jax.random</c>, sampled and
    ///     strategy games with the key and the state after every call, every action form and its JAX arithmetic, Python scalars,
    ///     the reward rules on injected hands, hands past their slots, the module's functions and the jitted functional env,
    ///     seeds, frames, render errors, options, spaces, metadata and <c>make</c>'s stack.
    /// </summary>
    /// <remarks>
    ///     Gymnasium's observations and states are JAX arrays, which the harness describes through <c>np.asarray</c>; Gym.NET's
    ///     are NumSharp arrays of the same dtype, shape and bytes. A Python NaN is injected by its bits (an array crossed from
    ///     .NET), so both sides receive the same NaN. Reference:
    ///     <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L440">gymnasium/envs/tabular/blackjack.py</see>.
    /// </remarks>
    [TestClass]
    public sealed class TabularBlackjackLiveParityTests : ParityTestBase {
        /// <summary>The id compared.</summary>
        private const string Id = "tabular/Blackjack-v0";

        /// <summary>
        ///     The inlined <c>JaxRandom</c> against <c>jax.random</c> itself: the partitionable flag it follows, <c>PRNGKey</c> for
        ///     seeds up to 2^63 - 1 and its <c>OverflowError</c> past them, <c>split</c> into 2 and 5 keys for 50 keys, and
        ///     <c>randint(key, (3,), 0, 13)</c> (the deck's draw) for 200 keys.
        /// </summary>
        [TestMethod]
        public void GymNet_JaxRandom_IsJaxs() {
            Assert.IsTrue(PythonRuntime.Run(() => Python.jax.threefry_partitionable), "JAX's jax_threefry_partitionable is off: JaxRandom follows the default, on.");
            BigInteger[] seeds = { 0, 1, 42, int.MaxValue, 2147483648L, uint.MaxValue, 4294967296L, 4294967301L, (BigInteger)1099511627779L, long.MaxValue, BigInteger.Pow(2, 63), BigInteger.Pow(2, 64) + 1 };
            foreach (BigInteger seed in seeds) {
                ByteContract.AssertSame($"PRNGKey({seed})", Outcome.CapturePython(() => {
                    using PyObject value = PyConvert.ToPython(seed);
                    return Python.jax.random.PRNGKey(value);
                }), Outcome.Capture(() => JaxRandom.ToArray(JaxRandom.PrngKey(seed))));
            }

            for (long seed = 0; seed < 50; seed++) {
                (uint, uint) key = JaxRandom.PrngKey(seed);
                foreach (int num in new[] { 2, 5 }) {
                    ByteContract.AssertSame($"split(PRNGKey({seed}), {num})", Outcome.CapturePython(() => {
                        using PyObject value = PyConvert.ToPython(seed);
                        using PyObject k = Python.jax.random.PRNGKey(value);
                        return Python.jax.random.split(k, num);
                    }), Outcome.Capture(() => Keys(JaxRandom.Split(key, num))));
                }
            }

            for (long seed = 0; seed < 200; seed++) {
                (uint, uint) key = JaxRandom.PrngKey(seed);
                ByteContract.AssertSame($"randint(PRNGKey({seed}), (3,), 0, 13)", Outcome.CapturePython(() => {
                    using PyObject value = PyConvert.ToPython(seed);
                    using PyObject k = Python.jax.random.PRNGKey(value);
                    return Python.jax.random.randint(k, 3, 0, 13);
                }), Outcome.Capture(() => np.array(JaxRandom.RandInt(key, 3, 0, 13))));
            }
        }

        /// <summary>Games of seeded sampled actions, 150 seeds, every game to its end, the key and the state after every call.</summary>
        [TestMethod]
        public void GymNet_SampledGames_MatchGymnasium() {
            var dotnet = new BlackJackJaxEnv();
            using var pair = new GymPair(PyGymEnv.Make(Id), new GymNetEnv(dotnet));
            int steps = 0;
            for (long seed = 0; seed < 150; seed++) {
                pair.Reset(seed);
                AssertKeyAndStateSame($"seed {seed}, after the reset", pair, dotnet);
                IActionSource actions = ActionSources.Sampled(seed);
                actions.Start(pair);
                while (pair.StepsTaken < 20 && !pair.Ended) {
                    using ParityAction action = actions.Next(pair);
                    pair.Step(action);
                    AssertKeyAndStateSame($"seed {seed}, after step {pair.StepsTaken}", pair, dotnet);
                }

                steps += pair.StepsTaken;
            }

            TestContext.WriteLine($"150 games, {steps} steps");
        }

        /// <summary>
        ///     Games played by a fixed strategy (hit below 17, then stick), so the dealer's loop and every scoring path run
        ///     often: 150 seeds, Python ints as actions, the key and the state after every call.
        /// </summary>
        [TestMethod]
        public void GymNet_StrategyGames_MatchGymnasium() {
            var dotnet = new BlackJackJaxEnv();
            using var pair = new GymPair(PyGymEnv.Make(Id), new GymNetEnv(dotnet));
            for (long seed = 1000; seed < 1150; seed++) {
                pair.Reset(seed);
                for (int i = 0; i < 10 && !pair.Ended; i++) {
                    float sum;
                    using (NDArray total = BlackjackFunctional.SumHand(dotnet.State!.PlayerHand))
                        sum = total.GetAtIndex<float>(0);
                    using var action = ParityAction.Discrete(sum < 17 ? 1 : 0);
                    pair.Step(action);
                    AssertKeyAndStateSame($"seed {seed}, after step {pair.StepsTaken}", pair, dotnet);
                }
            }
        }

        /// <summary>
        ///     Every action form on three injected hands (a hit that does not bust, a hit that busts, a natural that sticks): the
        ///     dtypes jit converts and JAX's arithmetic in each (a uint32 bust pays 4294967296.0, int8 -128 wraps, a NaN or an
        ///     infinity that does not bust leaves <c>done</c> at 0 and the reward NaN), the refused shapes and complex values;
        ///     the result, the key and the state after each.
        /// </summary>
        [TestMethod]
        public void GymNet_ActionForms_MatchGymnasium() {
            var forms = new (string Text, Func<NDArray> Action)[] {
                ("int64 0", () => NDArray.Scalar(0L)), ("int64 1", () => NDArray.Scalar(1L)), ("int64 2", () => NDArray.Scalar(2L)), ("int64 -1", () => NDArray.Scalar(-1L)),
                ("int64 2**40", () => NDArray.Scalar(1099511627776L)), ("int64 2**31", () => NDArray.Scalar(2147483648L)),
                ("uint64 2**64 - 1", () => NDArray.Scalar(ulong.MaxValue)), ("uint8 1", () => NDArray.Scalar((byte)1)), ("uint8 255", () => NDArray.Scalar((byte)255)),
                ("int8 -1", () => NDArray.Scalar((sbyte)-1)), ("int8 -128", () => NDArray.Scalar((sbyte)-128)), ("int16 -2", () => NDArray.Scalar((short)-2)),
                ("uint16 3", () => NDArray.Scalar((ushort)3)), ("uint32 1", () => NDArray.Scalar(1u)), ("int32 3", () => NDArray.Scalar(3)),
                ("bool True", () => NDArray.Scalar(true)), ("bool False", () => NDArray.Scalar(false)),
                ("float16 2", () => NDArray.Scalar((Half)2)), ("float16 nan", () => NDArray.Scalar(Half.NaN)), ("float16 -0.5", () => NDArray.Scalar((Half)(-0.5f))),
                ("float32 0.5", () => NDArray.Scalar(0.5f)), ("float32 -0.5", () => NDArray.Scalar(-0.5f)), ("float32 -0.0", () => NDArray.Scalar(-0.0f)),
                ("float32 nan", () => NDArray.Scalar(float.NaN)), ("float32 inf", () => NDArray.Scalar(float.PositiveInfinity)), ("float32 -inf", () => NDArray.Scalar(float.NegativeInfinity)),
                ("float64 1e300", () => NDArray.Scalar(1e300)), ("float64 nan", () => NDArray.Scalar(double.NaN)), ("float64 0.0", () => NDArray.Scalar(0.0)),
                ("complex 1j", () => NDArray.Scalar(new Complex(0, 1))), ("int64 [1]", () => np.array(new[] { 1L })), ("int32 [[1]]", () => np.array(new[,] { { 1 } })),
                ("float32 [0.5]", () => np.array(new[] { 0.5f })),
            };
            var hands = new (string Text, float[] Player, float[] Dealer)[] {
                ("hit, no bust", new float[] { 2, 3 }, new float[] { 10, 7 }), ("hit, bust", new float[] { 10, 10 }, new float[] { 10, 7 }),
                ("natural", new float[] { 1, 10 }, new float[] { 10, 7 }),
            };
            var dotnet = new BlackJackJaxEnv();
            using var pair = new GymPair(PyGymEnv.Make(Id), new GymNetEnv(dotnet));
            foreach ((string handText, float[] player, float[] dealer) in hands) {
                foreach ((string text, Func<NDArray> form) in forms) {
                    pair.Reset(1);
                    InjectHands(pair, dotnet, player, dealer);
                    using ParityAction action = ParityAction.Continuous(form());
                    pair.Step(action);
                    AssertKeyAndStateSame($"{handText}: step({text})", pair, dotnet);
                }
            }
        }

        /// <summary>
        ///     Python scalars through the untyped step: ints (any non-zero hits), bools, floats, an int beyond int32 (jit's
        ///     <c>OverflowError</c>, after the key was split) and <c>None</c> (<c>cond predicate is None</c>).
        /// </summary>
        [TestMethod]
        public void GymNet_PythonScalars_MatchGymnasium() {
            var values = new (string Text, object? Value)[] {
                ("0", 0L), ("1", 1L), ("2", 2L), ("-1", -1L), ("True", true), ("False", false), ("0.5", 0.5), ("0.0", 0.0), ("2**31", 2147483648L), ("None", null),
            };
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.tabular.blackjack.BlackJackJaxEnv());
            using var dotnet = new BlackJackJaxEnv();
            IEnv untyped = dotnet;
            foreach ((string text, object? value) in values) {
                Outcome.CapturePython(() => Python.gymnasium.Env.reset(python.Object, 11)).Expect("reset(seed=11)");
                ((IDisposable)dotnet.Reset(11).Observation).Dispose();
                Outcome pythonStep = Outcome.CapturePython(() => {
                    using PyObject action = PyConvert.ToPython(value);
                    return Python.gymnasium.Env.step(python.Object, action);
                });
                FrozenLakeLiveParityTests.AssertStepSame($"step({text})", pythonStep, Outcome.Capture(() => FrozenLakeLiveParityTests.StepTuple(untyped.Step(value))));
                AssertKeyAndStateSame($"after step({text})", python.Object, dotnet);
            }
        }

        /// <summary>
        ///     Every reward rule on injected hands, stick and hit: wins, losses and draws, the dealer drawing to 17 or busting,
        ///     naturals on either side (Sutton and Barto's automatic win, both naturals a draw), a hit that busts or does not.
        /// </summary>
        [TestMethod]
        public void GymNet_RewardRules_MatchGymnasium() {
            var hands = new (float[] Player, float[] Dealer)[] {
                (new float[] { 1, 10 }, new float[] { 10, 7 }), (new float[] { 1, 10 }, new float[] { 1, 10 }), (new float[] { 10, 1 }, new float[] { 9, 9 }),
                (new float[] { 10, 10 }, new float[] { 10, 6 }), (new float[] { 10, 10 }, new float[] { 2, 3 }), (new float[] { 9, 8 }, new float[] { 10, 8 }),
                (new float[] { 5, 5, 1 }, new float[] { 10, 7 }), (new float[] { 1, 1 }, new float[] { 1, 5 }), (new float[] { 10, 9, 2 }, new float[] { 10, 1 }),
                (new float[] { 4, 2 }, new float[] { 6, 1 }), (new float[] { 10, 5, 7 }, new float[] { 3, 3 }), (new float[] { 1, 10, 10 }, new float[] { 7, 10 }),
                (new float[] { 1, 0, 10 }, new float[] { 10, 9 }), (new float[] { 2, 2 }, new float[] { 10, 0, 1 }),
            };
            var dotnet = new BlackJackJaxEnv();
            using var pair = new GymPair(PyGymEnv.Make(Id), new GymNetEnv(dotnet));
            foreach ((float[] player, float[] dealer) in hands) {
                foreach (long move in new long[] { 0, 1 }) {
                    pair.Reset(77);
                    InjectHands(pair, dotnet, player, dealer);
                    using var action = ParityAction.Discrete(move);
                    pair.Step(action);
                    AssertKeyAndStateSame($"[{string.Join(", ", player)}] vs [{string.Join(", ", dealer)}], step({move})", pair, dotnet);
                }
            }
        }

        /// <summary>
        ///     Hands whose count names a slot past the end (21 and 22: the card is drawn and dropped, the count goes on), a
        ///     negative count (-1 writes the last slot), one past the negative end (-22, dropped), and a player of 21 aces.
        /// </summary>
        [TestMethod]
        public void GymNet_HandsPastTheirSlots_MatchGymnasium() {
            var dotnet = new BlackJackJaxEnv();
            using var pair = new GymPair(PyGymEnv.Make(Id), new GymNetEnv(dotnet));
            float[] aces = Enumerable.Repeat(1f, 21).ToArray();
            foreach ((string text, float[] player, int playerCards) in new[] {
                         ("21 aces, count 21", aces, 21), ("21 aces, count 22", aces, 22), ("[2, 3], count -1", new float[] { 2, 3 }, -1), ("[2, 3], count -22", new float[] { 2, 3 }, -22),
                     }) {
                pair.Reset(8);
                InjectHands(pair, dotnet, player, new float[] { 10, 7 }, playerCards);
                for (int i = 0; i < 3; i++) {
                    using var hit = ParityAction.Discrete(1);
                    pair.Step(hit);
                    AssertKeyAndStateSame($"{text}: hit {i + 1}", pair, dotnet);
                }
            }
        }

        /// <summary>
        ///     The module's functions, called directly (eagerly, as Gymnasium's tests do): <c>random_card</c>, <c>draw_hand</c>
        ///     and <c>draw_card</c> (slots 0, 20, 21, -1, -22) on 20 keys; the hand functions over every hand of up to three
        ///     cards; <c>cmp</c> over pairs of scores; <c>take</c>, <c>notake</c>, <c>dealer_stop</c> and <c>draw_card_wrapper</c>.
        /// </summary>
        [TestMethod]
        public void GymNet_ModuleFunctions_MatchGymnasium() {
            for (long seed = 0; seed < 20; seed++) {
                using NDArray key = JaxRandom.ToArray(JaxRandom.PrngKey(seed));
                using NDArray empty = np.zeros(new Shape(21), np.float32);
                ByteContract.AssertSame($"random_card(PRNGKey({seed}))", CallPython("random_card", key), Outcome.Capture(() => BlackjackFunctional.RandomCard(key)));
                ByteContract.AssertSame($"draw_hand(PRNGKey({seed}), zeros(21))", CallPython("draw_hand", key, empty), Outcome.Capture(() => BlackjackFunctional.DrawHand(key, empty)));
                foreach (int slot in new[] { 0, 20, 21, -1, -22 }) {
                    using NDArray index = NDArray.Scalar(slot);
                    ByteContract.AssertSame($"draw_card(PRNGKey({seed}), zeros(21), {slot})", CallPython("draw_card", key, empty, index),
                        Outcome.Capture(() => BlackjackFunctional.DrawCard(key, empty, index)));
                }
            }

            var hands = new List<float[]> { Array.Empty<float>() };
            for (int a = 1; a <= 10; a++) {
                hands.Add(new float[] { a });
                for (int b = 1; b <= 10; b++) {
                    hands.Add(new float[] { a, b });
                    for (int c = 1; c <= 10; c += 3)
                        hands.Add(new float[] { a, b, c });
                }
            }

            var functions = new (string Name, Func<NDArray, NDArray> DotNet)[] {
                ("usable_ace", BlackjackFunctional.UsableAce), ("sum_hand", BlackjackFunctional.SumHand), ("is_bust", BlackjackFunctional.IsBust),
                ("score", BlackjackFunctional.Score), ("is_natural", BlackjackFunctional.IsNatural),
            };
            foreach (float[] cards in hands) {
                using NDArray hand = Hand(cards);
                foreach ((string name, Func<NDArray, NDArray> dotnet) in functions)
                    ByteContract.AssertSame($"{name}([{string.Join(", ", cards)}])", CallPython(name, hand), Outcome.Capture(() => dotnet(hand)));
            }

            float[] scores = { 0, 1, 17, 21, 22, float.NaN };
            foreach (float a in scores) {
                foreach (float b in scores) {
                    using NDArray left = NDArray.Scalar(a);
                    using NDArray right = NDArray.Scalar(b);
                    ByteContract.AssertSame($"cmp({a}, {b})", CallPython("cmp", left, right), Outcome.Capture(() => BlackjackFunctional.Cmp(left, right)));
                }
            }

            using NDArray stateKey = JaxRandom.ToArray(JaxRandom.PrngKey(31));
            using BlackjackState state = MakeState(new float[] { 4, 2 }, new float[] { 3, 2 }, 2, 2);
            foreach (string name in new[] { "take", "notake" }) {
                ByteContract.AssertSame($"{name}((state, key))", Outcome.CapturePython(() => {
                    using PyObject s = PythonState(state, asJax: true);
                    using PyObject k = Jax(stateKey);
                    using var argument = new PyTuple(new[] { s, k });
                    return Python.gymnasium.envs.tabular.blackjack.function(name, argument);
                }), Outcome.Capture(() => name == "take" ? BlackjackFunctional.Take((state, stateKey)) : BlackjackFunctional.Notake((state, stateKey))));
            }

            using NDArray slotIndex = NDArray.Scalar(2);
            using NDArray dealerHand = Hand(new float[] { 3, 2 });
            foreach (string name in new[] { "dealer_stop", "draw_card_wrapper" }) {
                ByteContract.AssertSame($"{name}((key, hand, 2))", Outcome.CapturePython(() => {
                    using PyObject k = Jax(stateKey);
                    using PyObject h = Jax(dealerHand);
                    using PyObject i = Jax(slotIndex);
                    using var argument = new PyTuple(new[] { k, h, i });
                    return Python.gymnasium.envs.tabular.blackjack.function(name, argument);
                }), Outcome.Capture(() => name == "dealer_stop"
                    ? (object)BlackjackFunctional.DealerStop((stateKey, dealerHand, slotIndex))
                    : BlackjackFunctional.DrawCardWrapper((stateKey, dealerHand, slotIndex))));
            }
        }

        /// <summary>
        ///     The jitted functional env called directly (the env's <c>func_env</c>): <c>initial</c> on 10 keys, then for a stick
        ///     and a hit from each initial state <c>transition</c>, <c>observation</c>, <c>terminal</c> and <c>reward</c>, the last
        ///     also under the three other params (<c>natural</c> alone pays 1.5 for a winning natural, neither rule changes
        ///     nothing), on hands where the rules differ; and the key checks of <c>initial</c>.
        /// </summary>
        [TestMethod]
        public void GymNet_FunctionalEnv_MatchesGymnasium() {
            using PyRef python = PyRef.Of(() => {
                using PyObject env = Python.gymnasium.envs.tabular.blackjack.BlackJackJaxEnv();
                return Python.gymnasium.envs.tabular.FunctionalJaxEnv.func_env(env);
            });
            using var env = new BlackJackJaxEnv();
            BlackjackFunctional dotnet = env.FuncEnv;
            for (long seed = 0; seed < 10; seed++) {
                using NDArray key = JaxRandom.ToArray(JaxRandom.PrngKey(seed));
                using PyRef pythonState = PyRef.Of(() => {
                    using PyObject k = key.ToNumpyCopy();
                    return Python.gymnasium.envs.tabular.FuncEnv.initial(python.Object, k);
                });
                using BlackjackState state = dotnet.Initial(key);
                ByteContract.AssertSame($"initial(PRNGKey({seed}))", Outcome.Returned(PythonRuntime.Run(() => ValueFacts.FromPython(pythonState.Object))), Outcome.Returned(ValueFacts.Of(state)));
                foreach (long move in new long[] { 0, 1 }) {
                    using NDArray action = NDArray.Scalar(move);
                    using PyRef pythonNext = PyRef.Of(() => {
                        using PyObject a = action.ToNumpyCopy();
                        using PyObject k = key.ToNumpyCopy();
                        return Python.gymnasium.envs.tabular.FuncEnv.transition(python.Object, pythonState.Object, a, k);
                    });
                    using BlackjackState next = dotnet.Transition(state, action, key);
                    string what = $"PRNGKey({seed}), action {move}";
                    ByteContract.AssertSame($"{what}: transition", Outcome.Returned(PythonRuntime.Run(() => ValueFacts.FromPython(pythonNext.Object))), Outcome.Returned(ValueFacts.Of(next)));
                    ByteContract.AssertSame($"{what}: observation", Outcome.CapturePython(() => {
                        using PyObject k = key.ToNumpyCopy();
                        return Python.gymnasium.envs.tabular.FuncEnv.observation(python.Object, pythonNext.Object, k);
                    }), Outcome.Capture(() => dotnet.Observation(next, key)));
                    ByteContract.AssertSame($"{what}: terminal", Outcome.CapturePython(() => {
                        using PyObject k = key.ToNumpyCopy();
                        return Python.gymnasium.envs.tabular.FuncEnv.terminal(python.Object, pythonNext.Object, k);
                    }), Outcome.Capture(() => dotnet.Terminal(next, key)));
                    ByteContract.AssertSame($"{what}: reward", Outcome.CapturePython(() => {
                        using PyObject a = action.ToNumpyCopy();
                        using PyObject k = key.ToNumpyCopy();
                        return Python.gymnasium.envs.tabular.FuncEnv.reward(python.Object, pythonState.Object, a, pythonNext.Object, k);
                    }), Outcome.Capture(() => dotnet.Reward(state, action, next, key)));
                }
            }

            // The params' rules on hands where they differ: a natural against a dealer's 17 (Sutton and Barto: 1; natural: 1.5),
            // both naturals (a draw under both), and a plain win. Gymnasium's jitted reward refuses explicit params (`if
            // params.natural` on a traced value raises TracerBoolConversionError, pinned below); its un-jitted
            // BlackjackFunctional applies them, as Gym.NET's reward does, so that is the one compared.
            var cases = new (float[] Player, float[] Dealer)[] {
                (new float[] { 1, 10 }, new float[] { 10, 7 }), (new float[] { 1, 10 }, new float[] { 1, 10 }), (new float[] { 10, 9 }, new float[] { 10, 7 }),
                (new float[] { 10, 1 }, new float[] { 10, 7, 4 }),
            };
            using PyRef eager = PyRef.Of(() => Python.gymnasium.envs.tabular.blackjack.BlackjackFunctional());
            foreach ((bool natural, bool suttonAndBarto) in new[] { (false, true), (true, false), (false, false), (true, true) }) {
                foreach ((float[] player, float[] dealer) in cases) {
                    using BlackjackState next = MakeState(player, dealer, player.Length, dealer.Length);
                    using NDArray stick = NDArray.Scalar(0L);
                    using NDArray key = JaxRandom.ToArray(JaxRandom.PrngKey(3));
                    ValueFacts pythonReward = Outcome.CapturePython(() => {
                        using PyObject s = PythonState(next, asJax: true);
                        using PyObject a = Jax(stick);
                        using PyObject k = Jax(key);
                        using PyObject n = PyConvert.ToPython(natural);
                        using PyObject b = PyConvert.ToPython(suttonAndBarto);
                        return Python.evalStmts("from gymnasium.envs.tabular.blackjack import BlackJackParams\n" +
                                                "result = f.reward(s, a, s, k, BlackJackParams(natural=n, sutton_and_barto=b))\n", "result",
                            ("f", eager.Object), ("s", s), ("a", a), ("k", k), ("n", n), ("b", b));
                    }).Expect("reward with params");
                    ByteContract.AssertSame($"reward natural={natural} sutton_and_barto={suttonAndBarto} [{string.Join(", ", player)}] vs [{string.Join(", ", dealer)}]",
                        Outcome.Returned(pythonReward), Outcome.Capture(() => dotnet.Reward(next, stick, next, key, new BlackJackParams(natural, suttonAndBarto))));
                }
            }

            using (BlackjackState next = MakeState(new float[] { 1, 10 }, new float[] { 10, 7 }, 2, 2))
            using (NDArray stick = NDArray.Scalar(0L))
            using (NDArray key = JaxRandom.ToArray(JaxRandom.PrngKey(3))) {
                Outcome jitted = Outcome.CapturePython(() => {
                    using PyObject s = PythonState(next);
                    using PyObject a = stick.ToNumpyCopy();
                    using PyObject k = key.ToNumpyCopy();
                    return Python.evalStmts("from gymnasium.envs.tabular.blackjack import BlackJackParams\n" +
                                            "result = f.reward(s, a, s, k, BlackJackParams(natural=True, sutton_and_barto=False))\n", "result",
                        ("f", python.Object), ("s", s), ("a", a), ("k", k));
                });
                Assert.AreEqual("jax.errors.TracerBoolConversionError", jitted.Raised?.Type,
                    "Gymnasium's jitted reward took explicit params: Gym.NET's reading of DR-121 (the un-jitted function's rules) needs revisiting.");
            }

            var badKeys = new (string Text, Func<NDArray> Key)[] {
                ("int32 [0, 1]", () => np.array(new[] { 0, 1 })), ("uint32 0-d", () => NDArray.Scalar(1u)), ("uint32 (3, 2)", () => np.zeros(new Shape(3, 2), np.uint32)),
                ("float32 [0, 1]", () => np.array(new[] { 0f, 1f })),
            };
            foreach ((string text, Func<NDArray> make) in badKeys) {
                using NDArray badKey = make();
                ByteContract.AssertSame($"initial({text})", Outcome.CapturePython(() => {
                    using PyObject k = badKey.ToNumpyCopy();
                    return Python.gymnasium.envs.tabular.FuncEnv.initial(python.Object, k);
                }), Outcome.Capture(() => dotnet.Initial(badKey)));
            }

            ByteContract.AssertSame("initial(None)", Outcome.CapturePython(() => {
                using PyObject none = PyConvert.ToPython(null);
                return Python.gymnasium.envs.tabular.FuncEnv.initial(python.Object, none);
            }), Outcome.Capture(() => dotnet.Initial(null)));
        }

        /// <summary>
        ///     Seeds through <c>PRNGKey</c>'s int64 path (int32 wrapping, 2^63 - 1, the <c>OverflowError</c> from 2^63), the
        ///     error for a negative seed, and an unseeded reset going on from the key: the deal, the key and the state after each.
        /// </summary>
        [TestMethod]
        public void GymNet_Seeds_MatchGymnasium() {
            BigInteger[] seeds = {
                0, 1, 42, int.MaxValue, 2147483648L, uint.MaxValue, 4294967296L, 4294967301L, (BigInteger)1099511627779L, long.MaxValue,
                BigInteger.Pow(2, 63), BigInteger.Pow(2, 64) + 1, -1,
            };
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.tabular.blackjack.BlackJackJaxEnv());
            using var dotnet = new BlackJackJaxEnv();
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

            for (int i = 0; i < 5; i++) {
                ByteContract.AssertSame($"reset() unseeded #{i + 1}", Outcome.CapturePython(() => Python.gymnasium.Env.reset(python.Object)),
                    Outcome.Capture(() => ResetTuple(dotnet.Reset())));
                AssertKeyAndStateSame($"after reset() #{i + 1}", python.Object, dotnet);
            }
        }

        /// <summary>
        ///     <c>rgb_array</c> frames after the reset and every step of 40 seeded games, and of injected hands at the totals'
        ///     extremes and every face-up value (an ace shown as A, a ten as the render state's queen of spades).
        /// </summary>
        [TestMethod]
        public void GymNet_Frames_MatchGymnasium() {
            var dotnet = new BlackJackJaxEnv(renderMode: "rgb_array");
            using var pair = new GymPair(PyGymEnv.Make(Id, renderMode: "rgb_array"), new GymNetEnv(dotnet));
            for (long seed = 0; seed < 40; seed++)
                pair.Run(seed, ActionSources.Sampled(seed), maxSteps: 10, frameEvery: 1);

            pair.Reset(5);
            for (int face = 1; face <= 10; face++) {
                foreach (float[] player in new[] { new float[] { 2, 2 }, new float[] { 1, 9 }, new float[] { 10, 10, 10, 1 }, new float[] { 1, 1 } }) {
                    InjectHands(pair, dotnet, player, new float[] { face, 6 });
                    pair.CompareFrame($"[{string.Join(", ", player)}] vs face-up {face}");
                }
            }
        }

        /// <summary>
        ///     The render errors: before a reset (<c>AttributeError</c> for <c>state</c>), after <c>close()</c> (<c>cannot unpack
        ///     non-iterable NoneType object</c>), and without <c>rgb_array</c> (<c>NotImplementedError</c>).
        /// </summary>
        [TestMethod]
        public void GymNet_RenderErrors_MatchGymnasium() {
            using PyRef python = PyRef.Of(() => Python.gymnasium.envs.tabular.blackjack.BlackJackJaxEnv("rgb_array"));
            using var dotnet = new BlackJackJaxEnv(renderMode: "rgb_array");
            ByteContract.AssertSame("render() before reset", Outcome.CapturePython(() => Python.gymnasium.Env.render(python.Object)), Outcome.Capture(() => Frame(dotnet)));
            Outcome.CapturePython(() => Python.gymnasium.Env.reset(python.Object, 2)).Expect("reset(seed=2)");
            ((IDisposable)dotnet.Reset(2).Observation).Dispose();
            ByteContract.AssertSame("render() after reset", Outcome.CapturePython(() => Python.gymnasium.Env.render(python.Object)), Outcome.Capture(() => Frame(dotnet)));
            PythonRuntime.Run(() => Python.gymnasium.Env.close(python.Object));
            dotnet.Close();
            ByteContract.AssertSame("render() after close", Outcome.CapturePython(() => Python.gymnasium.Env.render(python.Object)), Outcome.Capture(() => Frame(dotnet)));

            using PyRef bare = PyRef.Of(() => Python.gymnasium.envs.tabular.blackjack.BlackJackJaxEnv());
            using var bareDotNet = new BlackJackJaxEnv();
            Outcome.CapturePython(() => Python.gymnasium.Env.reset(bare.Object, 2)).Expect("reset(seed=2)");
            ((IDisposable)bareDotNet.Reset(2).Observation).Dispose();
            ByteContract.AssertSame("render() without a render mode", Outcome.CapturePython(() => Python.gymnasium.Env.render(bare.Object)), Outcome.Capture(() => bareDotNet.Render()));
        }

        /// <summary>
        ///     <c>options</c> reach the functional env's attributes (<c>natural</c> becomes an attribute nothing reads, so the
        ///     rewards stay Sutton and Barto's), <c>default_params</c> is <c>BlackJackParams(natural=False, sutton_and_barto=True)</c>
        ///     either way; a keyword other than <c>options</c> is <c>make</c>'s wrapped <c>TypeError</c>, whose class name is
        ///     Gym.NET's own (a documented deviation, pinned here).
        /// </summary>
        [TestMethod]
        public void GymNet_Options_MatchGymnasium() {
            ValueFacts python = Outcome.CapturePython(() => {
                using var id = new PyString(Id);
                return Python.evalStmts(
                    "env = gym.make(env_id, options={'natural': True})\n" +
                    "result = (env.unwrapped.func_env.natural, repr(env.unwrapped.func_env.default_params))\n",
                    "result", ("gym", PythonRuntime.Import("gymnasium")), ("env_id", id));
            }).Expect("make with options");
            using IEnv made = Gymnasium.Make(Id, new { options = new Dictionary<string, object?> { ["natural"] = true } });
            var unwrapped = (BlackJackJaxEnv)made.Unwrapped;
            ByteContract.AssertSame("options", Outcome.Returned(python),
                Outcome.Returned(ValueFacts.Of(new object?[] { Gym.Utils.PyAttributes.GetAttr(unwrapped.FuncEnv, "natural"), unwrapped.FuncEnv.DefaultParams!.ToString() })));

            using var pair = new GymPair(PyGymEnv.Make(Id, new Dictionary<string, object?> { ["options"] = new Dictionary<string, object?> { ["natural"] = true } }),
                new GymNetEnv(new BlackJackJaxEnv(options: new Dictionary<string, object?> { ["natural"] = true })));
            for (long seed = 40; seed < 90; seed++)
                pair.Run(seed, ActionSources.Sampled(seed), maxSteps: 20);

            Outcome pythonError = Outcome.CapturePython(() => {
                using var id = new PyString(Id);
                return Python.evalStmts("result = gym.make(env_id, natural=True)\n", "result", ("gym", PythonRuntime.Import("gymnasium")), ("env_id", id));
            });
            Outcome dotnetError = Outcome.Capture(() => Gymnasium.Make(Id, new Dictionary<string, object?> { ["natural"] = true }));
            Assert.AreEqual(ExceptionMap.DotNetTypeFor(pythonError.Raised!.Type), dotnetError.Raised!.Type, $"the unexpected keyword's error type: python {pythonError.Raised} vs dotnet {dotnetError.Raised}");
            Assert.AreEqual("FuncEnv.__init__() got an unexpected keyword argument 'natural' was raised from the environment creator for tabular/Blackjack-v0 with kwargs ({'natural': True})", pythonError.Raised.Message);
            Assert.AreEqual("BlackJackJaxEnv.__init__() got an unexpected keyword argument 'natural' was raised from the environment creator for tabular/Blackjack-v0 with kwargs ({'natural': True})", dotnetError.Raised.Message);
        }

        /// <summary>The spaces: <c>Box([1 1 0], [32 11 1], (3,), int32)</c> observations (<c>repr</c>, seeded samples) and <c>Discrete(2)</c> actions.</summary>
        [TestMethod]
        public void GymNet_Spaces_MatchGymnasium() {
            using IEnv stack = Gymnasium.Make(Id);
            IEnv env = stack.Unwrapped;
            ClassicSpaces.AssertBoxSame("observation_space", Id, made => Python.gymnasium.Env.observation_space(made), (Gym.Spaces.Box)env.ObservationSpace);
            ClassicSpaces.AssertActionSpaceSame(Id, env.ActionSpace);
        }

        /// <summary>
        ///     <c>metadata</c>: the env's <c>{'render_modes': ['rgb_array'], 'render_fps': 50, 'jax': True}</c> and the functional
        ///     env's own, Gymnasium's misspelt <c>autoreseet-mode</c> included.
        /// </summary>
        [TestMethod]
        public void GymNet_Metadata_MatchesGymnasium() {
            ValueFacts python = Outcome.CapturePython(() => {
                using var id = new PyString(Id);
                return Python.evalStmts("env = gym.make(env_id).unwrapped\nresult = (env.metadata, env.func_env.metadata)\n",
                    "result", ("gym", PythonRuntime.Import("gymnasium")), ("env_id", id));
            }).Expect("metadata");
            using var dotnet = new BlackJackJaxEnv();
            ByteContract.AssertSame("metadata", Outcome.Returned(python), Outcome.Returned(ValueFacts.Of(new object?[] { dotnet.Metadata, dotnet.FuncEnv.Metadata })));
        }

        /// <summary><c>make(id)</c>'s stack (<c>OrderEnforcing</c> only) against <c>Gymnasium.Make</c>: its <c>str</c> and 100 seeded games.</summary>
        [TestMethod]
        public void GymNet_MakeStack_MatchesGymnasium() {
            ValueFacts python = Outcome.CapturePython(() => {
                using PyObject made = Python.gymnasium.make(Id);
                return Python.builtins.str(made);
            }).Expect("str(make(id))");
            using IEnv made = Gymnasium.Make(Id);
            ByteContract.AssertSame("str(make(id))", Outcome.Returned(python), Outcome.Returned(ValueFacts.FromText(made.ToString()!)));
            using var pair = new GymPair(PyGymEnv.Make(Id, viaMake: true), new GymNetEnv(Gymnasium.Make(Id)));
            for (long seed = 500; seed < 600; seed++)
                pair.Run(seed, ActionSources.Sampled(seed), maxSteps: 20);
        }

        /// <summary>Compares both sides' key and state after a call of a pair.</summary>
        /// <param name="what">Where in the run, for the report.</param>
        /// <param name="pair">The pair.</param>
        /// <param name="dotnet">Gym.NET's env in the pair.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        private static void AssertKeyAndStateSame(string what, GymPair pair, BlackJackJaxEnv dotnet) {
            ByteContract.AssertSame($"{what}: rng", pair.Python.GetAttribute("rng"), Outcome.Capture(() => dotnet.Rng));
            ByteContract.AssertSame($"{what}: state", pair.Python.GetAttribute("state"), Outcome.Capture(() => dotnet.State, disposeResult: false));
        }

        /// <summary>Compares both sides' key and state after a call on a bare Gymnasium env.</summary>
        /// <param name="what">Where in the run, for the report.</param>
        /// <param name="python">Gymnasium's env, unwrapped.</param>
        /// <param name="dotnet">Gym.NET's env.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        private static void AssertKeyAndStateSame(string what, PyObject python, BlackJackJaxEnv dotnet) {
            ByteContract.AssertSame($"{what}: rng", Outcome.CapturePython(() => python.GetAttr("rng")), Outcome.Capture(() => dotnet.Rng));
            ByteContract.AssertSame($"{what}: state", Outcome.CapturePython(() => python.GetAttr("state")), Outcome.Capture(() => dotnet.State, disposeResult: false));
        }

        /// <summary>
        ///     Writes the same hands into both envs' state: float32 hands padded to 21 slots, the counts (the hands' lengths
        ///     unless given) and <c>done</c> 0.
        /// </summary>
        /// <param name="pair">The pair; Gymnasium's env is reached through it.</param>
        /// <param name="dotnet">Gym.NET's env in the pair.</param>
        /// <param name="player">The player's cards.</param>
        /// <param name="dealer">The dealer's cards.</param>
        /// <param name="playerCards">The player's count, or <see langword="null"/> for the hand's length.</param>
        /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
        private static void InjectHands(GymPair pair, BlackJackJaxEnv dotnet, float[] player, float[] dealer, int? playerCards = null) {
            // The env keeps the injected state (its arrays included) as its own.
            BlackjackState injected = MakeState(player, dealer, playerCards ?? player.Length, dealer.Length);
            pair.Python.WithUnwrapped(env => {
                using PyObject state = PythonState(injected);
                Python.gymnasium.envs.tabular.FunctionalJaxEnv.state(env, state);
            });
            dotnet.State = injected;
        }

        /// <summary>A state of new arrays: the hands padded to 21 float32 slots, the counts as 0-d int32, <c>done</c> 0.</summary>
        /// <param name="player">The player's cards.</param>
        /// <param name="dealer">The dealer's cards.</param>
        /// <param name="playerCards">The player's count.</param>
        /// <param name="dealerCards">The dealer's count.</param>
        /// <returns>The state, which the caller owns.</returns>
        private static BlackjackState MakeState(float[] player, float[] dealer, int playerCards, int dealerCards) =>
            new(Hand(dealer), Hand(player), NDArray.Scalar(dealerCards), NDArray.Scalar(playerCards), NDArray.Scalar(0));

        /// <summary>
        ///     Gymnasium's <c>EnvState</c> of the same arrays, for injection or a direct call: NumPy copies (which jitted functions
        ///     convert on the way in), or JAX arrays for an eager call of the module's functions. Must run under the GIL.
        /// </summary>
        /// <param name="state">The state.</param>
        /// <param name="asJax">Whether the fields are JAX arrays rather than NumPy ones.</param>
        /// <returns>A new owned reference to the named tuple.</returns>
        private static PyObject PythonState(BlackjackState state, bool asJax = false) {
            Func<NDArray, PyObject> convert = asJax ? Jax : array => array.ToNumpyCopy();
            using PyObject dealer = convert(state.DealerHand);
            using PyObject player = convert(state.PlayerHand);
            using PyObject dealerCards = convert(state.DealerCards);
            using PyObject playerCards = convert(state.PlayerCards);
            using PyObject done = convert(state.Done);
            return Python.gymnasium.envs.tabular.blackjack.EnvState(dealer, player, dealerCards, playerCards, done);
        }

        /// <summary>A JAX array of an array's NumPy copy (a key, a hand, a count), as the env's own functions hold them. Must run under the GIL.</summary>
        /// <param name="array">The array.</param>
        /// <returns>A new owned reference to the JAX array.</returns>
        private static PyObject Jax(NDArray array) {
            using PyObject copy = array.ToNumpyCopy();
            return Python.jax.numpy.asarray(copy);
        }

        /// <summary>A reset's result as Gymnasium's <c>(obs, info)</c> tuple, the observation handed over to the caller.</summary>
        /// <param name="reset">The reset's result.</param>
        /// <returns>The tuple.</returns>
        private static object?[] ResetTuple(ResetResult<NDArray> reset) => new object?[] { reset.Observation, reset.Info };

        /// <summary>A hand padded to 21 float32 slots.</summary>
        /// <param name="cards">The cards.</param>
        /// <returns>A new array the caller owns.</returns>
        private static NDArray Hand(float[] cards) {
            var slots = new float[21];
            cards.CopyTo(slots, 0);
            return np.array(slots);
        }

        /// <summary>Keys as JAX's <c>split</c> returns them: a uint32 <c>(n, 2)</c> array.</summary>
        /// <param name="keys">The keys.</param>
        /// <returns>A new array the caller owns.</returns>
        private static NDArray Keys((uint K1, uint K2)[] keys) {
            var words = new uint[keys.Length, 2];
            for (int i = 0; i < keys.Length; i++)
                (words[i, 0], words[i, 1]) = keys[i];
            return np.array(words);
        }

        /// <summary>Calls one of Gymnasium's module functions eagerly with JAX arrays of the arguments, and describes what it did.</summary>
        /// <param name="name">The function's name.</param>
        /// <param name="arguments">The arguments.</param>
        /// <returns>The outcome.</returns>
        private static Outcome CallPython(string name, params NDArray[] arguments) => Outcome.CapturePython(() => {
            PyObject[] converted = arguments.Select(Jax).ToArray();
            try {
                return Python.gymnasium.envs.tabular.blackjack.function(name, converted);
            } finally {
                foreach (PyObject value in converted)
                    value.Dispose();
            }
        });

        /// <summary>The env's frame, the array of its <c>rgb_array</c> render.</summary>
        /// <param name="env">The env.</param>
        /// <returns>The frame.</returns>
        /// <exception cref="InvalidCastException">Thrown when the render returned no frame.</exception>
        private static NDArray Frame(BlackJackJaxEnv env) => ((RenderResult.Rgb)env.Render()).Frame;
    }
}
