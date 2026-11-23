#nullable enable
using System;
using System.Linq;
using System.Numerics;
using Gym.Environments.Envs.Tabular;
using Gym.Envs;
using Gym.Exceptions;
using Gym.Observations;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp;

namespace Gym.Tests.Envs.Tabular {
    /// <summary>
    ///     The tabular JAX envs without Python (DR-121…DR-123): the inlined threefry hash against Random123's known answers,
    ///     JAX 0.12.1's keys and draws as Gymnasium printed them, and the two envs' resets, steps, odd actions, errors, frames,
    ///     registration and disposal. The live parity suite holds them to Gymnasium call by call; these pin the facts it found.
    /// </summary>
    [TestClass]
    public class TabularJaxEnvTests {
        /// <summary>
        ///     Threefry-2x32 with 20 rounds against Random123's known-answer vectors, the ones JAX's own tests use: zeros, all
        ///     ones, and the digits of pi.
        /// </summary>
        [TestMethod]
        public void Threefry2x32_MatchesRandom123sKnownAnswers() {
            Assert.AreEqual((0x6b200159u, 0x99ba4efeu), JaxRandom.Threefry2x32(0, 0, 0, 0));
            Assert.AreEqual((0x1cb996fcu, 0xbb002be7u), JaxRandom.Threefry2x32(uint.MaxValue, uint.MaxValue, uint.MaxValue, uint.MaxValue));
            Assert.AreEqual((0xc4923a9cu, 0x483df7a0u), JaxRandom.Threefry2x32(0x13198a2e, 0x03707344, 0x243f6a88, 0x85a308d3));
        }

        /// <summary>
        ///     <c>PRNGKey</c> takes a Python int through int64 and int32: <c>[0, seed]</c> below 2^31, the low word above, and
        ///     NumPy's <c>OverflowError</c> past int64; <c>split</c> and <c>randint</c> give what JAX 0.12.1 gave (the reset's key
        ///     after <c>reset(seed=0)</c>, and Blackjack's first cards).
        /// </summary>
        [TestMethod]
        public void PrngKeySplitAndRandint_AreJax0121s() {
            Assert.AreEqual((0u, 42u), JaxRandom.PrngKey(42));
            Assert.AreEqual((0u, 5u), JaxRandom.PrngKey(4294967301L));
            Assert.AreEqual((0u, uint.MaxValue), JaxRandom.PrngKey(long.MaxValue));
            Assert.AreEqual((0u, 0x80000000u), JaxRandom.PrngKey(2147483648L));
            var overflow = Assert.ThrowsExactly<OverflowError>(() => JaxRandom.PrngKey(BigInteger.Pow(2, 63)));
            Assert.AreEqual("int too big to convert", overflow.Message);
            Assert.AreEqual((928981903u, 3453687069u), JaxRandom.Split(JaxRandom.PrngKey(0))[1]);
            // Each key of a split is the hash of the counter (0, i): splitting into more keys extends, never reorders.
            CollectionAssert.AreEqual(JaxRandom.Split(JaxRandom.PrngKey(9), 2), JaxRandom.Split(JaxRandom.PrngKey(9), 5).Take(2).ToArray());
            Assert.IsTrue(JaxRandom.RandInt(JaxRandom.PrngKey(1), 50, 0, 13).All(v => v is >= 0 and < 13));
            CollectionAssert.AreEqual(new[] { 7, 7, 7 }, JaxRandom.RandInt(JaxRandom.PrngKey(1), 3, 7, 7), "maxval <= minval always gives minval");
        }

        /// <summary>
        ///     CliffWalking (JAX): <c>reset(seed=0)</c> gives <c>[36]</c> and Gymnasium's key; a step right falls (-100.0, back
        ///     at the start), a step up moves (-1.0); a 0-d action raises JAX's <c>IndexError</c> after the key was split, an
        ///     action of two elements the reshape's <c>TypeError</c>.
        /// </summary>
        [TestMethod]
        public void CliffWalking_ResetAndSteps_AreGymnasiums() {
            using var env = new CliffWalkingJaxEnv();
            using (ResetResult<NDArray> reset = env.Reset(0)) {
                CollectionAssert.AreEqual(new[] { 36 }, reset.Observation.ToArray<int>());
                Assert.AreEqual(0, reset.Info.Count);
            }

            using (NDArray key = env.Rng)
                CollectionAssert.AreEqual(new[] { 928981903u, 3453687069u }, key.ToArray<uint>());
            using (NDArray right = np.array(new[] { 1 }))
            using (StepResult<NDArray> step = env.Step(right)) {
                CollectionAssert.AreEqual(new[] { 36 }, step.Observation.ToArray<int>());
                Assert.AreEqual(-100.0, step.Reward);
                Assert.IsFalse(step.Terminated);
                Assert.IsTrue(env.State!.Fallen.ToArray<bool>()[0]);
            }

            using (NDArray up = np.array(new long[] { 0 }))
            using (StepResult<NDArray> step = env.Step(up)) {
                CollectionAssert.AreEqual(new[] { 24 }, step.Observation.ToArray<int>());
                Assert.AreEqual(-1.0, step.Reward);
                Assert.AreEqual(NPTypeCode.Int32, env.State!.LastAction.typecode, "an int64 action arrives as jit's int32");
            }

            uint[] before;
            using (NDArray key = env.Rng)
                before = key.ToArray<uint>();
            using (NDArray scalar = NDArray.Scalar(1)) {
                var error = Assert.ThrowsExactly<IndexError>(() => env.Step(scalar));
                Assert.AreEqual("Too many indices: array is 0-dimensional, but 1 were indexed", error.Message);
            }

            using (NDArray key = env.Rng)
                CollectionAssert.AreNotEqual(before, key.ToArray<uint>(), "the key is split before the action fails");
            using (NDArray two = np.array(new[] { 1, 2 })) {
                var error = Assert.ThrowsExactly<TypeError>(() => env.Step(two));
                Assert.AreEqual("cannot reshape array of shape (2, 2) (size 4) into shape (2,) (size 2)", error.Message);
            }
        }

        /// <summary>
        ///     Blackjack (JAX): <c>reset(seed=0)</c> deals the player 5 and 6, the dealer 3 and 10; <c>reset(seed=3)</c> then a stick
        ///     draws the dealer a 3 (a push at 18); JAX's arithmetic for odd actions on a busting hit (a uint32 1 pays 2^32, int8 -128
        ///     wraps and never ends) and on a hit that does not bust (a NaN leaves <c>done</c> at 0).
        /// </summary>
        [TestMethod]
        public void Blackjack_DealsAndOddActions_AreGymnasiums() {
            using var env = new BlackJackJaxEnv();
            using (ResetResult<NDArray> reset = env.Reset(0))
                CollectionAssert.AreEqual(new[] { 11, 3, 0 }, reset.Observation.ToArray<int>());
            CollectionAssert.AreEqual(new float[] { 5, 6, 0 }, env.State!.PlayerHand.ToArray<float>().Take(3).ToArray());
            CollectionAssert.AreEqual(new float[] { 3, 10, 0 }, env.State.DealerHand.ToArray<float>().Take(3).ToArray());

            ((IDisposable)env.Reset(3).Observation).Dispose();
            using (NDArray stick = NDArray.Scalar(0L))
            using (StepResult<NDArray> step = env.Step(stick)) {
                CollectionAssert.AreEqual(new[] { 18, 10, 1 }, step.Observation.ToArray<int>());
                Assert.AreEqual(0.0, step.Reward);
                Assert.IsTrue(step.Terminated);
            }

            AssertHit(env, new float[] { 10, 10 }, NDArray.Scalar(1u), 4294967296.0, true);
            AssertHit(env, new float[] { 10, 10 }, NDArray.Scalar((sbyte)-128), -128.0, false);
            AssertHit(env, new float[] { 10, 10 }, NDArray.Scalar((ushort)3), 65533.0, true);
            AssertHit(env, new float[] { 2, 3 }, NDArray.Scalar(float.NaN), double.NaN, false);
            Assert.AreEqual(0f, env.State!.Done.GetAtIndex<float>(0), "XLA's select: a NaN that does not bust leaves done at 0");
        }

        /// <summary>
        ///     Through the untyped step a .NET integer is a Python int: beyond int32 it raises jit's <c>OverflowError</c>, after the
        ///     key was split and the state was read; <c>null</c> is <c>None</c>, refused by <c>lax.cond</c>.
        /// </summary>
        [TestMethod]
        public void UntypedStep_TakesPythonScalars() {
            using var env = new BlackJackJaxEnv();
            IEnv untyped = env;
            ((IDisposable)env.Reset(11).Observation).Dispose();
            var overflow = Assert.ThrowsExactly<OverflowError>(() => untyped.Step(2147483648L));
            Assert.AreEqual("An overflow was encountered while parsing an argument to a jitted computation, whose argument path is action. Got <class 'int'> with value 2147483648", overflow.Message);
            var none = Assert.ThrowsExactly<TypeError>(() => untyped.Step(null));
            Assert.AreEqual("cond predicate is None", none.Message);
            using StepResult<object?> hit = untyped.Step(1L);
            ((IDisposable)hit.Observation!).Dispose();
        }

        /// <summary>
        ///     Both envs render <c>rgb_array</c> only: the frames have Gymnasium's sizes, any other mode raises
        ///     <c>NotImplementedError</c>, a render before the first reset Python's <c>AttributeError</c>, one after <c>Close</c>
        ///     the unpacking <c>TypeError</c>.
        /// </summary>
        [TestMethod]
        public void Rendering_IsRgbArrayOnly() {
            using (var cliff = new CliffWalkingJaxEnv(RenderMode.RgbArray)) {
                var before = Assert.ThrowsExactly<AttributeError>(() => cliff.Render());
                Assert.AreEqual("'CliffWalkingJaxEnv' object has no attribute 'state'", before.Message);
                ((IDisposable)cliff.Reset(0).Observation).Dispose();
                using (NDArray frame = ((RenderResult.Rgb)cliff.Render()).Frame)
                    CollectionAssert.AreEqual(new long[] { 256, 768, 3 }, frame.shape);
                cliff.Close();
                Assert.AreEqual("cannot unpack non-iterable NoneType object", Assert.ThrowsExactly<TypeError>(() => cliff.Render()).Message);
            }

            using (var blackjack = new BlackJackJaxEnv(RenderMode.RgbArray)) {
                ((IDisposable)blackjack.Reset(0).Observation).Dispose();
                using NDArray frame = ((RenderResult.Rgb)blackjack.Render()).Frame;
                CollectionAssert.AreEqual(new long[] { 376, 384, 3 }, frame.shape);
                Assert.AreEqual(("Q", "S"), (blackjack.RenderState!.Value.DealerTopCardValueStr, blackjack.RenderState.Value.DealerTopCardSuit));
            }

            using var none = new BlackJackJaxEnv();
            ((IDisposable)none.Reset(0).Observation).Dispose();
            Assert.AreEqual("", Assert.ThrowsExactly<NotImplementedError>(() => none.Render()).Message);
        }

        /// <summary>
        ///     The ids register as Gymnasium's do: <c>make</c> builds <c>OrderEnforcing</c> alone (no time limit, the passive
        ///     checker disabled), the metadata says <c>jax</c>, and <c>options</c> reach the functional env.
        /// </summary>
        [TestMethod]
        public void Registration_IsGymnasiums() {
            using (IEnv cliff = Make(global::Gym.Gymnasium.Envs.TabularCliffWalkingV0)) {
                Assert.AreEqual("<OrderEnforcing<CliffWalkingJaxEnv<tabular/CliffWalking-v0>>>", cliff.ToString());
                Assert.IsTrue(cliff.Spec!.DisableEnvChecker);
                Assert.IsNull(cliff.Spec.MaxEpisodeSteps);
                Assert.AreEqual(true, cliff.Metadata["jax"]);
            }

            using IEnv blackjack = Make(global::Gym.Gymnasium.Envs.TabularBlackjackV0, new { options = new System.Collections.Generic.Dictionary<string, object?> { ["natural"] = true } });
            Assert.AreEqual("<OrderEnforcing<BlackJackJaxEnv<tabular/Blackjack-v0>>>", blackjack.ToString());
            var unwrapped = (BlackJackJaxEnv)blackjack.Unwrapped;
            Assert.AreEqual(true, global::Gym.Utils.PyAttributes.GetAttr(unwrapped.FuncEnv, "natural"));
            Assert.AreEqual("BlackJackParams(natural=False, sutton_and_barto=True)", unwrapped.FuncEnv.DefaultParams!.ToString());
        }

        /// <summary>Disposing an env twice is harmless, as closing twice is.</summary>
        [TestMethod]
        public void Dispose_IsIdempotent() {
            var env = new CliffWalkingJaxEnv(RenderMode.RgbArray);
            ((IDisposable)env.Reset(1).Observation).Dispose();
            env.Dispose();
            env.Dispose();
        }

        /// <summary>
        ///     Every reset and step replaces the key, and the env releases the key it replaced, so a long run leaves none to the
        ///     finalizer; the copies <c>Rng</c> hands out stay the caller's, and an assigned key is copied, so the caller's array
        ///     outlives the env's next split. The key is private, so it is read through reflection.
        /// </summary>
        [TestMethod]
        public void ReplacedKeys_AreReleased_CopiesStayTheCallers() {
            using (var env = new CliffWalkingJaxEnv()) {
                using NDArray copy = env.Rng;
                using NDArray action = np.array(new[] { 1 });
                AssertKeysReleased(env, copy, () => ((IDisposable)env.Reset(3).Observation).Dispose(), () => env.Step(action).Dispose());
                env.Rng = copy;
                Assert.IsFalse(copy.IsDisposed, "an assigned key is copied, so the caller's array stays");
                ((IDisposable)env.Reset().Observation).Dispose();
                Assert.IsFalse(copy.IsDisposed, "the split after the assignment releases the env's copy, not the caller's");
            }

            using (var env = new BlackJackJaxEnv()) {
                using NDArray copy = env.Rng;
                using NDArray stick = NDArray.Scalar(0L);
                AssertKeysReleased(env, copy, () => ((IDisposable)env.Reset(3).Observation).Dispose(), () => env.Step(stick).Dispose());
            }
        }

        /// <summary>Checks that a reset and then a step each release the key they replace, and leave the caller's copy alone.</summary>
        /// <param name="env">The env, freshly built.</param>
        /// <param name="copy">A key the caller read through <c>Rng</c>.</param>
        /// <param name="reset">A seeded reset of <paramref name="env"/>, its result released.</param>
        /// <param name="step">A step of <paramref name="env"/>, its result released.</param>
        /// <exception cref="AssertFailedException">Thrown when a replaced key is still alive, the current one is released, or the copy was.</exception>
        private static void AssertKeysReleased(object env, NDArray copy, Action reset, Action step) {
            // Held as object: the env owns these arrays, the test only looks at them.
            object built = KeyOf(env);
            reset();
            object afterReset = KeyOf(env);
            Assert.IsTrue(((NDArray)built).IsDisposed, "the seeded reset released the key the env was built with");
            Assert.IsFalse(((NDArray)afterReset).IsDisposed, "the key the reset left is alive");
            step();
            Assert.IsTrue(((NDArray)afterReset).IsDisposed, "the step released the reset's key");
            Assert.IsFalse(((NDArray)KeyOf(env)).IsDisposed, "the key the step left is alive");
            Assert.IsFalse(copy.IsDisposed, "a copy read through Rng stays the caller's");
        }

        /// <summary>The env's own key, its private <c>_rng</c> field, which the env never hands out.</summary>
        /// <param name="env">A tabular JAX env.</param>
        /// <returns>The key array, still the env's.</returns>
        private static object KeyOf(object env) =>
            env.GetType().GetField("_rng", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(env)!;

        /// <summary>Injects hands of 21 slots into a reset env and hits with an action, checking the reward and the flag.</summary>
        /// <param name="env">The env.</param>
        /// <param name="player">The player's cards (the dealer holds 10 and 7).</param>
        /// <param name="action">The action, released here.</param>
        /// <param name="reward">The reward Gymnasium paid.</param>
        /// <param name="terminated">Whether the game ended.</param>
        private static void AssertHit(BlackJackJaxEnv env, float[] player, NDArray action, double reward, bool terminated) {
            ((IDisposable)env.Reset(1).Observation).Dispose();
            var hand = new float[21];
            player.CopyTo(hand, 0);
            var dealer = new float[21];
            dealer[0] = 10;
            dealer[1] = 7;
            env.State = new BlackjackState(np.array(dealer), np.array(hand), NDArray.Scalar(2), NDArray.Scalar(player.Length), NDArray.Scalar(0));
            using (action)
            using (StepResult<NDArray> step = env.Step(action)) {
                Assert.AreEqual(reward, step.Reward, $"the reward of a hit with {action.typecode}");
                Assert.AreEqual(terminated, step.Terminated, $"the flag of a hit with {action.typecode}");
            }
        }
    }
}
