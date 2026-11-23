using Gym.Envs;
using Gym.Tests.Parity.Interop;
using Gym.Tests.Parity.Oracle;
using Gym.Tests.Parity.Pair;
using Gym.Tests.Parity.Session;
using Gym.Wrappers;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using Python.Runtime;

namespace Gym.Tests.Parity.Tests.Wrappers {
    /// <summary>
    ///     Round 36 (DR-117…DR-119) against Gymnasium, live: the stack <c>Gymnasium.Make(id, wrappers: [...])</c> builds is
    ///     the stack Python builds by wrapping <c>gymnasium.make(id)</c> by hand. Each wrapper of the list is closed over the
    ///     types of the env beneath it, CartPole's arrays and Blackjack's tuples alike, and goes outside make's own layers, so
    ///     the stack prints as Python's and steps as Python's, byte for byte.
    /// </summary>
    /// <remarks>
    ///     The wrappers' own arithmetic has its cells elsewhere (<see cref="StatefulWrappersLiveParityTests"/>,
    ///     <see cref="StatefulObservationLiveParityTests"/>); these pin the composition the list makes, which a wrapper
    ///     applied in the wrong order, closed over the wrong types or put inside make's layers would break. Reference:
    ///     <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/registration.py#L640">gymnasium/envs/registration.py</see>.
    /// </remarks>
    [TestClass]
    public sealed class MakeWrappersLiveParityTests : ParityTestBase {
        /// <summary>
        ///     CartPole's arrays: <c>TimeAwareObservation(NormalizeObservation(make("CartPole-v1")), flatten=False)</c> against
        ///     <c>Make("CartPole-v1", wrappers: [new NormalizeObservationOptions(), new TimeAwareObservationOptions { Flatten =
        ///     false }])</c>: the stack's <c>str</c>, then 300 seeded sampled steps across episodes (the float32 statistics, the
        ///     <c>{"obs", "time"}</c> dict, the truncation's time).
        /// </summary>
        [TestMethod]
        public void Make_CartPoleList_MatchesWrappingGymnasiumsMake() {
            using var pair = new GymPair(PyGymEnv.Wrap("TimeAwareObservation(NormalizeObservation(make('CartPole-v1')), flatten=False)", () => {
                using PyObject made = Python.gymnasium.make("CartPole-v1");
                using PyObject normalized = Python.gymnasium.wrappers.NormalizeObservation(made);
                return Python.gymnasium.wrappers.TimeAwareObservation(normalized, flatten: false);
            }), new GymNetEnv(Gymnasium.Make("CartPole-v1", wrappers: [new NormalizeObservationOptions(), new TimeAwareObservationOptions { Flatten = false }])));
            AssertSameStack(pair, "CartPole-v1");
            WrapperParity.RunEpisodes(pair, 300, TestContext);
        }

        /// <summary>
        ///     Blackjack's tuples, which the typed path's <c>Env&lt;NDArray, NDArray&gt;</c> cast refuses:
        ///     <c>FrameStackObservation(DelayObservation(make("Blackjack-v1"), 1), 2)</c> against
        ///     <c>Make("Blackjack-v1", wrappers: [new DelayObservationOptions { Delay = 1 }, new FrameStackObservationOptions {
        ///     StackSize = 2 }])</c>, both closed over <c>object?[]</c>: the stack's <c>str</c>, then 150 seeded sampled steps
        ///     across games (the delayed tuple of zeros, the stacked tuple of arrays).
        /// </summary>
        [TestMethod]
        public void Make_BlackjackList_MatchesWrappingGymnasiumsMake() {
            using var pair = new GymPair(PyGymEnv.Wrap("FrameStackObservation(DelayObservation(make('Blackjack-v1'), 1), 2)", () => {
                using PyObject made = Python.gymnasium.make("Blackjack-v1");
                using PyObject delayed = Python.gymnasium.wrappers.DelayObservation(made, 1L);
                return Python.gymnasium.wrappers.FrameStackObservation(delayed, 2L);
            }), new GymNetEnv(Gymnasium.Make("Blackjack-v1", wrappers: [new DelayObservationOptions { Delay = 1 }, new FrameStackObservationOptions { StackSize = 2 }])));
            Assert.AreEqual(typeof(FrameStackObservation<object?[], NumSharp.NDArray>), ((GymNetEnv)pair.DotNet).Env.GetType(), "Closed over Blackjack's own types.");
            AssertSameStack(pair, "Blackjack-v1");
            WrapperParity.RunEpisodes(pair, 150, TestContext);
        }

        /// <summary>The stack's text on both sides: Python's <c>str(env)</c> against the Gym.NET stack's <c>ToString()</c>.</summary>
        /// <param name="pair">The pair, both stacks built.</param>
        /// <param name="id">The env id, for the label.</param>
        /// <exception cref="ParityException">Thrown when the texts differ.</exception>
        private static void AssertSameStack(GymPair pair, string id) {
            IEnv dotnet = ((GymNetEnv)pair.DotNet).Env;
            ByteContract.AssertSame($"str({id} with the wrappers list)", Outcome.CapturePython(() => Python.builtins.str(pair.Python.Stepped)),
                Outcome.Returned(ValueFacts.FromText(dotnet.ToString()!)));
        }
    }
}
