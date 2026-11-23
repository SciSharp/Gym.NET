#nullable enable
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Gym.Environments.Envs.Classic;
using Gym.Envs;
using Gym.Envs.Registration;
using Gym.Observations;
using Gym.Spaces;
using Gym.Tests.Helpers;
using Gym.Utils;
using Gym.Vector;
using Gym.Wrappers;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp;

namespace Gym.Tests.Envs.Registration {
    /// <summary>
    ///     Pins round 36 (DR-117…DR-120): an <see cref="IEnv"/> is wrapped correctly without its types being known. Every
    ///     <c>Make</c> overload takes a <c>wrappers</c> list of <see cref="WrapperOptions"/> and puts it outside make's own
    ///     layers, each wrapper closed over the types of the env beneath it; <see cref="EnvExtensions.Wrap"/> does the same for
    ///     any env; every generated options record derives from <see cref="EnvOptions"/>, a wrapper's from
    ///     <see cref="WrapperOptions"/> naming its class; and <see cref="WrapperOptions.Of"/> covers any other class.
    /// </summary>
    [TestClass]
    public class MakeWrappersTests {
        /// <summary>CartPole's stack as make builds it, which the wrappers below go around.</summary>
        private const string CartPoleStack = "TimeLimit<OrderEnforcing<PassiveEnvChecker<CartPoleEnv<CartPole-v1>>>>";

        /// <summary>
        ///     The list goes around make's result in order, the first innermost, each wrapper closed over CartPole's own
        ///     <c>NDArray</c> types, and the spec records both with their arguments.
        /// </summary>
        [TestMethod]
        public void Make_WrapsInOrder_ClosedOverTheEnvsTypes() {
            using IEnv env = Make("CartPole-v1", wrappers: [new NormalizeObservationOptions(), new RecordEpisodeStatisticsOptions { BufferLength = 50 }]);
            Assert.AreEqual($"<RecordEpisodeStatistics<NormalizeObservation<{CartPoleStack}>>>", env.ToString());
            Assert.IsInstanceOfType<RecordEpisodeStatistics<NDArray, NDArray>>(env);
            Assert.IsInstanceOfType<NormalizeObservation<NDArray, NDArray>>(((IWrapper)env).Env);

            IReadOnlyList<WrapperSpec> recorded = env.Spec!.AdditionalWrappers;
            CollectionAssert.AreEqual(new[] { "NormalizeObservation", "RecordEpisodeStatistics" }, recorded.Select(w => w.Name).ToArray());
            PyAssert.AreEqual(new Info { ["buffer_length"] = 50, ["stats_key"] = "episode" }, recorded[1].Kwargs);
        }

        /// <summary>
        ///     Blackjack's observations are <c>object?[]</c> tuples, so the cast the typed path needs (<c>Env&lt;NDArray, NDArray&gt;</c>)
        ///     fails; the list closes the wrapper over Blackjack's own types, and the wrapper works: the episode's statistics
        ///     arrive with the step that ends it.
        /// </summary>
        [TestMethod]
        public void Make_ClosesOverATupleObservationEnv() {
            using IEnv env = Make("Blackjack-v1", wrappers: [new RecordEpisodeStatisticsOptions()]);
            Assert.AreEqual(typeof(RecordEpisodeStatistics<object?[], NDArray>), env.GetType());
            env.Reset(seed: 0);
            StepResult<object?> step = env.Step(0);   // stick: the dealer plays and the hand ends
            Assert.IsTrue(step.Terminated);
            Assert.IsTrue(step.Info.ContainsKey("episode"), "RecordEpisodeStatistics adds the episode's statistics when it ends.");
        }

        /// <summary>
        ///     The typed form's types are the outermost wrapper's: <c>TimeAwareObservation</c> without flattening returns
        ///     <c>object?</c> observations, so <c>Make&lt;object?, NDArray&gt;</c> holds, and <c>Make&lt;NDArray, NDArray&gt;</c>
        ///     raises make's own type error once the stack is built.
        /// </summary>
        [TestMethod]
        public void Make_TypedTakesTheOutermostWrappersTypes() {
            using (Env<object?, NDArray> timed = Make<object?, NDArray>("CartPole-v1", wrappers: [new TimeAwareObservationOptions { Flatten = false }]))
                Assert.AreEqual($"<TimeAwareObservation<{CartPoleStack}>>", timed.ToString());

            using (Env<NDArray, NDArray> stats = Make<NDArray, NDArray>("CartPole-v1", wrappers: [new RecordEpisodeStatisticsOptions()]))
                Assert.IsInstanceOfType<RecordEpisodeStatistics<NDArray, NDArray>>(stats);

            Assert.AreEqual("CartPole-v1 makes TimeAwareObservation, an Env<Object, NDArray>, not the Env<NDArray, NDArray> asked for; use the untyped Make or ask for the env's own types",
                Assert.ThrowsExactly<NumSharp.TypeError>(() => Make<NDArray, NDArray>("CartPole-v1", wrappers: [new TimeAwareObservationOptions { Flatten = false }])).Message);
        }

        /// <summary>The spec the stack carries builds the same stack again, the recorded wrappers re-created from their arguments.</summary>
        [TestMethod]
        public void Make_SpecBuildsTheSameStackAgain() {
            using IEnv env = Make("Blackjack-v1", wrappers: [new RecordEpisodeStatisticsOptions { BufferLength = 7 }]);
            using IEnv again = Make(env.Spec!);
            Assert.AreEqual(env.ToString(), again.ToString());
            Assert.AreEqual(env.GetType(), again.GetType());
            Assert.AreEqual(env.Spec, again.Spec);
        }

        /// <summary>
        ///     The list goes outside every layer make adds, <c>RenderCollection</c> included, as wrapping after
        ///     <c>gym.make</c> does in Python; a spec recording that stack builds it again.
        /// </summary>
        [TestMethod]
        public void Make_PutsTheListOutsideMakesOwnLayers() {
            using IEnv env = Make("CartPole-v1", "rgb_array_list", wrappers: [new RecordEpisodeStatisticsOptions()]);
            Assert.AreEqual($"<RecordEpisodeStatistics<RenderCollection<{CartPoleStack}>>>", env.ToString());
            using IEnv again = Make(env.Spec!);
            Assert.AreEqual(env.ToString(), again.ToString());
        }

        /// <summary>Every one of the twelve <c>Make</c> overloads takes the list (DR-119), and each returns its outermost wrapper.</summary>
        [TestMethod]
        public void Make_EveryOverloadTakesTheList() {
            EnvSpec spec = Spec("CartPole-v1");
            var built = new List<IEnv>();
            try {
                built.Add(Make("CartPole-v1", wrappers: [new RecordEpisodeStatisticsOptions()]));
                built.Add(Make(spec, wrappers: [new RecordEpisodeStatisticsOptions()]));
                built.Add(Make("CartPole-v1", RenderMode.RgbArray, wrappers: [new RecordEpisodeStatisticsOptions()]));
                built.Add(Make("CartPole-v1", "rgb_array", wrappers: [new RecordEpisodeStatisticsOptions()]));
                built.Add(Make(spec, RenderMode.RgbArray, wrappers: [new RecordEpisodeStatisticsOptions()]));
                built.Add(Make(spec, "rgb_array", wrappers: [new RecordEpisodeStatisticsOptions()]));
                built.Add(Make<NDArray, NDArray>("CartPole-v1", wrappers: [new RecordEpisodeStatisticsOptions()]));
                built.Add(Make<NDArray, NDArray>(spec, wrappers: [new RecordEpisodeStatisticsOptions()]));
                built.Add(Make<NDArray, NDArray>("CartPole-v1", RenderMode.RgbArray, wrappers: [new RecordEpisodeStatisticsOptions()]));
                built.Add(Make<NDArray, NDArray>("CartPole-v1", "rgb_array", wrappers: [new RecordEpisodeStatisticsOptions()]));
                built.Add(Make<NDArray, NDArray>(spec, RenderMode.RgbArray, wrappers: [new RecordEpisodeStatisticsOptions()]));
                built.Add(Make<NDArray, NDArray>(spec, "rgb_array", wrappers: [new RecordEpisodeStatisticsOptions()]));
                foreach (IEnv env in built)
                    Assert.AreEqual($"<RecordEpisodeStatistics<{CartPoleStack}>>", env.ToString());
                Assert.AreEqual(8, built.Count(env => env.RenderMode == "rgb_array"), "The render-mode overloads passed their mode beside the list.");
            } finally {
                foreach (IEnv env in built)
                    env.Dispose();
            }
        }

        /// <summary>
        ///     A wrapper that refuses the env fails make with its own error, and make disposes what it built first, the
        ///     wrappers already applied included; a <see langword="null"/> element is refused before anything is built.
        /// </summary>
        [TestMethod]
        public void Make_FailingWrapper_DisposesWhatItBuilt() {
            TrackedEnv? built = null;
            Register("test.Tracked-v0", new EnvCreator(_ => built = new TrackedEnv()), disableEnvChecker: true);
            try {
                // RecordVideo refuses an env that renders no images; RecordEpisodeStatistics was already around the env.
                Assert.AreEqual("Render mode is None, which is incompatible with RecordVideo. Initialize your environment with a render_mode that returns an image, such as rgb_array.",
                    Assert.ThrowsExactly<NumSharp.ValueError>(() => Make("test.Tracked-v0",
                        wrappers: [new RecordEpisodeStatisticsOptions(), new RecordVideoOptions { VideoFolder = "never-created" }])).Message);
                Assert.IsNotNull(built);
                Assert.IsTrue(built!.Closed, "make disposed the stack it had built, down to the env.");

                built = null;
                Assert.AreEqual("wrappers",
                    Assert.ThrowsExactly<ArgumentException>(() => Make("test.Tracked-v0", wrappers: [new RecordEpisodeStatisticsOptions(), null!])).ParamName);
                Assert.IsNull(built, "A null element is refused before the env is built.");
            } finally {
                Registry.Remove("test.Tracked-v0");
            }
        }

        /// <summary>Disposing the outermost wrapper make returns disposes the whole stack, the env at its bottom included.</summary>
        [TestMethod]
        public void Make_DisposingTheOutermostDisposesTheStack() {
            TrackedEnv? built = null;
            Register("test.TrackedDispose-v0", new EnvCreator(_ => built = new TrackedEnv()), disableEnvChecker: true);
            try {
                IEnv env = Make("test.TrackedDispose-v0", wrappers: [new RecordEpisodeStatisticsOptions(), new ClipActionOptions()]);
                Assert.IsFalse(built!.Closed);
                env.Dispose();
                Assert.IsTrue(built.Closed);
            } finally {
                Registry.Remove("test.TrackedDispose-v0");
            }
        }

        /// <summary>
        ///     <c>Wrap</c> closes a wrapper over any env's types and chains: an env built with <c>new</c> takes
        ///     <c>RecordEpisodeStatistics&lt;NDArray, NDArray&gt;</c>, and after <c>TimeAwareObservation</c> turns the
        ///     observations into <c>object?</c> the next wrapper closes over that.
        /// </summary>
        [TestMethod]
        public void Wrap_ClosesOverAnyEnvAndChains() {
            using (IEnv built = new CartPoleEnv().Wrap(new RecordEpisodeStatisticsOptions()))
                Assert.AreEqual(typeof(RecordEpisodeStatistics<NDArray, NDArray>), built.GetType());

            using IEnv chained = Make("CartPole-v1").Wrap(new TimeAwareObservationOptions { Flatten = false }).Wrap(new RecordEpisodeStatisticsOptions());
            Assert.AreEqual(typeof(RecordEpisodeStatistics<object, NDArray>), chained.GetType());
            Assert.AreEqual($"<RecordEpisodeStatistics<TimeAwareObservation<{CartPoleStack}>>>", chained.ToString());
            var observation = (Info)chained.Reset(seed: 0).Observation!;
            CollectionAssert.AreEqual(new[] { "obs", "time" }, observation.Keys.ToArray());
            (observation["obs"] as IDisposable)?.Dispose();
            (observation["time"] as IDisposable)?.Dispose();
        }

        /// <summary>
        ///     A generic options record (a transform's function mentions the class's type parameters) closes the rest of its
        ///     class over the env: <c>TransformObservationOptions&lt;NDArray, NDArray&gt;</c> builds a
        ///     <c>TransformObservation&lt;NDArray, NDArray, NDArray&gt;</c> over CartPole, and a function of other types is
        ///     refused with Python's <c>__init__()</c> argument message.
        /// </summary>
        [TestMethod]
        public void Wrap_GenericRecordClosesTheRestOverTheEnv() {
            using (IEnv env = Make("CartPole-v1", wrappers: [new TransformObservationOptions<NDArray, NDArray> { Func = observation => observation, ObservationSpace = null }]))
                Assert.AreEqual(typeof(TransformObservation<NDArray, NDArray, NDArray>), env.GetType());

            using IEnv cartPole = Make("CartPole-v1");
            StringAssert.StartsWith(Assert.ThrowsExactly<NumSharp.TypeError>(() => cartPole.Wrap(
                new TransformObservationOptions<object?[], object?[]> { Func = observation => observation, ObservationSpace = null })).Message,
                "TransformObservation.__init__() argument 'func' must be");
        }

        /// <summary>A wrap that fails leaves the env the caller's, undisposed and usable.</summary>
        [TestMethod]
        public void Wrap_FailureLeavesTheEnvUsable() {
            using IEnv env = Make("CartPole-v1");
            Assert.ThrowsExactly<NumSharp.ValueError>(() => env.Wrap(new RecordVideoOptions { VideoFolder = "never-created" }));
            (env.Reset(seed: 0).Observation as IDisposable)?.Dispose();
            using StepResult<object?> step = env.Step(1);
            Assert.IsFalse(step.Terminated);
        }

        /// <summary>A missing env is Gymnasium's own refusal; a missing wrapper is a .NET argument error.</summary>
        [TestMethod]
        public void Wrap_RefusesNulls() {
            Assert.AreEqual("Expected env to be a `gymnasium.Env` but got <class 'NoneType'>",
                Assert.ThrowsExactly<NumSharp.TypeError>(() => ((IEnv)null!).Wrap(new RecordEpisodeStatisticsOptions())).Message);
            using IEnv env = Make("CartPole-v1");
            Assert.AreEqual("wrapper", Assert.ThrowsExactly<ArgumentNullException>(() => env.Wrap(null!)).ParamName);
        }

        /// <summary>
        ///     <see cref="WrapperOptions.Of"/> wraps with any class by Python names: one without a generated record
        ///     (<c>Autoreset</c>), arguments as an anonymous object, a dictionary or an options record. Its options compare by
        ///     class and Python's equality of the arguments, and print as the call that made them.
        /// </summary>
        [TestMethod]
        public void WrapperOptionsOf_WrapsWithAnyClassByPythonNames() {
            using (IEnv autoreset = Make("CartPole-v1", wrappers: [WrapperOptions.Of(typeof(Autoreset<,>))]))
                Assert.AreEqual(typeof(Autoreset<NDArray, NDArray>), autoreset.GetType());

            WrapperOptions anonymous = WrapperOptions.Of(typeof(TimeAwareObservation<,>), new { flatten = false });
            WrapperOptions dictionary = WrapperOptions.Of(typeof(TimeAwareObservation<,>), new Dictionary<string, object?> { ["flatten"] = false });
            WrapperOptions record = WrapperOptions.Of(typeof(TimeAwareObservation<,>), new TimeAwareObservationOptions { Flatten = false });
            Assert.AreEqual(anonymous, dictionary);
            Assert.AreEqual(anonymous, record);
            Assert.AreEqual(anonymous.GetHashCode(), dictionary.GetHashCode());
            Assert.AreNotEqual(anonymous, WrapperOptions.Of(typeof(TimeAwareObservation<,>), new { flatten = true }));
            Assert.AreEqual("WrapperOptions.Of(TimeAwareObservation, {'flatten': False})", anonymous.ToString());

            using IEnv env = Make("CartPole-v1", wrappers: [anonymous]);
            Assert.AreEqual(typeof(TimeAwareObservation<NDArray, NDArray>), env.GetType());
            Assert.AreEqual(false, env.GetWrapperAttr("flatten"), "The argument reached the constructor by its Python name.");
        }

        /// <summary>
        ///     <see cref="WrapperOptions.Of"/> refuses what can never wrap where the list is written, and a wrap with an
        ///     argument the constructor lacks fails with Python's <c>__init__()</c> message.
        /// </summary>
        [TestMethod]
        public void WrapperOptionsOf_RefusesWhatCannotWrap() {
            Assert.AreEqual("wrapperType", Assert.ThrowsExactly<ArgumentNullException>(() => WrapperOptions.Of(null!)).ParamName);
            StringAssert.EndsWith(Assert.ThrowsExactly<NumSharp.TypeError>(() => WrapperOptions.Of(typeof(string))).Message, "is not an env, so it cannot wrap one");
            Assert.AreEqual("Can't instantiate abstract class ObservationWrapper",
                Assert.ThrowsExactly<NumSharp.TypeError>(() => WrapperOptions.Of(typeof(ObservationWrapper<,,>))).Message);
            Assert.AreEqual("TimeAwareObservation() got multiple values for keyword argument 'env'",
                Assert.ThrowsExactly<NumSharp.TypeError>(() => WrapperOptions.Of(typeof(TimeAwareObservation<,>), new { env = 1 })).Message);

            using IEnv env = Make("CartPole-v1");
            Assert.AreEqual("TimeAwareObservation.__init__() got an unexpected keyword argument 'flaten'",
                Assert.ThrowsExactly<NumSharp.TypeError>(() => env.Wrap(WrapperOptions.Of(typeof(TimeAwareObservation<,>), new { flaten = false }))).Message);
        }

        /// <summary>
        ///     Every generated options record derives from <see cref="EnvOptions"/> (the maintainer's "common base"); a
        ///     wrapper's derives from <see cref="WrapperOptions"/> and names its own class's definition, an env's does not, and
        ///     the class never shows in a record's text.
        /// </summary>
        [TestMethod]
        public void GeneratedOptions_DeriveFromTheCommonBase() {
            Type[] optionsClasses = new[] { typeof(TimeLimit<,>).Assembly, typeof(CartPoleEnv).Assembly }
                .SelectMany(assembly => assembly.GetTypes())
                .Where(type => type.IsDefined(typeof(GymOptionsAttribute), inherit: false))
                .ToArray();
            int wrappers = 0, envs = 0;
            foreach (Type optionsClass in optionsClasses) {
                Type record = RecordOf(optionsClass);
                Assert.IsTrue(typeof(EnvOptions).IsAssignableFrom(record), $"{record.Name} derives from EnvOptions.");
                bool isWrapper = typeof(IWrapper).IsAssignableFrom(optionsClass);
                Assert.AreEqual(isWrapper, typeof(WrapperOptions).IsAssignableFrom(record), $"{record.Name} is a WrapperOptions exactly when {optionsClass.Name} is a wrapper.");
                if (!isWrapper) {
                    envs++;
                    continue;
                }

                wrappers++;
                // A generic record (a transform's delegate mentions the class's type parameters) is closed over object to read it.
                Type closedRecord = record.IsGenericTypeDefinition ? record.MakeGenericType(record.GetGenericArguments().Select(_ => typeof(object)).ToArray()) : record;
                var options = (WrapperOptions)Activator.CreateInstance(closedRecord)!;
                Assert.AreEqual(optionsClass, options.WrapperType, $"{record.Name} names its class's definition.");
                StringAssert.DoesNotMatch(options.ToString(), new System.Text.RegularExpressions.Regex("WrapperType"));
            }

            Assert.AreEqual(32, wrappers, "Gym's 32 wrappers with options records.");
            Assert.AreEqual(40, envs, "Gym.Environments' 40 env classes with options records, CartPoleVectorEnv, the two tabular JAX envs and the four phys2d ones (two vector) included.");
        }

        /// <summary>
        ///     A wrapper class of the caller's own, marked <c>[GymOptions]</c>, gets a <see cref="WrapperOptions"/> record from
        ///     the generator in the caller's project, so it goes in <c>Make</c>'s list as Gym.NET's own do; it records its
        ///     arguments, so the spec builds it again, found by its <c>"Namespace:Class"</c> entry point.
        /// </summary>
        [TestMethod]
        public void Make_TakesTheCallersOwnWrapperRecord() {
            Assert.AreEqual(typeof(ScaleReward<,>), new ScaleRewardOptions().WrapperType);
            using IEnv env = Make("Blackjack-v1", wrappers: [new ScaleRewardOptions { Scale = 10.0 }]);
            Assert.AreEqual(typeof(ScaleReward<object?[], NDArray>), env.GetType());
            using (ResetResult<object?> start = env.Reset(seed: 0))
            using (StepResult<object?> step = env.Step(0))
                Assert.AreEqual(-10.0, step.Reward, "Seed 0's hand loses (-1, as Gymnasium's does), scaled by 10.");

            using IEnv again = Make(env.Spec!);
            Assert.AreEqual(env.ToString(), again.ToString());
            Assert.AreEqual(10.0, again.GetWrapperAttr("scale"));
        }

        /// <summary><c>MakeVec</c> keeps Gymnasium's functions, and a function can call <c>Wrap</c>: no cast, Blackjack's own types.</summary>
        [TestMethod]
        public void MakeVec_FunctionsWrapWithoutACast() {
            using IVectorEnv envs = MakeVec("Blackjack-v1", 2, VectorizeMode.Sync, wrappers: [e => e.Wrap(new RecordEpisodeStatisticsOptions())]);
            foreach (IEnv sub in ((SyncVectorEnv)envs).Envs)
                Assert.AreEqual(typeof(RecordEpisodeStatistics<object?[], NDArray>), sub.GetType());
        }

        /// <summary>The options record generated for <paramref name="optionsClass"/>: its namespace, its name and <c>Options</c>.</summary>
        /// <param name="optionsClass">A class marked <c>[GymOptions]</c>.</param>
        /// <returns>The record, a generic definition when its options mention the class's type parameters.</returns>
        /// <exception cref="AssertFailedException">Thrown when the assembly has no such record.</exception>
        private static Type RecordOf(Type optionsClass) {
            string name = StripArity(optionsClass.Name) + "Options";
            return optionsClass.Assembly.GetTypes().SingleOrDefault(type => type.Namespace == optionsClass.Namespace && StripArity(type.Name) == name)
                   ?? throw new AssertFailedException($"No {name} for {optionsClass.FullName}.");
        }

        /// <summary>A type's name without its generic arity: <c>TimeLimit`2</c> is <c>TimeLimit</c>.</summary>
        /// <param name="name">The metadata name.</param>
        /// <returns>The name.</returns>
        private static string StripArity(string name) {
            int tick = name.IndexOf('`');
            return tick < 0 ? name : name.Substring(0, tick);
        }

        /// <summary>
        ///     An env that records whether it was closed, so a test sees make dispose what it built; boxes for both spaces,
        ///     no render mode (which <c>RecordVideo</c> refuses).
        /// </summary>
        private sealed class TrackedEnv : Env<NDArray, NDArray> {
            /// <summary>Creates the env with one-dimensional boxes.</summary>
            public TrackedEnv() {
                ObservationSpace = new Box(-1, 1, new Shape(1L));
                ActionSpace = new Box(-1, 1, new Shape(1L));
            }

            /// <summary>Whether <see cref="Close"/> ran, which disposing the env or any wrapper around it does.</summary>
            public bool Closed { get; private set; }

            /// <summary>A zero observation.</summary>
            /// <param name="seed">Seeds the generator, as every reset does.</param>
            /// <param name="options">Ignored.</param>
            /// <returns>The observation and an empty info.</returns>
            /// <exception cref="Gym.Exceptions.Error">Thrown for a negative seed.</exception>
            public override ResetResult<NDArray> Reset(BigInteger? seed = null, IReadOnlyDictionary<string, object?>? options = null) {
                SeedNpRandom(seed);
                return new ResetResult<NDArray>(np.zeros(new Shape(1L), np.float32), new Info());
            }

            /// <summary>A zero observation, never ending.</summary>
            /// <param name="action">Ignored.</param>
            /// <returns>The transition.</returns>
            public override StepResult<NDArray> Step(NDArray action) => new(np.zeros(new Shape(1L), np.float32), 0.0, false, false, new Info());

            /// <summary>Records the close.</summary>
            public override void Close() => Closed = true;
        }
    }

    /// <summary>
    ///     A wrapper as a Gym.NET user writes one: <c>partial</c> and marked <c>[GymOptions]</c>, so the generator in this
    ///     project writes <c>ScaleRewardOptions</c>, a <see cref="WrapperOptions"/> naming this class (DR-117). Multiplies every
    ///     reward by <see cref="Scale"/>. At namespace level because the generator writes the record beside the class.
    /// </summary>
    /// <typeparam name="TObs">The env's observation type, passed through.</typeparam>
    /// <typeparam name="TAct">The env's action type, passed through.</typeparam>
    [GymOptions]
    public partial class ScaleReward<TObs, TAct> : RewardWrapper<TObs, TAct>, IRecordConstructorArgs {
        /// <summary>Wraps <paramref name="env"/>, recording the arguments so a spec can build the wrapper again.</summary>
        /// <param name="env">The env whose rewards are scaled.</param>
        /// <param name="scale">The factor every reward is multiplied by.</param>
        /// <exception cref="NumSharp.TypeError">Thrown when <paramref name="env"/> is <see langword="null"/>.</exception>
        public ScaleReward(Env<TObs, TAct> env, double scale = 1.0) : base(env) {
            SavedKwargs = RecordConstructorArgs.Record(new Info { ["scale"] = scale });
            Scale = scale;
        }

        /// <summary>The factor (Python's <c>scale</c> attribute), as the constructor was given it.</summary>
        public double Scale { get; }

        /// <summary>The recorded arguments (<c>_saved_kwargs</c>), which the spec's <c>WrapperSpec</c> keeps.</summary>
        [PyName("_saved_kwargs")]
        public Info SavedKwargs { get; }

        /// <summary>The env's reward times <see cref="Scale"/>.</summary>
        /// <param name="reward">The env's reward.</param>
        /// <returns>The scaled reward.</returns>
        public override double Reward(double reward) => reward * Scale;
    }
}
