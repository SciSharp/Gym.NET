#nullable enable
using System;
using System.Collections.Generic;
using System.Numerics;
using Gym.Envs;
using Gym.Exceptions;
using Gym.Observations;
using Gym.Rendering;
using Gym.Spaces;
using Gym.Utils;
using NumSharp;

namespace Gym.Environments.Envs.Tabular {
    /// <summary>
    ///     tabular/Blackjack-v0: Gymnasium's JAX Blackjack (<c>BlackJackJaxEnv</c>), an infinite deck dealt with JAX's threefry
    ///     keys. Byte for byte what Gymnasium's env returns on JAX 0.12.1: every card, observation, reward and flag, the key
    ///     after every call and the frames (DR-121).
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     The env is <see cref="BlackjackFunctional"/> driven by Gymnasium's <c>FunctionalJaxEnv</c>, whose lines are inlined
    ///     here: a key from an entropy-drawn uint32 when built, from the seed at a seeded reset (<c>PRNGKey</c>: Python's int
    ///     through int64 and int32, so seeds from 2^63 raise <c>OverflowError</c>), split before every reset and step even when
    ///     the step then fails; a reset deals the player's two cards then the dealer's two with the first half of the split,
    ///     a hit or the dealer's play draws with the step's; <c>float(reward)</c>, <c>bool(terminal)</c>, <c>truncated</c>
    ///     always <see langword="false"/>, an empty info.
    ///     </para>
    ///     <para>
    ///     Observations are new int32 <c>(3,)</c> arrays <c>[player sum, dealer's face-up card, usable ace]</c> (Gymnasium's
    ///     <c>Box([1, 1, 0], [32, 11, 1], (3,), int32)</c>). The action is a 0-d number, <c>Discrete(2)</c>'s 0 (stick) or 1
    ///     (hit), and is not checked (DR-123): any non-zero value hits, and the flags and the reward follow JAX's arithmetic in
    ///     its dtype; through the untyped step a .NET number is a Python scalar. Nothing stops a step after the game ended. The
    ///     reward always plays Sutton and Barto's rules, Gymnasium's default params, whatever <c>options</c> hold.
    ///     </para>
    ///     <para>
    ///     Only <c>rgb_array</c> renders (Gymnasium's pixel-art table, the face-up ten always shown as the queen of spades the
    ///     render state drew from <c>seeding.np_random(0)</c>); any other mode's <c>render()</c> raises
    ///     <c>NotImplementedError</c>, and <c>make</c> gives <c>human</c> through <c>HumanRendering</c>. Not thread-safe.
    ///     </para>
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L440">gymnasium/envs/tabular/blackjack.py</see>, <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/functional_jax_env.py#L21">gymnasium/envs/functional_jax_env.py</see>.</para>
    /// </remarks>
    [GymOptions]
    public partial class BlackJackJaxEnv : Env<NDArray, NDArray> {
        /// <summary>The key, JAX's legacy uint32 <c>(2,)</c> array, or whatever was assigned (checked at the next split); owned and detached.</summary>
        private NDArray _rng;

        /// <summary>The state, <see langword="null"/> before the first reset (Python has no <c>state</c> attribute yet).</summary>
        private BlackjackState? _state;

        /// <summary>
        ///     The placeholder the untyped step handed over for an action jit cannot parse, and the error parsing it raises; the
        ///     placeholder is the untyped step's, which releases it after the step.
        /// </summary>
        [NDBorrowed]
        private (NDArray Placeholder, Exception Error)? _deferred;

        /// <summary>
        ///     Builds the env: the functional env from <paramref name="options"/>, jitted (the identity, DR-121), its spaces, the
        ///     render state when rendering <c>rgb_array</c>, and a key from a fresh entropy-seeded generator's uint32.
        /// </summary>
        /// <param name="renderMode">Gymnasium's <c>render_mode</c>: <see langword="null"/> or <c>"rgb_array"</c>; another mode is kept but its <c>render()</c> raises <c>NotImplementedError</c>.</param>
        /// <param name="options">
        ///     The functional env's <c>options</c> (Gymnasium's <c>**kwargs</c>, which reach only <c>FuncEnv.__init__(options)</c>):
        ///     attributes by Python name, spaces and functions included; <c>{"natural": True}</c> sets an attribute nothing reads.
        ///     <see langword="null"/> for none.
        /// </param>
        /// <exception cref="AttributeError">Thrown when an option names a read-only attribute.</exception>
        /// <exception cref="TypeError">Thrown when an option's value does not fit its attribute, or a space set by one holds other elements than arrays.</exception>
        public BlackJackJaxEnv(string? renderMode = null, IReadOnlyDictionary<string, object?>? options = null) {
            var funcEnv = new BlackjackFunctional(options);
            funcEnv.Transform(JaxJit.Instance);
            FuncEnv = funcEnv;
            // self.observation_space = func_env.observation_space: the functional env's own space objects.
            if (funcEnv.ObservationSpace is not null)
                ((IEnv)this).ObservationSpace = funcEnv.ObservationSpace;
            if (funcEnv.ActionSpace is not null)
                ((IEnv)this).ActionSpace = funcEnv.ActionSpace;
            Metadata = ClassMetadata;
            RenderMode = renderMode;
            RenderState = renderMode == "rgb_array" ? funcEnv.RenderInit() : null;

            // np_random, _ = seeding.np_random(); seed = np_random.integers(0, 2**32 - 1, dtype="uint32")
            (Generator generator, _) = Seeding.NpRandom();
            using NDArray drawn = generator.integers(0, 4294967295L, dtype: np.uint32);
            _rng = Detached(JaxRandom.ToArray(JaxRandom.PrngKey(drawn.GetAtIndex<uint>(0))));
        }

        /// <summary>
        ///     Builds the env with the render mode given as the <see cref="Gym.Envs.RenderMode"/> enum (DR-84, DR-93), as
        ///     <see cref="BlackJackJaxEnv(string, IReadOnlyDictionary{string, object})"/> builds it from the mode's string.
        /// </summary>
        /// <remarks>
        ///     The mode is required and comes first, so <c>new BlackJackJaxEnv()</c> keeps meaning the other constructor, without a
        ///     mode. Every other parameter means what it means there.
        /// </remarks>
        /// <param name="renderMode">The render mode; it behaves exactly as its Gymnasium string does in the other constructor.</param>
        /// <param name="options">The functional env's options, by Python name; <see langword="null"/> for none.</param>
        /// <exception cref="ArgumentOutOfRangeException">Thrown for a value <see cref="Gym.Envs.RenderMode"/> does not declare.</exception>
        /// <exception cref="AttributeError">Thrown when an option names a read-only attribute.</exception>
        /// <exception cref="TypeError">Thrown when an option's value does not fit its attribute.</exception>
        public BlackJackJaxEnv(RenderMode renderMode, IReadOnlyDictionary<string, object?>? options = null)
            : this(RenderModes.Name(renderMode), options) { }

        /// <summary>
        ///     Gymnasium's class attribute <c>metadata</c>: <c>{"render_modes": ["rgb_array"], "render_fps": 50, "jax": True}</c>
        ///     (<c>jax</c> tells downstream code the env returns JAX arrays; here they are NumSharp arrays of the same bytes).
        /// </summary>
        /// <remarks>A new dict on every read, so editing one env's metadata never reaches another.</remarks>
        public static new Metadata ClassMetadata => new() {
            [Metadata.RenderModesKey] = new List<string> { "rgb_array" },
            [Metadata.RenderFpsKey] = 50L,
            ["jax"] = true,
        };

        /// <summary>
        ///     Gymnasium's <c>func_env</c>: the functional env the env drives. Its spaces are the env's own (the same objects),
        ///     which the env releases when disposed.
        /// </summary>
        [NDBorrowed]
        public BlackjackFunctional FuncEnv { get; }

        /// <summary>
        ///     Gymnasium's <c>rng</c>: the key the next reset or step splits, JAX's legacy uint32 <c>(2,)</c> array. Each read
        ///     returns a new array the caller owns; an assignment is copied and, like Python's, checked only at the next split.
        /// </summary>
        /// <exception cref="ArgumentNullException">Thrown when assigning <see langword="null"/>.</exception>
        public NDArray Rng {
            get => _rng.copy();
            set {
                if (value is null)
                    throw new ArgumentNullException(nameof(value));
                ReplaceKey(value.copy());
            }
        }

        /// <summary>
        ///     Gymnasium's <c>state</c>: the hands, their counts and <c>done</c>; <see langword="null"/> before the first reset (where
        ///     Python has no such attribute). The env keeps its arrays and replaces the whole state on every step, so a state read
        ///     earlier keeps its values; assigning one injects it.
        /// </summary>
        public BlackjackState? State {
            get => _state;
            set => _state = Keep(value);
        }

        /// <summary>
        ///     Gymnasium's <c>render_state</c> in <c>rgb_array</c> mode: the surface, the face a ten shows and the suit (Q and S);
        ///     <see langword="null"/> otherwise and after <see cref="Close"/>.
        /// </summary>
        public (Surface Screen, string DealerTopCardValueStr, string DealerTopCardSuit)? RenderState { get; set; }

        /// <summary>
        ///     Deals a game: reseeds the generator when a seed is given and makes the key <c>PRNGKey(seed)</c>, splits the key,
        ///     and deals the player's two cards and the dealer's two with the first half.
        /// </summary>
        /// <param name="seed">The seed, or <see langword="null"/> to go on from the current key.</param>
        /// <param name="options">Ignored, as in Gymnasium.</param>
        /// <returns>The observation (a new int32 <c>(3,)</c> array) and an empty info.</returns>
        /// <exception cref="Error">Thrown for a negative seed, with Gymnasium's message, before the key changes.</exception>
        /// <exception cref="OverflowError">Thrown for a seed from 2^63 (<c>int too big to convert</c>), after the generator was reseeded.</exception>
        /// <exception cref="TypeError">Thrown when an assigned key is not a valid key, with JAX's text.</exception>
        /// <exception cref="ValueError">Thrown when an assigned key is a batch of keys.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/functional_jax_env.py#L59">gymnasium/envs/functional_jax_env.py</see>.</remarks>
        public override ResetResult<NDArray> Reset(BigInteger? seed = null, IReadOnlyDictionary<string, object?>? options = null) {
            SeedNpRandom(seed);
            if (seed is not null)
                SetKey(JaxRandom.PrngKey(seed.Value));

            // rng, self.rng = jrng.split(self.rng)
            (uint, uint)[] keys = JaxRandom.Split(JaxRandom.KeyData(_rng));
            SetKey(keys[1]);
            using NDArray rng = JaxRandom.ToArray(keys[0]);
            BlackjackState state = FuncEnv.Initial(rng);
            State = state;
            NDArray observation = FuncEnv.Observation(state, rng);
            return new ResetResult<NDArray>(observation, FuncEnv.StateInfo(state));
        }

        /// <summary>
        ///     Plays the action: splits the key, then the functional env's transition (a hit draws for the player, a stick plays
        ///     the dealer's hand out), observation, reward and terminal flag, in Gymnasium's order.
        /// </summary>
        /// <param name="action">A 0-d number: 0 sticks, anything else hits (DR-123); <see langword="null"/> is <c>None</c>.</param>
        /// <returns>The observation (a new int32 <c>(3,)</c> array), the reward, whether the game ended, <c>truncated=False</c>, and an empty info.</returns>
        /// <exception cref="AttributeError">Thrown before the first reset (<c>'BlackJackJaxEnv' object has no attribute 'state'</c>), after the key was split.</exception>
        /// <exception cref="TypeError">
        ///     Thrown, with JAX's texts, for <c>None</c> (<c>cond predicate is None</c>), an action of one or more dimensions, a
        ///     complex one, and a value JAX cannot read as an array.
        /// </exception>
        /// <exception cref="OverflowError">Thrown through the untyped step for an integer outside int32, jit's message.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/functional_jax_env.py#L73">gymnasium/envs/functional_jax_env.py</see>.</remarks>
        public override StepResult<NDArray> Step(NDArray action) {
            // rng, self.rng = jrng.split(self.rng): first, so a step that then fails has still moved the key.
            (uint, uint)[] keys = JaxRandom.Split(JaxRandom.KeyData(_rng));
            SetKey(keys[1]);
            using NDArray rng = JaxRandom.ToArray(keys[0]);
            BlackjackState state = _state ?? throw new AttributeError("'BlackJackJaxEnv' object has no attribute 'state'");
            // jit parses the action when the transition is called: an error the untyped step deferred surfaces here.
            if (_deferred is { } deferred && ReferenceEquals(deferred.Placeholder, action)) {
                _deferred = null;
                throw deferred.Error;
            }

            BlackjackState next = FuncEnv.Transition(state, action, rng);
            NDArray observation = FuncEnv.Observation(next, rng);
            try {
                using NDArray reward = FuncEnv.Reward(state, action, next, rng);
                using NDArray terminated = FuncEnv.Terminal(next, rng);
                Info info = FuncEnv.TransitionInfo(state, action, next);
                State = next;
                // float(reward) and bool(terminated) are taken when the result is built, after self.state = next_state.
                return new StepResult<NDArray>(observation, JaxArray.PythonFloat(reward), JaxArray.PythonBool(terminated), false, info);
            } catch {
                // The observation never reaches the caller.
                observation.Dispose();
                throw;
            }
        }

        /// <summary>The frame (<c>rgb_array</c>): the functional env's <c>render_image</c> of the state; any other mode raises.</summary>
        /// <returns>The <c>(376, 384, 3)</c> uint8 frame, a new array the caller owns.</returns>
        /// <exception cref="NotImplementedError">Thrown for any render mode but <c>rgb_array</c>, none included, with an empty message.</exception>
        /// <exception cref="AttributeError">Thrown before the first reset (<c>'BlackJackJaxEnv' object has no attribute 'state'</c>).</exception>
        /// <exception cref="TypeError">Thrown after <see cref="Close"/>, whose render state is gone (<c>cannot unpack non-iterable NoneType object</c>).</exception>
        /// <exception cref="System.IO.FileNotFoundException">Thrown for a total or face-up value no image exists for (a negative one, from an injected hand).</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/functional_jax_env.py#L86">gymnasium/envs/functional_jax_env.py</see>.</remarks>
        public override RenderResult Render() {
            if (RenderMode != "rgb_array")
                throw new NotImplementedError();
            BlackjackState state = _state ?? throw new AttributeError("'BlackJackJaxEnv' object has no attribute 'state'");
            ((Surface Screen, string DealerTopCardValueStr, string DealerTopCardSuit)? renderState, NDArray frame) = FuncEnv.RenderImage(state, RenderState);
            RenderState = renderState;
            return new RenderResult.Rgb(frame);
        }

        /// <summary>Closes the render state when there is one (the functional env's <c>render_close</c>) and forgets it; a second close does nothing.</summary>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/functional_jax_env.py#L96">gymnasium/envs/functional_jax_env.py</see>.</remarks>
        public override void Close() {
            if (RenderState is not null) {
                FuncEnv.RenderClose(RenderState);
                RenderState = null;
            }
        }

        /// <summary>
        ///     Closes, then releases what the env keeps: the key and the current state's arrays, along with the spaces. States
        ///     the env replaced earlier are left to the finalizer, as a caller may still read them.
        /// </summary>
        /// <param name="disposing"><see langword="true"/> from <see cref="Env{TObs, TAct}.Dispose()"/>.</param>
        protected override void Dispose(bool disposing) {
            base.Dispose(disposing);
            if (!disposing)
                return;
            _state?.Dispose();
            _state = null;
            _rng.Dispose();
        }

        /// <summary>
        ///     The untyped step's conversion (DR-123): an array as given, a .NET array as NumPy's array of it, a number or
        ///     <see langword="bool"/> as the Python scalar jit makes a weak 0-d array of, <see langword="null"/> as <c>None</c>.
        ///     What jit would refuse to parse (an integer outside int32, a value that is no array) is refused at the step, after
        ///     the key was split, as Gymnasium's jitted call refuses it.
        /// </summary>
        /// <param name="action">The action as given to the untyped step.</param>
        /// <returns>The array the step receives, which the untyped step releases when it made it; <see langword="null"/> for <c>None</c>.</returns>
        protected override NDArray ConvertAction(object? action) {
            NDArray? converted = JaxArray.FromPythonAction(action, out Exception? deferred);
            _deferred = deferred is null ? null : (converted!, deferred);
            return converted!;
        }

        /// <summary>Stores a key as the next one to split, a new array detached from any NumSharp scope (DR-96).</summary>
        /// <param name="key">The key.</param>
        private void SetKey((uint K1, uint K2) key) => ReplaceKey(JaxRandom.ToArray(key));

        /// <summary>
        ///     Makes <paramref name="key"/> the env's key, detached from any NumSharp scope (DR-96), and releases the key it
        ///     replaces. Nothing else holds that one (<see cref="Rng"/> hands out copies), and every reset and step replaces
        ///     the key, so leaving the old one to the finalizer would pile up one array per call.
        /// </summary>
        /// <param name="key">A new array, which the env takes over.</param>
        private void ReplaceKey(NDArray key) {
            NDArray previous = _rng;
            _rng = Detached(key);
            previous.Dispose();
        }

        /// <summary>An array the env keeps, detached from the caller's NumSharp scope so the scope's close cannot release it (DR-96).</summary>
        /// <param name="array">The array.</param>
        /// <returns><paramref name="array"/> itself.</returns>
        private static NDArray Detached(NDArray array) {
            NDScope.Detach(array);
            return array;
        }

        /// <summary>Detaches a state's arrays from the caller's NumSharp scope, as the env keeps them past the call (DR-96).</summary>
        /// <param name="state">The state, or <see langword="null"/>.</param>
        /// <returns><paramref name="state"/> itself.</returns>
        private static BlackjackState? Keep(BlackjackState? state) {
            // The record is an ITuple (DR-13), so NumSharp's tuple overload walks its five arrays.
            if (state is not null)
                NDScope.Detach(state);
            return state;
        }
    }
}
