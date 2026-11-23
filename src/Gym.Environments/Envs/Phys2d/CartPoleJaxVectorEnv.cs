#nullable enable
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Gym.Environments.Envs.Tabular;
using Gym.Envs;
using Gym.Exceptions;
using Gym.Spaces;
using Gym.Utils;
using Gym.Vector;
using NumSharp;

namespace Gym.Environments.Envs.Phys2d {
    /// <summary>
    ///     The vector entry point of phys2d/CartPole-v0 and -v1 (Gymnasium's <c>CartPoleJaxVectorEnv</c>): <c>num_envs</c> jax
    ///     CartPoles stepped through the vmapped functional env, each with its own key, autoreset at the next step. Byte for
    ///     byte what Gymnasium's vector env returns on JAX 0.12.1 on the reference CPU (DR-125, DR-126, DR-127, DR-134).
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     The env is <see cref="CartPoleFunctional"/> transformed with <see cref="Jax.Jit"/> then <see cref="Jax.Vmap"/>, as
    ///     Gymnasium's class and its <c>FunctionalJaxVectorEnv</c> transform theirs, so <see cref="FuncEnv"/> takes batches. The
    ///     lines of <c>FunctionalJaxVectorEnv</c> are inlined here and call it as Gymnasium's do: a key from an entropy-drawn
    ///     uint32 when built, <c>PRNGKey(seed)</c> at a seeded reset; each reset splits the key and gives every env a key of its
    ///     own (<c>split(rng, num_envs)</c>) for the batched <c>initial</c>; each step counts the steps, splits the key, calls the
    ///     batched transition, reward and terminal, and when carts ended at the previous step (<c>NEXT_STEP</c>), splits again
    ///     and draws their new states. Episodes end at the pole's fall or the cart's exit, and are truncated after
    ///     <c>max_episode_steps</c> (200 by default; <c>make_vec</c> passes the spec's, 500 for v1; 0 never truncates). Replacing
    ///     a function on <see cref="FuncEnv"/> changes the steps, as in Gymnasium.
    ///     </para>
    ///     <para>
    ///     Gymnasium's quirks are kept: on a step where any cart resets, every cart's next state is its state before the step
    ///     (<c>self.state.at[to_reset].set(...)</c>), so the others do not move although their rewards and flags are the
    ///     transition's; a reset clears the step counters but not the pending autoresets; a reset cart's reward is its stale
    ///     transition's 1.0. Rewards are float64 arrays of Gymnasium's float32 values, as Gym.NET's rewards are everywhere.
    ///     </para>
    ///     <para>
    ///     Footgun (DR-127): XLA vectorizes the step over the batch and computes the last value (the last cart's
    ///     <c>theta_dot</c>) in its loop's scalar remainder, which fuses <c>thetaacc</c>'s numerator the other way round; the
    ///     batched transition does the same (<see cref="CartPoleFunctional.VmappedTransition"/>), except for batches of 9 to 15,
    ///     as measured on the reference CPU (AVX2 and FMA, no AVX-512).
    ///     Gymnasium on another CPU can place the remainder elsewhere. A batch of complex actions computes each sign's real part
    ///     as XLA's complex64 does (DR-132), but XLA compiles that program's loop differently: on the reference CPU its
    ///     remainder falls as the real program's for batches of 1 to 5 and 9 to 15, and from 17 on when the batch size modulo 8
    ///     is 1 to 5 (also 22, 23, 30, 31, 38 and 39); at other sizes the last cart's <c>theta_dot</c> (at 8, every cart's)
    ///     can differ from Gymnasium's in the last bit, and at a few larger sizes (511 and 513 measured; not 512, 1,000 or 1,023
    ///     to 1,025) XLA compiles the batch otherwise and many values differ.
    ///     <c>render()</c> raises, as Gymnasium's does: its <c>render_image</c> is not vmapped and fails on the batch. Not
    ///     thread-safe.
    ///     </para>
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L289">gymnasium/envs/phys2d/cartpole.py</see>, <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/functional_jax_env.py#L103">gymnasium/envs/functional_jax_env.py</see>.</para>
    /// </remarks>
    [GymOptions]
    public partial class CartPoleJaxVectorEnv : VectorEnv<NDArray, NDArray> {
        /// <summary>The key, JAX's legacy uint32 <c>(2,)</c> array, or whatever was assigned (checked at the next split); owned and detached.</summary>
        private NDArray _rng;

        /// <summary>The carts' states, a <c>(num_envs, 4)</c> array as the batched functions return it (or as assigned); owned and detached; <see langword="null"/> before the first reset.</summary>
        private NDArray? _state;

        /// <summary>Each cart's steps in its episode (Gymnasium's int32 <c>steps</c>).</summary>
        private int[] _steps;

        /// <summary>Which carts ended at the previous step and reset at the next (Gymnasium's <c>prev_done</c>).</summary>
        private bool[] _prevDone;

        /// <summary>
        ///     Builds the carts: the functional env from <paramref name="options"/>, jitted, its spaces batched, the render state
        ///     when rendering <c>rgb_array</c>, a key from a fresh entropy-seeded generator's uint32, and last the vmap.
        /// </summary>
        /// <param name="numEnvs">Gymnasium's <c>num_envs</c>: the number of carts.</param>
        /// <param name="renderMode">Gymnasium's <c>render_mode</c>: <see langword="null"/> or <c>"rgb_array"</c> (whose render raises, as Gymnasium's does).</param>
        /// <param name="maxEpisodeSteps">Gymnasium's <c>max_episode_steps</c>: the steps after which an episode is truncated; 0 or below never truncates.</param>
        /// <param name="options">The functional env's <c>options</c> (Gymnasium's <c>**kwargs</c>), by Python name; <see langword="null"/> for none.</param>
        /// <exception cref="AttributeError">Thrown when an option names a read-only attribute.</exception>
        /// <exception cref="TypeError">Thrown when an option's value does not fit its attribute.</exception>
        /// <exception cref="ArgumentOutOfRangeException">Thrown for a negative <paramref name="numEnvs"/>.</exception>
        public CartPoleJaxVectorEnv(int numEnvs, string? renderMode = null, long maxEpisodeSteps = 200, IReadOnlyDictionary<string, object?>? options = null) {
            if (numEnvs < 0)
                throw new ArgumentOutOfRangeException(nameof(numEnvs), numEnvs, "num_envs cannot be negative.");
            var funcEnv = new CartPoleFunctional(options);
            funcEnv.Transform(Jax.Jit);
            FuncEnv = funcEnv;
            NumEnvs = numEnvs;
            SingleObservationSpace = funcEnv.ObservationSpace!;
            SingleActionSpace = funcEnv.ActionSpace!;
            ObservationSpace = (Space<NDArray>)VectorUtils.BatchSpace(SingleObservationSpace, numEnvs);
            ActionSpace = (Space<NDArray>)VectorUtils.BatchSpace(SingleActionSpace, numEnvs);
            Metadata = ClassMetadata;
            RenderMode = renderMode;
            TimeLimit = maxEpisodeSteps;
            _steps = new int[numEnvs];
            _prevDone = new bool[numEnvs];
            RenderState = renderMode == "rgb_array" ? funcEnv.RenderInit() : null;

            (Generator generator, _) = Seeding.NpRandom();
            using NDArray drawn = generator.integers(0, 4294967295L, dtype: np.uint32);
            _rng = Detached(JaxRandom.ToArray(JaxRandom.PrngKey(drawn.GetAtIndex<uint>(0))));
            // FunctionalJaxVectorEnv.__init__'s last line: self.func_env.transform(jax.vmap).
            funcEnv.Transform(Jax.Vmap);
        }

        /// <summary>
        ///     Builds the carts with the render mode given as the <see cref="Gym.Envs.RenderMode"/> enum (DR-84, DR-93), as the
        ///     other constructor builds them from the mode's string.
        /// </summary>
        /// <param name="renderMode">The render mode; it behaves exactly as its Gymnasium string does.</param>
        /// <param name="numEnvs">The number of carts.</param>
        /// <param name="maxEpisodeSteps">The steps after which an episode is truncated; 0 or below never truncates.</param>
        /// <param name="options">The functional env's options, by Python name; <see langword="null"/> for none.</param>
        /// <exception cref="ArgumentOutOfRangeException">Thrown for a value <see cref="Gym.Envs.RenderMode"/> does not declare, or a negative <paramref name="numEnvs"/>.</exception>
        /// <exception cref="AttributeError">Thrown when an option names a read-only attribute.</exception>
        /// <exception cref="TypeError">Thrown when an option's value does not fit its attribute.</exception>
        public CartPoleJaxVectorEnv(RenderMode renderMode, int numEnvs, long maxEpisodeSteps = 200, IReadOnlyDictionary<string, object?>? options = null)
            : this(numEnvs, RenderModes.Name(renderMode), maxEpisodeSteps, options) { }

        /// <summary>
        ///     Gymnasium's class attribute <c>metadata</c>: <c>{"render_modes": ["rgb_array"], "render_fps": 50, "jax": True,
        ///     "autoreset_mode": AutoresetMode.NEXT_STEP}</c>. A new dict on every read.
        /// </summary>
        public static Metadata ClassMetadata => new() {
            [Metadata.RenderModesKey] = new List<string> { "rgb_array" },
            [Metadata.RenderFpsKey] = 50L,
            ["jax"] = true,
            ["autoreset_mode"] = AutoresetMode.NextStep,
        };

        /// <summary>
        ///     Gymnasium's <c>func_env</c>: the functional env the carts step with, jitted and vmapped, so its functions take
        ///     batches (a <c>(n, 4)</c> state, <c>(n,)</c> actions, <c>(n, 2)</c> keys); its spaces are the env's single spaces.
        /// </summary>
        [NDBorrowed]
        public CartPoleFunctional FuncEnv { get; }

        /// <summary>Gymnasium's <c>time_limit</c>: the steps after which an episode is truncated (<c>max_episode_steps</c>); 0 or below never truncates.</summary>
        public long TimeLimit { get; set; }

        /// <summary>Gymnasium's <c>render_state</c>: the screen and clock in <c>rgb_array</c> mode, <see langword="null"/> otherwise and after <see cref="VectorEnv{TObs, TAct}.Close"/>.</summary>
        public CartPoleRenderState? RenderState { get; set; }

        /// <summary>Gymnasium's <c>rng</c>: the key the next call splits. Each read returns a new array the caller owns; an assignment is copied and checked at the next split.</summary>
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
        ///     Gymnasium's <c>state</c>: the carts, a float32 <c>(num_envs, 4)</c> array as the batched functions return it (each
        ///     read a copy the caller owns), or <see langword="null"/> before the first reset; an assigned array is kept as given
        ///     (copied), as Python's attribute keeps it, and the batched functions read each cart as jit converts it (a float64
        ///     state rounded, every value flushed). A state the vmap cannot map fails at the next step, as in Gymnasium.
        /// </summary>
        public NDArray? State {
            get => _state?.copy();
            set => ReplaceState(value?.copy());
        }

        /// <summary>Gymnasium's <c>steps</c>: each cart's steps in its episode, a new int32 array.</summary>
        public NDArray Steps => np.array(_steps);

        /// <summary>Gymnasium's <c>prev_done</c>: which carts reset at the next step, a new bool array.</summary>
        public NDArray PrevDone => np.array(_prevDone);

        /// <summary>
        ///     Resets every cart: reseeds the generator when a seed is given and makes the key <c>PRNGKey(seed)</c>, splits it,
        ///     splits the first half into one key per cart, and draws the initial states with the batched <c>initial</c>. The
        ///     step counters go to zero; the pending autoresets stay, as in Gymnasium.
        /// </summary>
        /// <param name="seed">The seed, or <see langword="null"/> to go on from the current key.</param>
        /// <param name="options">Ignored, as in Gymnasium.</param>
        /// <returns>The float32 <c>(num_envs, 4)</c> observations (a new array) and the batched <c>state_info</c> (empty).</returns>
        /// <exception cref="Error">Thrown for a negative seed, with Gymnasium's message.</exception>
        /// <exception cref="OverflowError">Thrown for a seed from 2^63 (<c>int too big to convert</c>).</exception>
        /// <exception cref="TypeError">Thrown when an assigned key is not a valid key, with JAX's text.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/functional_jax_env.py#L155">gymnasium/envs/functional_jax_env.py</see>.</remarks>
        public override VectorResetResult<NDArray> Reset(BigInteger? seed = null, IReadOnlyDictionary<string, object?>? options = null) {
            SeedNpRandom(seed);
            if (seed is not null)
                SetKey(JaxRandom.PrngKey(seed.Value));

            (uint, uint)[] keys = JaxRandom.Split(JaxRandom.KeyData(_rng));
            SetKey(keys[1]);
            using NDArray envKeys = JaxRandom.ToArray(JaxRandom.Split(keys[0], NumEnvs));
            NDArray state = FuncEnv.Initial(envKeys);
            ReplaceState(state);
            NDArray observations = FuncEnv.Observation(state, envKeys);
            Info info = FuncEnv.StateInfo(state);
            _steps = new int[NumEnvs];
            return new VectorResetResult<NDArray>(observations, info);
        }

        /// <summary>
        ///     Steps every cart with its action, as Gymnasium's vector step does: the counters, a split, the batched transition,
        ///     rewards and terminations, the truncations, the (unbatched) <c>transition_info</c>, then the carts that ended at the
        ///     previous step reset with new keys, and the observations with keys split and dropped.
        /// </summary>
        /// <param name="actions">A <c>(num_envs,)</c> array; per cart only the sign of <c>action - 0.5</c> counts (DR-123), for a complex action its complex64 sign's real part (DR-132).</param>
        /// <returns>
        ///     The float32 <c>(num_envs, 4)</c> observations, the float64 rewards (1.0 each), the terminations and truncations,
        ///     and an empty info; new arrays the caller owns.
        /// </returns>
        /// <exception cref="AttributeError">Thrown before the first reset (<c>'CartPoleJaxVectorEnv' object has no attribute 'state'</c>), after the counters and the key moved.</exception>
        /// <exception cref="ValueError">Thrown for a batch the vmap cannot map, such as actions that are not one per cart (Gym.NET's text, DR-136).</exception>
        /// <exception cref="TypeError">Thrown for <see langword="null"/> actions (Python's <c>None - 0.5</c>), actions with dimensions per cart (JAX's concatenate error), or carts that are not float <c>(4,)</c> rows.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/functional_jax_env.py#L173">gymnasium/envs/functional_jax_env.py</see>.</remarks>
        public override VectorStepResult<NDArray> Step(NDArray actions) {
            int n = NumEnvs;
            // self.steps += 1 comes first, so a step that then fails has still counted.
            for (int i = 0; i < n; i++)
                _steps[i] = unchecked(_steps[i] + 1);
            (uint, uint)[] keys = JaxRandom.Split(JaxRandom.KeyData(_rng));
            SetKey(keys[1]);
            using NDArray envKeys = JaxRandom.ToArray(JaxRandom.Split(keys[0], n));
            NDArray state = _state ?? throw new AttributeError("'CartPoleJaxVectorEnv' object has no attribute 'state'");

            // The batched transition: XLA's vector body, its scalar remainder computing the last value (DR-127).
            NDArray next = FuncEnv.Transition(state, actions, envKeys);
            try {
                using NDArray reward = FuncEnv.Reward(state, actions, next, envKeys);
                using NDArray terminal = FuncEnv.Terminal(next, envKeys);
                bool[] terminated = terminal.ToArray<bool>();
                bool[] truncated = new bool[terminated.Length];
                if (TimeLimit > 0) {
                    for (int i = 0; i < n; i++)
                        truncated[i] = _steps[i] >= TimeLimit;
                }

                // transition_info, not the vmapped step_info: Gymnasium's line, and the base function returns {} for any batch.
                Info info = FuncEnv.TransitionInfo(state, actions, next);
                if (_prevDone.Any(done => done)) {
                    int[] toReset = Enumerable.Range(0, n).Where(i => _prevDone[i]).ToArray();
                    (uint, uint)[] resetKeys = JaxRandom.Split(JaxRandom.KeyData(_rng));
                    SetKey(resetKeys[1]);
                    using NDArray resetEnvKeys = JaxRandom.ToArray(JaxRandom.Split(resetKeys[0], toReset.Length));
                    using NDArray initials = FuncEnv.Initial(resetEnvKeys);
                    // next_state = self.state.at[to_reset].set(new_initials): built from the state before the step.
                    NDArray rebuilt = JaxBatch.AtSet(state, toReset, initials);
                    next.Dispose();
                    next = rebuilt;
                    foreach (int i in toReset) {
                        _steps[i] = 0;
                        terminated[i] = false;
                        truncated[i] = false;
                    }
                }

                for (int i = 0; i < n; i++)
                    _prevDone[i] = terminated[i] || truncated[i];
                // rng = jrng.split(self.rng, self.num_envs) for the observation: split, not kept.
                using NDArray observationKeys = JaxRandom.ToArray(JaxRandom.Split(JaxRandom.KeyData(_rng), n));
                NDArray observations = FuncEnv.Observation(next, observationKeys);
                ReplaceState(next);
                return new VectorStepResult<NDArray>(observations, reward.astype(np.float64), np.array(terminated), np.array(truncated), info);
            } catch {
                // The next state never became the env's: it is this step's to release.
                if (!ReferenceEquals(next, _state))
                    next.Dispose();
                throw;
            }
        }

        /// <summary>
        ///     Gymnasium's vector render: <c>rgb_array</c> hands the whole batch to the functional env's <c>render_image</c>, which
        ///     is not vmapped and fails on it; any other mode raises <c>NotImplementedError</c>.
        /// </summary>
        /// <returns>Never returns.</returns>
        /// <exception cref="AttributeError">Thrown in <c>rgb_array</c> mode before the first reset.</exception>
        /// <exception cref="TypeError">Thrown in <c>rgb_array</c> mode: <c>Only scalar arrays can be converted to Python scalars; got arr.ndim=1</c>.</exception>
        /// <exception cref="NotImplementedError">Thrown in any other mode, with an empty message.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/functional_jax_env.py#L217">gymnasium/envs/functional_jax_env.py</see>.</remarks>
        public override IReadOnlyList<RenderResult>? Render() {
            if (RenderMode != "rgb_array")
                throw new NotImplementedError();
            if (_state is null)
                throw new AttributeError("'CartPoleJaxVectorEnv' object has no attribute 'state'");
            // x[0] is the first cart's row, so the cart's x is a (4,) array that pygame cannot read as a coordinate.
            throw new TypeError("Only scalar arrays can be converted to Python scalars; got arr.ndim=1");
        }

        /// <summary>Closes the render state when there is one (the functional env's <c>render_close</c>) and forgets it.</summary>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/functional_jax_env.py#L227">gymnasium/envs/functional_jax_env.py</see>.</remarks>
        protected override void CloseExtras() {
            if (RenderState is not null) {
                FuncEnv.RenderClose(RenderState);
                RenderState = null;
            }
        }

        /// <summary>Releases the key and the state along with the base's resources.</summary>
        /// <param name="disposing"><see langword="true"/> from <c>Dispose()</c>.</param>
        protected override void Dispose(bool disposing) {
            base.Dispose(disposing);
            if (!disposing)
                return;
            _rng.Dispose();
            _state?.Dispose();
            _state = null;
        }

        /// <summary>
        ///     The untyped step's conversion: an array as given, a .NET array as NumPy's array of it (a list of actions, one per
        ///     cart); a lone number is not one per cart and fails at the step.
        /// </summary>
        /// <param name="actions">The actions as given.</param>
        /// <returns>The array the step receives.</returns>
        /// <exception cref="TypeError">Thrown for a value that is not an array.</exception>
        protected override NDArray ConvertActions(object? actions) => actions switch {
            NDArray array => array,
            Array clr => np.array(clr),
            null => null!,
            _ => NDArray.Scalar(Convert.ToDouble(actions, System.Globalization.CultureInfo.InvariantCulture)),
        };

        /// <summary>Makes <paramref name="state"/> the env's state, detached (DR-96), and releases the state it replaces, which only the env held.</summary>
        /// <param name="state">A new array, which the env takes over, or <see langword="null"/>.</param>
        private void ReplaceState(NDArray? state) {
            NDArray? previous = _state;
            _state = state is null ? null : Detached(state);
            if (!ReferenceEquals(previous, state))
                previous?.Dispose();
        }

        /// <summary>Stores a key as the next one to split, a new array detached from any NumSharp scope (DR-96).</summary>
        /// <param name="key">The key.</param>
        private void SetKey((uint K1, uint K2) key) => ReplaceKey(JaxRandom.ToArray(key));

        /// <summary>Makes <paramref name="key"/> the env's key, detached (DR-96), and releases the key it replaces, which nothing else holds.</summary>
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
    }
}
