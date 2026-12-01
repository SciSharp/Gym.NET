#nullable enable
using System;
using System.Collections.Generic;
using System.Linq;
using Gym.Environments.Envs.Tabular;
using Gym.Experimental.Functional;
using Gym.Rendering;
using Gym.Spaces;
using Gym.Utils;
using NumSharp;
using static Gym.Environments.Envs.Phys2d.XlaMath;

namespace Gym.Environments.Envs.Phys2d {
    /// <summary>
    ///     Gymnasium's <c>CartPoleParams</c> (a <c>flax.struct.dataclass</c>): the jax CartPole's physics, thresholds and screen,
    ///     with Gymnasium's defaults, its own quirk included: <c>polemass_length</c> is <c>masspole + length</c> (0.6), where
    ///     the classic CartPole multiplies them (0.05).
    /// </summary>
    /// <param name="Gravity">Gymnasium's <c>gravity</c>, 9.8.</param>
    /// <param name="Masscart">Gymnasium's <c>masscart</c>, 1.0 (no function reads it; <see cref="TotalMass"/> holds the sum).</param>
    /// <param name="Masspole">Gymnasium's <c>masspole</c>, 0.1.</param>
    /// <param name="TotalMass">Gymnasium's <c>total_mass</c>, <c>masspole + masscart</c> as the class defines it: 1.1.</param>
    /// <param name="Length">Gymnasium's <c>length</c>, half the pole: 0.5.</param>
    /// <param name="PolemassLength">Gymnasium's <c>polemass_length</c>, <c>masspole + length</c> as the class defines it: 0.6.</param>
    /// <param name="ForceMag">Gymnasium's <c>force_mag</c>, 10.0.</param>
    /// <param name="Tau">Gymnasium's <c>tau</c>, the step in seconds, 0.02.</param>
    /// <param name="ThetaThresholdRadians">Gymnasium's <c>theta_threshold_radians</c>, <c>12 * 2 * pi / 360</c>.</param>
    /// <param name="XThreshold">Gymnasium's <c>x_threshold</c>, 2.4.</param>
    /// <param name="XInit">Gymnasium's <c>x_init</c>, the initial state's bound, 0.05.</param>
    /// <param name="SuttonBartoReward">Gymnasium's <c>sutton_barto_reward</c>: -1 when the state before the step was terminal, else 0, instead of 1.</param>
    /// <param name="ScreenWidth">Gymnasium's <c>screen_width</c>, 600.</param>
    /// <param name="ScreenHeight">Gymnasium's <c>screen_height</c>, 400.</param>
    /// <remarks>
    ///     Footgun, as in Gymnasium: the env never passes params, so its functions run with the class defaults compiled in as
    ///     constants; passing a params value, even one equal to the defaults, runs Gymnasium's other compiled program (the
    ///     params traced as inputs, divisions not folded into products), whose last bits can differ (DR-151).
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L29">gymnasium/envs/phys2d/cartpole.py</see>.</para>
    /// </remarks>
    public sealed record CartPoleParams(
        double Gravity = 9.8,
        double Masscart = 1.0,
        double Masspole = 0.1,
        double TotalMass = 0.1 + 1.0,
        double Length = 0.5,
        double PolemassLength = 0.1 + 0.5,
        double ForceMag = 10.0,
        double Tau = 0.02,
        double ThetaThresholdRadians = 12 * 2 * Math.PI / 360,
        double XThreshold = 2.4,
        double XInit = 0.05,
        bool SuttonBartoReward = false,
        int ScreenWidth = 600,
        int ScreenHeight = 400) {
        /// <summary>Python's <c>repr</c> of the dataclass: <c>CartPoleParams(gravity=9.8, masscart=1.0, ...)</c>.</summary>
        /// <returns>The text.</returns>
        public override string ToString() =>
            $"CartPoleParams(gravity={PyBuiltins.Repr(Gravity)}, masscart={PyBuiltins.Repr(Masscart)}, masspole={PyBuiltins.Repr(Masspole)}, "
            + $"total_mass={PyBuiltins.Repr(TotalMass)}, length={PyBuiltins.Repr(Length)}, polemass_length={PyBuiltins.Repr(PolemassLength)}, "
            + $"force_mag={PyBuiltins.Repr(ForceMag)}, tau={PyBuiltins.Repr(Tau)}, theta_threshold_radians={PyBuiltins.Repr(ThetaThresholdRadians)}, "
            + $"x_threshold={PyBuiltins.Repr(XThreshold)}, x_init={PyBuiltins.Repr(XInit)}, sutton_barto_reward={PyBuiltins.Repr(SuttonBartoReward)}, "
            + $"screen_width={ScreenWidth}, screen_height={ScreenHeight})";
    }

    /// <summary>
    ///     The render state of the jax CartPole (Gymnasium's <c>RenderStateType</c>, <c>(pygame.Surface, pygame.time.Clock)</c>):
    ///     the screen every frame is blitted onto, and a clock nothing ticks.
    /// </summary>
    /// <param name="Screen">The screen, 600x400 by default.</param>
    /// <param name="Clock">pygame's clock, kept as Gymnasium keeps it.</param>
    /// <remarks>
    ///     A Python tuple (DR-13). The screen keeps its pixels between renders.
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L25">gymnasium/envs/phys2d/cartpole.py</see>.</para>
    /// </remarks>
    [GymTuple]
    [PyName("RenderStateType")]
    public partial record CartPoleRenderState(Surface Screen, Clock Clock);

    /// <summary>
    ///     CartPole as pure functions in JAX's float32 (Gymnasium's phys2d <c>CartPoleFunctional</c>), the core of
    ///     <see cref="CartPoleJaxEnv"/> and <see cref="CartPoleJaxVectorEnv"/>: the cart and pole of the classic CartPole, with
    ///     Gymnasium's jax parameters. Each function computes what Gymnasium's jitted function returns, bit for bit (DR-150,
    ///     DR-151): XLA's compiled program written out with <see cref="XlaMath"/>, its float32 <c>sin</c>/<c>cos</c>, its fused
    ///     multiply-adds where it fuses them, its folded constants and its flush-to-zero.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     The state is a float32 <c>(4,)</c> array <c>[x, x_dot, theta, theta_dot]</c>. Without params the functions run the
    ///     program the env runs (the defaults compiled in: <c>/ total_mass</c> as <c>* 0.909090877</c>); with params, the
    ///     program jit compiles for them (every param a float32 input, divisions true), as Gymnasium's jitted function does.
    ///     </para>
    ///     <para>
    ///     The action is a 0-d number, and only the sign of <c>action - 0.5</c> matters (DR-123): 1, <c>True</c> or 0.7 push
    ///     right, 0 or -3 left, exactly 0.5 not at all, NaN gives NaN velocities. <c>None</c> raises Python's <c>TypeError</c>, and
    ///     an action with dimensions raises JAX's concatenate <c>TypeError</c>, as Gymnasium's do. A complex action computes in
    ///     complex64 as Gymnasium's does (DR-132): only the real part of <c>sign(action - 0.5)</c> reaches the state, so
    ///     <c>0.5 + 1j</c> pushes not at all and <c>1 + 1j</c> with 4.47 newtons; Gymnasium's NumPy <c>ComplexWarning</c> for
    ///     the dropped imaginary parts is not issued (DR-133).
    ///     </para>
    ///     <para>
    ///     The functions compute Gymnasium's jitted results; the un-jitted <c>CartPoleFunctional()</c> rounds each product on
    ///     its own and divides by <c>total_mass</c>, so its last bits differ. Spaces are per instance (DR-40). Not thread-safe.
    ///     </para>
    ///     <para>
    ///     <c>Transform(Jax.Vmap)</c> batches the functions as Gymnasium's <c>transform(jax.vmap)</c> does (DR-134): states,
    ///     actions and keys gain a leading axis, params apply to every cart (DR-135). The transition is then XLA's vectorized
    ///     program, which differs from the single one in the last bits of most carts (<see cref="VmappedTransition"/>), and
    ///     refuses a second vmap (DR-137).
    ///     </para>
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L49">gymnasium/envs/phys2d/cartpole.py</see>.</para>
    /// </remarks>
    public class CartPoleFunctional : FuncEnv<NDArray, NDArray, NDArray, NDArray, NDArray, CartPoleRenderState?, CartPoleParams>, IJaxVmappable {
        /// <summary><c>1 / total_mass</c> as XLA folds it into the default program: the float32 reciprocal of float32 1.1.</summary>
        internal const float InverseTotalMass = 0.909090877f;

        /// <summary>
        ///     Creates the functional env: <paramref name="options"/> set attributes by Python name first (Gymnasium's
        ///     <c>self.__dict__.update(options)</c>), then whatever they left unset takes the class's values (the spaces).
        /// </summary>
        /// <param name="options">Attribute values by Python name, or <see langword="null"/>.</param>
        /// <exception cref="AttributeError">Thrown for a read-only attribute.</exception>
        /// <exception cref="TypeError">Thrown when a value does not fit a declared attribute's type.</exception>
        public CartPoleFunctional(IReadOnlyDictionary<string, object?>? options = null) : base(options) {
            ObservationSpace ??= new Box(double.NegativeInfinity, double.PositiveInfinity, new Shape(4), np.float32);
            ActionSpace ??= new Discrete(2);
        }

        /// <summary>
        ///     The batched form of one of the env's functions for <see cref="Jax.Vmap"/> (DR-134): <c>observation</c>,
        ///     <c>reward</c>, <c>terminal</c> and the infos row by row (measured equal to XLA's vmapped programs on JAX 0.12.1,
        ///     with the compiled defaults and with per-env params of equal values), the transition through
        ///     <see cref="VmappedTransition"/>, XLA's vector program, and <c>initial</c> through <see cref="VmappedInitial"/>.
        ///     A second vmap refuses the transition, and <c>initial</c> with params (DR-137), whose two-level programs differ.
        /// </summary>
        /// <param name="function">The function in one of the env's slots.</param>
        /// <returns>The batched function, or <see langword="null"/> when <paramref name="function"/> is not the env's.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="function"/> is <see langword="null"/>.</exception>
        Delegate? IJaxVmappable.Vmap(Delegate function) =>
            JaxVmapping.Vmap(this, function, typeof(CartPoleFunctional), new JaxRowFunctions<NDArray, NDArray, NDArray, NDArray, NDArray, CartPoleParams>(
                InitialCore, TransitionCore, ObservationCore, RewardCore, TerminalCore, StateInfoCore, TransitionInfoCore, VmappedTransition,
                InitialKernel: VmappedInitial,
                // Measured twice vmapped: the transition's remainders move (most shapes); initial with params runs unfused
                // wherever the inner axis is 4 and at (4, 1). Without params initial is row by row at every shape measured.
                RefusesTwice: (kind, withParams) => kind == JaxFunction.Transition || (kind == JaxFunction.Initial && withParams)));

        /// <summary>
        ///     The initial states vmapped once, as XLA compiles <c>jax.vmap(initial)</c> (DR-135): row by row (the single program,
        ///     the scaling fused) with the defaults compiled in at every size, and with params except at the sizes where XLA's
        ///     program scales unfused, <c>max(minval, u * span + minval)</c>, the first <c>4 * (n / 4)</c> carts
        ///     (<see cref="UnfusedInitialRows"/>). Each key is read as the single <c>initial</c> reads it.
        /// </summary>
        /// <param name="rng">The keys, a uint32 <c>(n, 2)</c> array.</param>
        /// <param name="params">The params for every cart (DR-135), or <see langword="null"/> for the defaults compiled in.</param>
        /// <returns>The float32 <c>(n, 4)</c> states, which the caller owns.</returns>
        /// <exception cref="ValueError">Thrown when the keys cannot be mapped (DR-136).</exception>
        /// <exception cref="TypeError">Thrown for a key that is not one, with JAX's text.</exception>
        /// <remarks>
        ///     Footgun: the unfused sizes were measured on the reference CPU (AVX2 and FMA, no AVX-512) over 1 to 140 carts and
        ///     14 larger sizes up to 1,025; XLA on another CPU, or at an unmeasured size, can choose otherwise.
        ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L57">gymnasium/envs/phys2d/cartpole.py</see>.</para>
        /// </remarks>
        internal NDArray VmappedInitial(object? rng, CartPoleParams? @params) {
            var mapped = new (string Name, object? Value)[] { ("rng", rng) };
            int count = checked((int)JaxBatch.LeadingShape(1, mapped)[0]);
            int unfused = @params is null ? 0 : UnfusedInitialRows(count);
            // Every row fused, or keys that are not one array (a record's errors are the rows' own): the single program per row.
            if (unfused == 0 || rng is not NDArray keys)
                return JaxBatch.MapRows(1, mapped, row => InitialCore(row[0], @params));

            var states = new float[count, 4];
            for (int i = 0; i < count; i++) {
                (uint K1, uint K2) key;
                using (NDArray row = keys[i])
                    key = JaxRandom.KeyData(row, "uniform");
                float[] state = InitialState(key, @params, fused: i >= unfused);
                for (int j = 0; j < 4; j++)
                    states[i, j] = state[j];
            }

            return np.array(states);
        }

        /// <summary>
        ///     How many leading carts XLA's vmapped <c>initial</c> with params scales unfused, for a batch of
        ///     <paramref name="count"/> (measured, DR-135): <c>4 * (count / 4)</c> at 4 carts and at 20 to 23, 28 to 31, 36 to 39
        ///     and 44 to 47; none at every other size measured (1 to 140 and 14 larger ones up to 1,025).
        /// </summary>
        /// <param name="count">The batch size.</param>
        /// <returns>The number of leading carts computed unfused, 0 for none.</returns>
        internal static int UnfusedInitialRows(int count) =>
            count == 4 || (count >= 20 && count <= 47 && count % 8 >= 4) ? count / 4 * 4 : 0;

        /// <summary>
        ///     The transition vmapped once, as XLA compiles <c>jax.vmap(transition)</c> (DR-152, DR-135): one cart (or none) runs
        ///     the single program; more run XLA's vectorized loop, whose body fuses <c>thetaacc</c>'s numerator the other way
        ///     round (<c>fma(-cos, temp, gravity * sin)</c>) and whose scalar remainder computes some carts' <c>theta_dot</c> with
        ///     the single program's numerator (<see cref="RemainderThetaDot"/>). Each cart's state and action are read as the
        ///     single transition reads them, so a cart's errors are the single env's.
        /// </summary>
        /// <param name="state">The float32 <c>(n, 4)</c> states.</param>
        /// <param name="action">The <c>(n,)</c> actions; per cart only the sign of <c>action - 0.5</c> counts (DR-123), for a complex action its complex64 sign's real part (DR-132).</param>
        /// <param name="rng">The <c>(n, 2)</c> keys, or <see langword="null"/>: mapped as vmap maps them, otherwise unused.</param>
        /// <param name="params">The params for every cart (DR-135), or <see langword="null"/> for the defaults compiled in.</param>
        /// <returns>The new float32 <c>(n, 4)</c> states, which the caller owns.</returns>
        /// <exception cref="ValueError">Thrown when the arguments cannot be mapped together (Gym.NET's texts, DR-136).</exception>
        /// <exception cref="TypeError">
        ///     Thrown for <see langword="null"/> actions, an action with dimensions per cart, or a cart that is not a float
        ///     <c>(4,)</c> row, as the single transition raises them.
        /// </exception>
        /// <remarks>
        ///     Footgun: the remainder's place was measured on the reference CPU (AVX2 and FMA, no AVX-512); XLA on another CPU
        ///     vectorizes with another width and puts it elsewhere. For complex actions XLA compiles another loop, whose
        ///     remainder this does not follow (see <see cref="CartPoleJaxVectorEnv"/>).
        ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L67">gymnasium/envs/phys2d/cartpole.py</see>.</para>
        /// </remarks>
        internal NDArray VmappedTransition(NDArray state, NDArray action, object? rng, CartPoleParams? @params) {
            var mapped = new (string Name, object? Value)[] { ("state", state), ("action", action), ("rng", rng) };
            int count = checked((int)JaxBatch.LeadingShape(1, mapped)[0]);
            // One cart, or none: XLA compiles the single program (an empty batch is only traced, for its shapes and errors).
            if (count <= 1)
                return JaxBatch.MapRows(1, mapped, row => TransitionCore((NDArray)row[0]!, (NDArray)row[1]!, row[2], @params));

            var next = new float[count, 4];
            Span<float> values = stackalloc float[4];
            for (int i = 0; i < count; i++) {
                float[] s;
                float sign;
                // Each row read as the single transition reads its arguments: the state first, then the action, as traced.
                using (NDArray? stateRow = state?[i])
                    s = ReadState(stateRow);
                using (NDArray? actionRow = action?[i])
                    sign = ActionSign(actionRow);
                bool remainder = RemainderThetaDot(count, i, traced: @params is not null);
                if (@params is null)
                    StepConstants(s, sign, vectorBody: true, tailThetaDot: remainder, values);
                else
                    StepWithParams(s, sign, @params, vectorBody: true, tailThetaDot: remainder, values);
                for (int j = 0; j < 4; j++)
                    next[i, j] = values[j];
            }

            return np.array(next);
        }

        /// <summary>
        ///     Whether cart <paramref name="index"/> of a batch of <paramref name="count"/> takes its <c>theta_dot</c> from XLA's
        ///     scalar remainder in the vmapped transition, the single program's numerator (measured on the reference CPU): with
        ///     the defaults compiled in (DR-152), the last cart's, except at 9 to 15 carts; with params (DR-135), the last cart's,
        ///     except at 9 to 16 carts and multiples of 8, and at exactly 8 carts every cart's.
        /// </summary>
        /// <param name="count">The batch size, 2 or more: one cart runs the single program.</param>
        /// <param name="index">The cart, from 0.</param>
        /// <param name="traced">Whether params are passed (the program jit compiles for them) rather than the defaults compiled in.</param>
        /// <returns>Whether that cart's <c>theta_dot</c> uses the single program's numerator.</returns>
        internal static bool RemainderThetaDot(int count, int index, bool traced) {
            if (!traced)
                return (count < 9 || count > 15) && index == count - 1;
            if (count == 8)
                return true;
            if ((count >= 9 && count <= 16) || count % 8 == 0)
                return false;
            return index == count - 1;
        }

        /// <summary>
        ///     <c>get_default_params(**kwargs)</c>: <see cref="CartPoleParams"/> with the given fields by Python name; called once at
        ///     construction for <c>default_params</c>, which no function reads (as in Gymnasium).
        /// </summary>
        /// <param name="kwargs">Field values by Python name, or <see langword="null"/>.</param>
        /// <returns>The params.</returns>
        /// <exception cref="TypeError">Thrown for a name the dataclass lacks, with Python's text.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L264">gymnasium/envs/phys2d/cartpole.py</see>.</remarks>
        public override CartPoleParams GetDefaultParams(IReadOnlyDictionary<string, object?>? kwargs = null) {
            var p = new CartPoleParams();
            foreach (KeyValuePair<string, object?> kwarg in kwargs ?? new Dictionary<string, object?>()) {
                p = kwarg.Key switch {
                    "gravity" => p with { Gravity = PyBuiltins.Float(kwarg.Value) },
                    "masscart" => p with { Masscart = PyBuiltins.Float(kwarg.Value) },
                    "masspole" => p with { Masspole = PyBuiltins.Float(kwarg.Value) },
                    "total_mass" => p with { TotalMass = PyBuiltins.Float(kwarg.Value) },
                    "length" => p with { Length = PyBuiltins.Float(kwarg.Value) },
                    "polemass_length" => p with { PolemassLength = PyBuiltins.Float(kwarg.Value) },
                    "force_mag" => p with { ForceMag = PyBuiltins.Float(kwarg.Value) },
                    "tau" => p with { Tau = PyBuiltins.Float(kwarg.Value) },
                    "theta_threshold_radians" => p with { ThetaThresholdRadians = PyBuiltins.Float(kwarg.Value) },
                    "x_threshold" => p with { XThreshold = PyBuiltins.Float(kwarg.Value) },
                    "x_init" => p with { XInit = PyBuiltins.Float(kwarg.Value) },
                    "sutton_barto_reward" => p with { SuttonBartoReward = Phys2dValues.Truthy(kwarg.Value) },
                    "screen_width" => p with { ScreenWidth = Phys2dValues.Integer(kwarg.Value) },
                    "screen_height" => p with { ScreenHeight = Phys2dValues.Integer(kwarg.Value) },
                    _ => throw new TypeError($"CartPoleParams.__init__() got an unexpected keyword argument '{kwarg.Key}'"),
                };
            }

            return p;
        }

        /// <summary>
        ///     The initial state (<c>initial</c>): <c>jax.random.uniform(rng, (4,), minval=-x_init, maxval=x_init)</c>, its
        ///     scaling fused as XLA compiles it. A new float32 <c>(4,)</c> array the caller owns.
        /// </summary>
        /// <param name="rng">JAX's legacy key, a uint32 <c>(2,)</c> array.</param>
        /// <param name="params">The params, or <see langword="null"/> for the defaults compiled in.</param>
        /// <returns>The state.</returns>
        /// <exception cref="TypeError">Thrown when <paramref name="rng"/> is not a key, with JAX's text.</exception>
        /// <exception cref="ValueError">Thrown for a batch of keys, with JAX's text.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L57">gymnasium/envs/phys2d/cartpole.py</see>.</remarks>
        protected override NDArray InitialCore(object? rng, CartPoleParams? @params) => np.array(InitialState(JaxRandom.KeyData(rng, "uniform"), @params));

        /// <summary>
        ///     The next state (<c>transition</c>): one Euler step of the cart and pole under the action's push, as XLA's program
        ///     computes it.
        /// </summary>
        /// <param name="state">The float32 <c>(4,)</c> state.</param>
        /// <param name="action">A 0-d number; only the sign of <c>action - 0.5</c> counts.</param>
        /// <param name="rng">The key; ignored.</param>
        /// <param name="params">The params, or <see langword="null"/> for the defaults compiled in.</param>
        /// <returns>The new float32 <c>(4,)</c> state, which the caller owns.</returns>
        /// <exception cref="TypeError">
        ///     Thrown for <see langword="null"/> (<c>unsupported operand type(s) for -: 'NoneType' and 'float'</c>), an action with
        ///     dimensions (JAX's concatenate error), or a state that is not a float <c>(4,)</c> array.
        /// </exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L67">gymnasium/envs/phys2d/cartpole.py</see>.</remarks>
        protected override NDArray TransitionCore(NDArray state, NDArray action, object? rng, CartPoleParams? @params) {
            float[] s = ReadState(state);
            float sign = ActionSign(action);
            var next = new float[4];
            if (@params is null)
                StepConstants(s, sign, vectorBody: false, tailThetaDot: false, next);
            else
                StepWithParams(s, sign, @params, vectorBody: false, tailThetaDot: false, next);
            return np.array(next);
        }

        /// <summary>The observation (<c>observation</c>): the state itself, as a new float32 <c>(4,)</c> array the caller owns.</summary>
        /// <param name="state">The state.</param>
        /// <param name="rng">The key; ignored.</param>
        /// <param name="params">Ignored.</param>
        /// <returns>The observation.</returns>
        /// <exception cref="TypeError">Thrown for a state that is not a float <c>(4,)</c> array.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L100">gymnasium/envs/phys2d/cartpole.py</see>.</remarks>
        protected override NDArray ObservationCore(NDArray state, object? rng, CartPoleParams? @params) => np.array(ReadState(state));

        /// <summary>
        ///     Whether the state is terminal (<c>terminal</c>): the cart beyond <c>x_threshold</c> or the pole beyond
        ///     <c>theta_threshold_radians</c>, in float32. A new 0-d bool array the caller owns; NaN is never terminal.
        /// </summary>
        /// <param name="state">The state.</param>
        /// <param name="rng">The key; ignored.</param>
        /// <param name="params">The params, or <see langword="null"/> for the defaults.</param>
        /// <returns>The flag.</returns>
        /// <exception cref="TypeError">Thrown for a state that is not a float <c>(4,)</c> array.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L109">gymnasium/envs/phys2d/cartpole.py</see>.</remarks>
        protected override NDArray TerminalCore(NDArray state, object? rng, CartPoleParams? @params) {
            float[] s = ReadState(state);
            return NDArray.Scalar(IsTerminal(s[0], s[2], @params));
        }

        /// <summary>
        ///     The reward (<c>reward</c>): 1.0, or with <c>sutton_barto_reward</c> -1.0 when the state before the step was terminal
        ///     and 0.0 otherwise (Gymnasium tests the state, not the next state). A new float32 0-d array the caller owns.
        /// </summary>
        /// <param name="state">The state before the step.</param>
        /// <param name="action">Ignored.</param>
        /// <param name="nextState">Ignored.</param>
        /// <param name="rng">The key; ignored.</param>
        /// <param name="params">The params, or <see langword="null"/> for the defaults (whose rule pays 1.0).</param>
        /// <returns>The reward.</returns>
        /// <exception cref="TypeError">Thrown for a state that is not a float <c>(4,)</c> array.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L127">gymnasium/envs/phys2d/cartpole.py</see>.</remarks>
        protected override NDArray RewardCore(NDArray state, NDArray action, NDArray nextState, object? rng, CartPoleParams? @params) {
            float[] s = ReadState(state);
            return NDArray.Scalar(RewardOf(s, @params));
        }

        /// <summary>
        ///     The render state (<c>render_init</c>): a new screen (600x400 unless the keywords say otherwise) and a clock.
        /// </summary>
        /// <param name="params">Ignored, as in Gymnasium.</param>
        /// <param name="kwargs"><c>screen_width</c> and <c>screen_height</c>, by Python name; <see langword="null"/> for none.</param>
        /// <returns>The render state.</returns>
        /// <exception cref="TypeError">Thrown for another keyword, with Python's text.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L229">gymnasium/envs/phys2d/cartpole.py</see>.</remarks>
        public override CartPoleRenderState? RenderInit(CartPoleParams? @params = default, IReadOnlyDictionary<string, object?>? kwargs = null) {
            (int width, int height) = ScreenSize(kwargs, "CartPoleFunctional");
            return new CartPoleRenderState(new Surface(width, height), new Clock());
        }

        /// <summary>
        ///     The frame (<c>render_image</c>, which Gymnasium does not jit): the cart and pole drawn as Gymnasium draws them, the
        ///     cart's position in float32 for a float32 state (the JAX array every function returns, meeting Python floats) and
        ///     in float64 for a float64 one (a NumPy array assigned to the state), flipped and blitted onto the screen.
        /// </summary>
        /// <param name="state">The state.</param>
        /// <param name="renderState">The render state.</param>
        /// <param name="params">The params whose screen and lengths are drawn, or <see langword="null"/> for the defaults.</param>
        /// <returns>The render state and the <c>(height, width, 3)</c> uint8 frame, a new array the caller owns.</returns>
        /// <exception cref="TypeError">Thrown for a <see langword="null"/> render state (<c>cannot unpack non-iterable NoneType object</c>) or a state that is not a float <c>(4,)</c> array.</exception>
        /// <exception cref="ValueError">Thrown for a NaN position (<c>cannot convert float NaN to integer</c>).</exception>
        /// <exception cref="OverflowError">Thrown for an infinite position, or one pygame cannot draw.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L153">gymnasium/envs/phys2d/cartpole.py</see>.</remarks>
        public override (CartPoleRenderState? RenderState, NDArray Frame) RenderImage(NDArray state, CartPoleRenderState? renderState, CartPoleParams? @params = default) {
            if (renderState is null)
                throw new TypeError("cannot unpack non-iterable NoneType object");
            float[] s = ReadState(state);
            // Unlike the jitted functions, render_image computes on the state as given: a float64 state stays float64.
            bool single = state.typecode == NPTypeCode.Single;
            DrawFrame(renderState.Screen, single ? s[0] : state.GetDouble(0), single ? s[2] : state.GetDouble(2), single, @params ?? new CartPoleParams());
            return (renderState, SurfArray.ToRgbArray(renderState.Screen));
        }

        /// <summary>Closes the render state (<c>render_close</c>: pygame's <c>display.quit()</c> and <c>quit()</c>); nothing to release here.</summary>
        /// <param name="renderState">The render state; ignored.</param>
        /// <param name="params">Ignored.</param>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L249">gymnasium/envs/phys2d/cartpole.py</see>.</remarks>
        public override void RenderClose(CartPoleRenderState? renderState, CartPoleParams? @params = default) { }

        /// <summary>
        ///     The initial state for a key: four unit floats from <c>jax.random.uniform</c>, scaled as XLA's program does,
        ///     <c>max(minval, fma(u, maxval - minval, minval))</c>, or unfused where XLA's vmapped program with params rounds the
        ///     product on its own (<see cref="UnfusedInitialRows"/>).
        /// </summary>
        /// <param name="key">The key.</param>
        /// <param name="params">The params, or <see langword="null"/> for the defaults compiled in (<c>-0.05</c> and a span of <c>0.1</c>).</param>
        /// <param name="fused">Whether the scaling is one fused multiply-add (every program but the vmapped one's unfused carts).</param>
        /// <returns>The four floats.</returns>
        internal static float[] InitialState((uint K1, uint K2) key, CartPoleParams? @params, bool fused = true) {
            float[] unit = JaxRandom.UniformUnit(key, 4);
            float minval, span;
            if (@params is null) {
                minval = -0.05f;
                span = 0.1f;
            } else {
                // Traced params: minval = -x_init, and the span is computed, maxval - minval.
                float xInit = F((float)@params.XInit);
                minval = -xInit;
                span = Sub(xInit, minval);
            }

            var state = new float[4];
            for (int i = 0; i < 4; i++)
                state[i] = Max(minval, fused ? Fma(unit[i], span, minval) : Add(Mul(unit[i], span), minval));
            return state;
        }

        /// <summary>
        ///     One step of the default program (the defaults compiled in), as XLA compiled it for the single env
        ///     (<paramref name="vectorBody"/> false) or the vector env's vectorized loop (true), whose fusion of
        ///     <c>thetaacc</c>'s numerator differs: <c>fma(sin, 9.8, -cos * temp)</c> against <c>fma(-cos, temp, sin * 9.8)</c>.
        /// </summary>
        /// <param name="s">The state <c>[x, x_dot, theta, theta_dot]</c>, flushed.</param>
        /// <param name="sign">The sign of <c>action - 0.5</c>: -1, 0, 1 or NaN, or a complex action's sign's real part (<see cref="ActionSign"/>); the force is <c>sign * 10</c>, one rounding.</param>
        /// <param name="vectorBody">Whether the vector program's fusion applies to the numerator.</param>
        /// <param name="tailThetaDot">
        ///     Whether <c>theta_dot</c> takes the single program's numerator while the other components take the vector one: the
        ///     last value of a vector batch, which XLA's loop computes in its scalar remainder (DR-152).
        /// </param>
        /// <param name="next">Receives the four new values.</param>
        internal static void StepConstants(float[] s, float sign, bool vectorBody, bool tailThetaDot, Span<float> next) {
            float x = s[0], xDot = s[1], theta = s[2], thetaDot = s[3];
            float force = Mul(sign, 10f);
            float sin = Sin(theta), cos = Cos(theta);
            // temp = (force + polemass_length * theta_dot**2 * sintheta) / total_mass, the product fused with the force.
            float temp = Mul(Fma(Mul(Mul(thetaDot, thetaDot), 0.6f), sin, force), InverseTotalMass);
            float cosTemp = Mul(cos, temp);
            float scalarNumerator = Fma(sin, 9.8f, -cosTemp);
            float numerator = vectorBody ? Fma(-cos, temp, Mul(sin, 9.8f)) : scalarNumerator;
            // length * (4/3 - masspole * cos**2 / total_mass), the quotient folded and fused with 4/3.
            float denominator = Mul(Fma(-Mul(Mul(cos, cos), 0.1f), InverseTotalMass, 1.33333337f), 0.5f);
            float thetaAcc = Div(numerator, denominator);
            float xAcc = Fma(-Mul(Mul(thetaAcc, 0.6f), cos), InverseTotalMass, temp);
            float thetaAccForThetaDot = tailThetaDot ? Div(scalarNumerator, denominator) : thetaAcc;
            next[0] = Fma(xDot, 0.02f, x);
            next[1] = Fma(xAcc, 0.02f, xDot);
            next[2] = Fma(thetaDot, 0.02f, theta);
            next[3] = Fma(thetaAccForThetaDot, 0.02f, thetaDot);
        }

        /// <summary>
        ///     One step of the program jit compiles for explicit params (every param a float32 input, every division true), for
        ///     the single env (<paramref name="vectorBody"/> false) or the vmapped transition's vectorized loop (true), whose
        ///     fusion of <c>thetaacc</c>'s numerator differs: <c>fma(gravity, sin, -(cos * temp))</c> against
        ///     <c>fma(-cos, temp, gravity * sin)</c> (DR-135).
        /// </summary>
        /// <param name="s">The state, flushed.</param>
        /// <param name="sign">The sign of <c>action - 0.5</c>, or a complex action's sign's real part (<see cref="ActionSign"/>).</param>
        /// <param name="params">The params.</param>
        /// <param name="vectorBody">Whether the vector program's fusion applies to the numerator.</param>
        /// <param name="tailThetaDot">
        ///     Whether <c>theta_dot</c> takes the single program's numerator while <c>x_dot</c> takes the vector one: a value
        ///     the vmapped loop computes in its scalar remainder (<see cref="RemainderThetaDot"/>).
        /// </param>
        /// <param name="next">Receives the four new values.</param>
        internal static void StepWithParams(float[] s, float sign, CartPoleParams @params, bool vectorBody, bool tailThetaDot, Span<float> next) {
            float gravity = F((float)@params.Gravity), masspole = F((float)@params.Masspole), totalMass = F((float)@params.TotalMass);
            float length = F((float)@params.Length), polemassLength = F((float)@params.PolemassLength);
            float forceMag = F((float)@params.ForceMag), tau = F((float)@params.Tau);
            float x = s[0], xDot = s[1], theta = s[2], thetaDot = s[3];
            float force = Mul(sign, forceMag);
            float sin = Sin(theta), cos = Cos(theta);
            float temp = Div(Fma(Mul(polemassLength, Mul(thetaDot, thetaDot)), sin, force), totalMass);
            float scalarNumerator = Fma(gravity, sin, -Mul(cos, temp));
            float numerator = vectorBody ? Fma(-cos, temp, Mul(gravity, sin)) : scalarNumerator;
            float denominator = Mul(length, Sub(1.33333337f, Div(Mul(masspole, Mul(cos, cos)), totalMass)));
            float thetaAcc = Div(numerator, denominator);
            float xAcc = Sub(temp, Div(Mul(Mul(polemassLength, thetaAcc), cos), totalMass));
            // The remainder's theta_dot: the same quotient over the single program's numerator, x_dot keeping the vector one.
            float thetaAccForThetaDot = tailThetaDot ? Div(scalarNumerator, denominator) : thetaAcc;
            next[0] = Fma(tau, xDot, x);
            next[1] = Fma(tau, xAcc, xDot);
            next[2] = Fma(tau, thetaDot, theta);
            next[3] = Fma(tau, thetaAccForThetaDot, thetaDot);
        }

        /// <summary>Whether a cart position and pole angle are terminal, against the params' thresholds in float32.</summary>
        /// <param name="x">The cart's position, flushed.</param>
        /// <param name="theta">The pole's angle, flushed.</param>
        /// <param name="params">The params, or <see langword="null"/> for the defaults.</param>
        /// <returns>Whether the episode ends; NaN compares false.</returns>
        internal static bool IsTerminal(float x, float theta, CartPoleParams? @params) {
            float xThreshold = @params is null ? 2.4f : F((float)@params.XThreshold);
            float thetaThreshold = @params is null ? 0.209439516f : F((float)@params.ThetaThresholdRadians);
            return x < -xThreshold || x > xThreshold || theta < -thetaThreshold || theta > thetaThreshold;
        }

        /// <summary>The reward of a step from <paramref name="s"/>: 1, or Sutton and Barto's -1/0 on the state before the step.</summary>
        /// <param name="s">The state before the step.</param>
        /// <param name="params">The params, or <see langword="null"/> for the defaults.</param>
        /// <returns>The float32 reward.</returns>
        internal static float RewardOf(float[] s, CartPoleParams? @params) =>
            @params is { SuttonBartoReward: true } ? (IsTerminal(s[0], s[2], @params) ? -1f : 0f) : 1f;

        /// <summary>
        ///     The sign of <c>action - 0.5</c> as jit computes it (DR-123): any real dtype, the subtraction in the action's
        ///     float type (exact for every dtype near 0.5, so only the true sign shows), 0.5 itself giving +0 and NaN NaN. For a
        ///     complex action, the real part of its complex64 sign (DR-132), the only part that reaches the state.
        /// </summary>
        /// <param name="action">The action.</param>
        /// <returns>-1, +0, 1 or NaN; for a complex action a value in [-1, 1] (or NaN).</returns>
        /// <exception cref="TypeError">Thrown for <see langword="null"/> or an action with dimensions.</exception>
        /// <remarks>
        ///     A complex action computes in complex64 as jit converts it (each part of NumSharp's complex128 rounded to float32):
        ///     the force <c>sign * force_mag</c> is complex, and so are <c>temp</c>, <c>thetaacc</c>, <c>xacc</c> and the new
        ///     speeds, but no step multiplies two complex values, so their real parts follow the real program with the sign's
        ///     real part as the sign, and <c>jnp.array(..., dtype=float32)</c> keeps only those (with NumPy's
        ///     <c>ComplexWarning</c>, which Gym.NET does not issue, DR-133). Measured exact against JAX (DR-132).
        /// </remarks>
        internal static float ActionSign(NDArray? action) {
            if (action is null)
                throw new TypeError("unsupported operand type(s) for -: 'NoneType' and 'float'");
            JaxArray a = JaxArray.FromNDArray(action, "action");
            if (a.NDim != 0) {
                // x and theta stay 0-d while x_dot and theta_dot take the action's shape: jnp.array cannot stack them.
                string shape = "(1, " + string.Join(", ", a.Shape) + ")";
                throw new TypeError($"Cannot concatenate arrays with different numbers of dimensions: got (1,), {shape}, (1,), {shape}.");
            }

            if (a.DType == JaxDType.Complex64)
                return ComplexActionSign(a.Real[0], a.Imag![0]);
            double value = a.Real[0];
            // value - 0.5 in the action's float type is exact near 0.5, and far from it rounding cannot flip the sign.
            return double.IsNaN(value) ? float.NaN : (value > 0.5 ? 1f : value < 0.5 ? -1f : 0f);
        }

        /// <summary>
        ///     The real part of <c>sign(action - 0.5)</c> for a complex64 action (DR-132): the subtraction in complex64 (the real
        ///     part minus 0.5 in float32, the imaginary part as it is), then XLA's complex sign.
        /// </summary>
        /// <param name="re">The action's real part, already a float32 value (jit's complex64 conversion).</param>
        /// <param name="im">The action's imaginary part, already a float32 value.</param>
        /// <returns>The sign's real part, the value <see cref="StepConstants"/> and <see cref="StepWithParams"/> take as the sign.</returns>
        internal static float ComplexActionSign(double re, double im) => ComplexSignReal(Sub(F((float)re), 0.5f), F((float)im));

        /// <summary>
        ///     Reads a state as the four float32 values jit sees: a float32 array as it is, a float64 one rounded (jit's x32
        ///     conversion), every value flushed (denormals-are-zero).
        /// </summary>
        /// <param name="state">The state.</param>
        /// <returns>The four values.</returns>
        /// <exception cref="TypeError">Thrown for <see langword="null"/> or a state that is not a float <c>(4,)</c> array.</exception>
        internal static float[] ReadState(NDArray? state) {
            if (state is null || state.ndim != 1 || state.size != 4 || (state.typecode != NPTypeCode.Single && state.typecode != NPTypeCode.Double))
                throw new TypeError($"CartPoleFunctional's state is a float32 (4,) array, as its functions make it, not {(state is null ? "None" : PyBuiltins.Repr(state))}.");
            var values = new float[4];
            for (int i = 0; i < 4; i++)
                values[i] = F(state.typecode == NPTypeCode.Single ? state.GetSingle(i) : (float)state.GetDouble(i));
            return values;
        }

        /// <summary>The screen size <c>render_init</c> takes: <c>screen_width</c> and <c>screen_height</c>, 600 and 400 by default.</summary>
        /// <param name="kwargs">The keywords, or <see langword="null"/>.</param>
        /// <param name="owner">The functional env's class name, for the error's text.</param>
        /// <returns>The size.</returns>
        /// <exception cref="TypeError">Thrown for another keyword, with Python's text.</exception>
        internal static (int Width, int Height) ScreenSize(IReadOnlyDictionary<string, object?>? kwargs, string owner) {
            int width = 600, height = 400;
            foreach (KeyValuePair<string, object?> kwarg in kwargs ?? new Dictionary<string, object?>()) {
                switch (kwarg.Key) {
                    case "screen_width":
                        width = Phys2dValues.Integer(kwarg.Value);
                        break;
                    case "screen_height":
                        height = Phys2dValues.Integer(kwarg.Value);
                        break;
                    default:
                        throw new TypeError($"{owner}.render_init() got an unexpected keyword argument '{kwarg.Key}'");
                }
            }

            return (width, height);
        }

        /// <summary>
        ///     Draws one frame onto <paramref name="screen"/> as Gymnasium's <c>render_image</c> does: the cart's x
        ///     (<c>x[0] * scale + 300</c>) and the cart's corners and the pole's x as sums with it, in float32 for a float32 state
        ///     (JAX's eager ops, a Python float taking the array's type) or float64 for a float64 one (NumPy's), the rest in
        ///     Python's doubles, then flipped and blitted at the origin.
        /// </summary>
        /// <param name="screen">The screen.</param>
        /// <param name="x">The cart's position (a float32 value, flushed, when <paramref name="single"/>).</param>
        /// <param name="theta">The pole's angle (a float32 value, flushed, when <paramref name="single"/>).</param>
        /// <param name="single">Whether the state is float32, so the sums with the cart's x are float32 operations.</param>
        /// <param name="params">The params whose sizes are drawn.</param>
        /// <exception cref="ValueError">Thrown for a NaN position, with Python's text.</exception>
        /// <exception cref="OverflowError">Thrown for an infinite position, or one pygame cannot draw.</exception>
        internal static void DrawFrame(Surface screen, double x, double theta, bool single, CartPoleParams @params) {
            double worldWidth = @params.XThreshold * 2;
            double scale = @params.ScreenWidth / worldWidth;
            const double polewidth = 10.0;
            double polelen = scale * (2 * @params.Length);
            const double cartwidth = 50.0;
            const double cartheight = 30.0;

            var surf = new Surface(@params.ScreenWidth, @params.ScreenHeight);
            surf.Fill(new Color(255, 255, 255));

            double l = -cartwidth / 2, r = cartwidth / 2, t = cartheight / 2, b = -cartheight / 2;
            double axleoffset = cartheight / 4.0;
            // cartx = x[0] * scale + screen_width / 2.0: a JAX float32 product and sum (eager ops, no fusion), or NumPy's float64.
            double cartx = single ? Add(Mul((float)x, (float)scale), (float)(@params.ScreenWidth / 2.0)) : x * scale + @params.ScreenWidth / 2.0;
            const int carty = 100;
            var cartCoords = new List<(double X, double Y)>(4);
            foreach ((double X, double Y) c in new[] { (l, b), (l, t), (r, t), (r, b) })
                cartCoords.Add((single ? Add((float)c.X, (float)cartx) : c.X + cartx, c.Y + carty));
            GfxDraw.AAPolygon(surf, cartCoords, new Color(0, 0, 0));
            GfxDraw.FilledPolygon(surf, cartCoords, new Color(0, 0, 0));

            l = -polewidth / 2;
            r = polewidth / 2;
            t = polelen - polewidth / 2;
            b = -polewidth / 2;
            var poleCoords = new List<(double X, double Y)>(4);
            foreach ((double X, double Y) coord in new[] { (l, b), (l, t), (r, t), (r, b) }) {
                // rotate_rad(-x[2]) takes the negated angle as a double; the x sum is in the state's type, the y sum Python's.
                Vector2 rotated = new Vector2(coord.X, coord.Y).RotateRad(-theta);
                poleCoords.Add((single ? Add((float)rotated.X, (float)cartx) : rotated.X + cartx, rotated.Y + carty + axleoffset));
            }

            GfxDraw.AAPolygon(surf, poleCoords, new Color(202, 152, 101));
            GfxDraw.FilledPolygon(surf, poleCoords, new Color(202, 152, 101));

            // int(...) of each argument first, left to right, then pygame's checks, as Python evaluates the call.
            long axleX = RenderMath.Int(cartx), axleY = RenderMath.Int(carty + axleoffset), axleRadius = RenderMath.Int(polewidth / 2);
            GfxDraw.AACircle(surf, axleX, axleY, axleRadius, new Color(129, 132, 203));
            GfxDraw.FilledCircle(surf, axleX, axleY, axleRadius, new Color(129, 132, 203));
            GfxDraw.HLine(surf, 0, @params.ScreenWidth, carty, new Color(0, 0, 0));

            surf = Gym.Rendering.Transform.Flip(surf, false, true);
            screen.Blit(surf, 0, 0);
        }
    }
}
