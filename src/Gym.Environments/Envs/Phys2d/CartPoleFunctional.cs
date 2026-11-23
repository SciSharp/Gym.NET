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
    ///     params traced as inputs, divisions not folded into products), whose last bits can differ (DR-126).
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
    ///     Gymnasium's jax parameters. Each function computes what Gymnasium's jitted function returns, bit for bit (DR-125,
    ///     DR-126): XLA's compiled program written out with <see cref="XlaMath"/>, its float32 <c>sin</c>/<c>cos</c>, its fused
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
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/cartpole.py#L49">gymnasium/envs/phys2d/cartpole.py</see>.</para>
    /// </remarks>
    public class CartPoleFunctional : FuncEnv<NDArray, NDArray, NDArray, NDArray, NDArray, CartPoleRenderState?, CartPoleParams> {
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
                StepWithParams(s, sign, @params, next);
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
        ///     <c>max(minval, fma(u, maxval - minval, minval))</c>.
        /// </summary>
        /// <param name="key">The key.</param>
        /// <param name="params">The params, or <see langword="null"/> for the defaults compiled in (<c>-0.05</c> and a span of <c>0.1</c>).</param>
        /// <returns>The four floats.</returns>
        internal static float[] InitialState((uint K1, uint K2) key, CartPoleParams? @params) {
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
                state[i] = Max(minval, Fma(unit[i], span, minval));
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
        ///     last value of a vector batch, which XLA's loop computes in its scalar remainder (DR-127).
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

        /// <summary>One step of the program jit compiles for explicit params: every param a float32 input, every division true.</summary>
        /// <param name="s">The state, flushed.</param>
        /// <param name="sign">The sign of <c>action - 0.5</c>, or a complex action's sign's real part (<see cref="ActionSign"/>).</param>
        /// <param name="params">The params.</param>
        /// <param name="next">Receives the four new values.</param>
        internal static void StepWithParams(float[] s, float sign, CartPoleParams @params, Span<float> next) {
            float gravity = F((float)@params.Gravity), masspole = F((float)@params.Masspole), totalMass = F((float)@params.TotalMass);
            float length = F((float)@params.Length), polemassLength = F((float)@params.PolemassLength);
            float forceMag = F((float)@params.ForceMag), tau = F((float)@params.Tau);
            float x = s[0], xDot = s[1], theta = s[2], thetaDot = s[3];
            float force = Mul(sign, forceMag);
            float sin = Sin(theta), cos = Cos(theta);
            float temp = Div(Fma(Mul(polemassLength, Mul(thetaDot, thetaDot)), sin, force), totalMass);
            float numerator = Fma(gravity, sin, -Mul(cos, temp));
            float denominator = Mul(length, Sub(1.33333337f, Div(Mul(masspole, Mul(cos, cos)), totalMass)));
            float thetaAcc = Div(numerator, denominator);
            float xAcc = Sub(temp, Div(Mul(Mul(polemassLength, thetaAcc), cos), totalMass));
            next[0] = Fma(tau, xDot, x);
            next[1] = Fma(tau, xAcc, xDot);
            next[2] = Fma(tau, thetaDot, theta);
            next[3] = Fma(tau, thetaAcc, thetaDot);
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
