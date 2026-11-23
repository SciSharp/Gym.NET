#nullable enable
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using Gym.Envs;
using Gym.Environments.Envs.Tabular;
using Gym.Exceptions;
using Gym.Experimental.Functional;
using NumSharp;

namespace Gym.Environments.Envs {
    /// <summary>Which of a functional env's seven functions a delegate is, as <c>FuncEnv.transform</c> visits them.</summary>
    internal enum JaxFunction {
        /// <summary><c>initial</c>.</summary>
        Initial,

        /// <summary><c>transition</c>.</summary>
        Transition,

        /// <summary><c>observation</c>.</summary>
        Observation,

        /// <summary><c>reward</c>.</summary>
        Reward,

        /// <summary><c>terminal</c>.</summary>
        Terminal,

        /// <summary><c>state_info</c>.</summary>
        StateInfo,

        /// <summary><c>transition_info</c>, which <c>transform</c> stores as <c>step_info</c>.</summary>
        TransitionInfo,
    }

    /// <summary>
    ///     A JAX functional env <see cref="Jax.Vmap"/> can batch (DR-134): CartPole, Pendulum, CliffWalking and Blackjack, whose
    ///     functions compute Gymnasium's jitted results and whose vmapped results are known (measured on JAX 0.12.1).
    /// </summary>
    internal interface IJaxVmappable {
        /// <summary>
        ///     The batched form of one of this env's functions, as a delegate of the function's own slot type: the env's own
        ///     function (jitted or not) batched over one leading axis, or a function this env already batched, over one more.
        /// </summary>
        /// <param name="function">The function in the env's slot.</param>
        /// <returns>The batched function, or <see langword="null"/> when <paramref name="function"/> is neither of this env's.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="function"/> is <see langword="null"/>.</exception>
        Delegate? Vmap(Delegate function);
    }

    /// <summary>
    ///     A batched function of a JAX functional env: <see cref="Jax.Vmap"/> recognises one by its target, so a second vmap
    ///     adds an axis to the same env's function instead of wrapping an opaque delegate.
    /// </summary>
    internal interface IJaxVmappedFunction {
        /// <summary>The env whose function this batches.</summary>
        IJaxVmappable Owner { get; }
    }

    /// <summary>
    ///     <c>jax.vmap</c> as <c>FuncEnv.Transform</c> takes it (Gymnasium's <c>env.transform(jax.vmap)</c>, DR-134): each function
    ///     of a JAX functional env becomes its batched form, mapping every array argument over a leading axis. What it computes is
    ///     what Gymnasium's vmapped function returns, bit for bit: row by row where XLA's vmapped program equals the single one,
    ///     CartPole's transition through XLA's vector program (DR-127, and DR-135 for params) and its initial with params
    ///     through the program XLA compiles for the batch size (DR-135).
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     Only the four JAX functional envs' own functions (in their slots as built, or after <see cref="Jax.Jit"/>) can be
    ///     batched; any other function, a user's own <c>FuncEnv</c>'s, one assigned over a JAX env's or a subclass's override
    ///     of one, raises <see cref="TypeError"/>: JAX's vmap needs functions written in JAX, and Gym.NET only knows the
    ///     vmapped programs of its own. A second vmap batches over two leading axes where row by row is exact (DR-137); CartPole's
    ///     transition, CartPole's initial with params and Pendulum's reward refuse it, where XLA's two-level programs place their
    ///     values otherwise (measured).
    ///     </para>
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/functional_jax_env.py#L153">gymnasium/envs/functional_jax_env.py (transform(jax.vmap))</see>.</para>
    /// </remarks>
    internal sealed class JaxVmap : IFunctionTransform {
        /// <summary>The one instance; the transform holds no state.</summary>
        internal static JaxVmap Instance { get; } = new();

        /// <summary>Creates the transform; use <see cref="Instance"/>.</summary>
        private JaxVmap() { }

        /// <summary>The batched form of <paramref name="function"/>, of the same delegate type.</summary>
        /// <typeparam name="TDelegate">The function's slot type.</typeparam>
        /// <param name="function">The function in the env's slot.</param>
        /// <returns>The batched function.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="function"/> is <see langword="null"/>.</exception>
        /// <exception cref="TypeError">Thrown for a function that is not a JAX functional env's own (or one it batched).</exception>
        public TDelegate Apply<TDelegate>(TDelegate function) where TDelegate : Delegate {
            if (function is null)
                throw new ArgumentNullException(nameof(function));
            // The env a function belongs to: the env itself for its own function, the batched function's owner after a vmap.
            IJaxVmappable? owner = function.Target switch {
                IJaxVmappable env => env,
                IJaxVmappedFunction vmapped => vmapped.Owner,
                _ => null,
            };
            if (owner?.Vmap(function) is TDelegate batched)
                return batched;
            throw new TypeError($"Jax.Vmap batches the functions of Gym.NET's JAX functional envs (CartPoleFunctional, PendulumFunctional, CliffWalkingFunctional, BlackjackFunctional) as they are built, not {Describe(function)}: JAX's vmap needs functions written in JAX.");
        }

        /// <summary>How the refusal names a function: its declaring type and method.</summary>
        /// <param name="function">The function.</param>
        /// <returns>The text.</returns>
        private static string Describe(Delegate function) => $"{function.Method.DeclaringType?.Name ?? "a function"}.{function.Method.Name}";
    }

    /// <summary>
    ///     The single-row functions a JAX functional env batches row by row, the env's own batched programs where XLA's vmapped
    ///     function is not the single one applied to each row (CartPole's transition, and its initial with params), and which
    ///     functions refuse a second vmap.
    /// </summary>
    /// <typeparam name="TState">The state type.</typeparam>
    /// <typeparam name="TObs">The observation type.</typeparam>
    /// <typeparam name="TAct">The action type.</typeparam>
    /// <typeparam name="TReward">The reward type.</typeparam>
    /// <typeparam name="TTerminal">The terminal flag's type.</typeparam>
    /// <typeparam name="TParams">The params type.</typeparam>
    /// <param name="Initial">The env's <c>initial</c> for one key.</param>
    /// <param name="Transition">The env's <c>transition</c> for one state.</param>
    /// <param name="Observation">The env's <c>observation</c> for one state.</param>
    /// <param name="Reward">The env's <c>reward</c> for one transition.</param>
    /// <param name="Terminal">The env's <c>terminal</c> for one state.</param>
    /// <param name="StateInfo">The env's <c>state_info</c> for one state.</param>
    /// <param name="TransitionInfo">The env's <c>transition_info</c> for one transition.</param>
    /// <param name="TransitionKernel">
    ///     The transition over one leading axis as XLA's vmapped program computes it, or <see langword="null"/> when row by row
    ///     is that program. Used for one vmap only: a second one maps the single function row by row, unless
    ///     <paramref name="RefusesTwice"/> refuses it.
    /// </param>
    /// <param name="InitialKernel">
    ///     The initial states over one leading axis as XLA's vmapped program computes them, or <see langword="null"/> when row by
    ///     row is that program; one vmap only, as <paramref name="TransitionKernel"/>.
    /// </param>
    /// <param name="RefusesTwice">
    ///     Whether a function vmapped more than once raises <see cref="NotImplementedError"/>, given whether params are passed:
    ///     where XLA's two-level program places its values otherwise than row by row (measured, DR-137), or <see langword="null"/>
    ///     when no function refuses.
    /// </param>
    internal sealed record JaxRowFunctions<TState, TObs, TAct, TReward, TTerminal, TParams>(
        Func<object?, TParams?, TState> Initial,
        Func<TState, TAct, object?, TParams?, TState> Transition,
        Func<TState, object?, TParams?, TObs> Observation,
        Func<TState, TAct, TState, object?, TParams?, TReward> Reward,
        Func<TState, object?, TParams?, TTerminal> Terminal,
        Func<TState, TParams?, Info> StateInfo,
        Func<TState, TAct, TState, TParams?, Info> TransitionInfo,
        Func<TState, TAct, object?, TParams?, TState>? TransitionKernel,
        Func<object?, TParams?, TState>? InitialKernel = null,
        Func<JaxFunction, bool, bool>? RefusesTwice = null);

    /// <summary>Builds the batched functions of a JAX functional env (the shared part of every env's <see cref="IJaxVmappable.Vmap"/>).</summary>
    internal static class JaxVmapping {
        /// <summary>The <c>…Core</c> method each function slot starts bound to, by method name.</summary>
        private static readonly Dictionary<string, JaxFunction> CoreKinds = new(StringComparer.Ordinal) {
            ["InitialCore"] = JaxFunction.Initial,
            ["TransitionCore"] = JaxFunction.Transition,
            ["ObservationCore"] = JaxFunction.Observation,
            ["RewardCore"] = JaxFunction.Reward,
            ["TerminalCore"] = JaxFunction.Terminal,
            ["StateInfoCore"] = JaxFunction.StateInfo,
            ["TransitionInfoCore"] = JaxFunction.TransitionInfo,
        };

        /// <summary>
        ///     The batched form of <paramref name="function"/>: one leading axis for the env's own function (bound to its
        ///     <c>…Core</c> method, as built or after <see cref="Jax.Jit"/>), one more for a function this env already batched.
        /// </summary>
        /// <typeparam name="TState">The state type.</typeparam>
        /// <typeparam name="TObs">The observation type.</typeparam>
        /// <typeparam name="TAct">The action type.</typeparam>
        /// <typeparam name="TReward">The reward type.</typeparam>
        /// <typeparam name="TTerminal">The terminal flag's type.</typeparam>
        /// <typeparam name="TRenderState">The render state type.</typeparam>
        /// <typeparam name="TParams">The params type.</typeparam>
        /// <param name="env">The env.</param>
        /// <param name="function">The function in one of the env's slots.</param>
        /// <param name="builtIn">
        ///     The Gym.NET class whose functions <paramref name="rows"/> are (<c>typeof(PendulumFunctional)</c>, ...): a subclass's
        ///     override of a <c>…Core</c> method is not one of them, so it is not batched (its C# body is no JAX program, and
        ///     CartPole's batched transition would silently bypass it).
        /// </param>
        /// <param name="rows">The env's single-row functions.</param>
        /// <returns>The batched function, of the slot's delegate type, or <see langword="null"/> when the function is not the env's.</returns>
        /// <exception cref="ArgumentNullException">Thrown when an argument is <see langword="null"/>.</exception>
        internal static Delegate? Vmap<TState, TObs, TAct, TReward, TTerminal, TRenderState, TParams>(
            FuncEnv<TState, TObs, TAct, TReward, TTerminal, TRenderState, TParams> env, Delegate function, Type builtIn,
            JaxRowFunctions<TState, TObs, TAct, TReward, TTerminal, TParams> rows) {
            if (env is null)
                throw new ArgumentNullException(nameof(env));
            if (function is null)
                throw new ArgumentNullException(nameof(function));
            if (builtIn is null)
                throw new ArgumentNullException(nameof(builtIn));
            if (rows is null)
                throw new ArgumentNullException(nameof(rows));

            JaxFunction kind;
            int depth;
            // A delegate bound to a virtual …Core method reports the override it dispatches to: the class that declares it must
            // be the built-in class or one of its bases (FuncEnv's StateInfoCore and TransitionInfoCore), never a subclass.
            if (ReferenceEquals(function.Target, env) && CoreKinds.TryGetValue(function.Method.Name, out JaxFunction own)
                && function.Method.DeclaringType is { } declaring && declaring.IsAssignableFrom(builtIn)) {
                kind = own;
                depth = 1;
            } else if (function.Target is JaxVmapped<TState, TObs, TAct, TReward, TTerminal, TRenderState, TParams> earlier && ReferenceEquals(earlier.Env, env)) {
                kind = earlier.Kind;
                depth = earlier.Depth + 1;
            } else {
                return null;
            }

            var batched = new JaxVmapped<TState, TObs, TAct, TReward, TTerminal, TRenderState, TParams>(env, (IJaxVmappable)env, kind, depth, rows);
            return kind switch {
                JaxFunction.Initial => new FuncEnv<TState, TObs, TAct, TReward, TTerminal, TRenderState, TParams>.InitialFunction(batched.Initial),
                JaxFunction.Transition => new FuncEnv<TState, TObs, TAct, TReward, TTerminal, TRenderState, TParams>.TransitionFunction(batched.Transition),
                JaxFunction.Observation => new FuncEnv<TState, TObs, TAct, TReward, TTerminal, TRenderState, TParams>.ObservationFunction(batched.Observation),
                JaxFunction.Reward => new FuncEnv<TState, TObs, TAct, TReward, TTerminal, TRenderState, TParams>.RewardFunction(batched.Reward),
                JaxFunction.Terminal => new FuncEnv<TState, TObs, TAct, TReward, TTerminal, TRenderState, TParams>.TerminalFunction(batched.Terminal),
                JaxFunction.StateInfo => new FuncEnv<TState, TObs, TAct, TReward, TTerminal, TRenderState, TParams>.StateInfoFunction(batched.StateInfo),
                _ => new FuncEnv<TState, TObs, TAct, TReward, TTerminal, TRenderState, TParams>.TransitionInfoFunction(batched.TransitionInfo),
            };
        }
    }

    /// <summary>
    ///     One batched function of a JAX functional env: its kind, its number of leading batch axes, and the env's single-row
    ///     functions it maps. The delegate <see cref="JaxVmapping.Vmap"/> returns is bound to one of its methods, which is how a
    ///     second <see cref="Jax.Vmap"/> finds it.
    /// </summary>
    /// <typeparam name="TState">The state type.</typeparam>
    /// <typeparam name="TObs">The observation type.</typeparam>
    /// <typeparam name="TAct">The action type.</typeparam>
    /// <typeparam name="TReward">The reward type.</typeparam>
    /// <typeparam name="TTerminal">The terminal flag's type.</typeparam>
    /// <typeparam name="TRenderState">The render state type.</typeparam>
    /// <typeparam name="TParams">The params type.</typeparam>
    internal sealed class JaxVmapped<TState, TObs, TAct, TReward, TTerminal, TRenderState, TParams> : IJaxVmappedFunction {
        /// <summary>Creates a batched function.</summary>
        /// <param name="env">The env whose function it batches.</param>
        /// <param name="owner">The same env, as <see cref="IJaxVmappable"/>.</param>
        /// <param name="kind">Which function.</param>
        /// <param name="depth">The number of leading batch axes, 1 or more.</param>
        /// <param name="rows">The env's single-row functions.</param>
        internal JaxVmapped(FuncEnv<TState, TObs, TAct, TReward, TTerminal, TRenderState, TParams> env, IJaxVmappable owner, JaxFunction kind, int depth,
            JaxRowFunctions<TState, TObs, TAct, TReward, TTerminal, TParams> rows) {
            Env = env;
            Owner = owner;
            Kind = kind;
            Depth = depth;
            Rows = rows;
        }

        /// <summary>The env whose function this batches.</summary>
        internal FuncEnv<TState, TObs, TAct, TReward, TTerminal, TRenderState, TParams> Env { get; }

        /// <inheritdoc />
        public IJaxVmappable Owner { get; }

        /// <summary>Which function this is.</summary>
        internal JaxFunction Kind { get; }

        /// <summary>The number of leading batch axes: 1 after one vmap, 2 after two.</summary>
        internal int Depth { get; }

        /// <summary>The env's single-row functions.</summary>
        private JaxRowFunctions<TState, TObs, TAct, TReward, TTerminal, TParams> Rows { get; }

        /// <summary>
        ///     The batched <c>initial</c>: one state per key of <paramref name="rng"/>'s leading axes, row by row or through the
        ///     env's own batched program over one axis when it has one (CartPole's with params, DR-135).
        /// </summary>
        /// <param name="rng">The keys, a uint32 <c>(batch..., 2)</c> array.</param>
        /// <param name="params">The params, the same for every row (DR-135), or <c>default</c>.</param>
        /// <returns>The states, stacked.</returns>
        /// <exception cref="ValueError">Thrown when the keys cannot be mapped (no array, or too few axes).</exception>
        /// <exception cref="NotImplementedError">Thrown for a second vmap the env refuses (DR-137).</exception>
        internal TState Initial(object? rng, TParams? @params = default) {
            RefuseNested(JaxFunction.Initial, @params);
            if (Depth == 1 && Rows.InitialKernel is { } kernel)
                return kernel(rng, @params);
            return JaxBatch.MapRows(Depth, new[] { ("rng", rng) }, row => Rows.Initial(row[0], @params));
        }

        /// <summary>
        ///     The batched <c>transition</c>: row by row, or through the env's own batched program over one axis when it has one
        ///     (CartPole's, whose second vmap is refused, DR-137).
        /// </summary>
        /// <param name="state">The states.</param>
        /// <param name="action">The actions, one per row.</param>
        /// <param name="rng">The keys, one per row, or <see langword="null"/>.</param>
        /// <param name="params">The params, the same for every row (DR-135), or <c>default</c>.</param>
        /// <returns>The next states, stacked.</returns>
        /// <exception cref="ValueError">Thrown when the arguments cannot be mapped together.</exception>
        /// <exception cref="NotImplementedError">Thrown for a second vmap the env refuses (DR-137).</exception>
        internal TState Transition(TState state, TAct action, object? rng, TParams? @params = default) {
            RefuseNested(JaxFunction.Transition, @params);
            if (Depth == 1 && Rows.TransitionKernel is { } kernel)
                return kernel(state, action, rng, @params);
            return JaxBatch.MapRows(Depth, new[] { ("state", (object?)state), ("action", action), ("rng", rng) },
                row => Rows.Transition((TState)row[0]!, (TAct)row[1]!, row[2], @params));
        }

        /// <summary>The batched <c>observation</c>, row by row.</summary>
        /// <param name="state">The states.</param>
        /// <param name="rng">The keys, or <see langword="null"/>.</param>
        /// <param name="params">The params, the same for every row, or <c>default</c>.</param>
        /// <returns>The observations, stacked.</returns>
        /// <exception cref="ValueError">Thrown when the arguments cannot be mapped together.</exception>
        internal TObs Observation(TState state, object? rng, TParams? @params = default) =>
            JaxBatch.MapRows(Depth, new[] { ("state", (object?)state), ("rng", rng) }, row => Rows.Observation((TState)row[0]!, row[1], @params));

        /// <summary>The batched <c>reward</c>, row by row.</summary>
        /// <param name="state">The states before.</param>
        /// <param name="action">The actions.</param>
        /// <param name="nextState">The states after.</param>
        /// <param name="rng">The keys, or <see langword="null"/>.</param>
        /// <param name="params">The params, the same for every row, or <c>default</c>.</param>
        /// <returns>The rewards, stacked.</returns>
        /// <exception cref="ValueError">Thrown when the arguments cannot be mapped together.</exception>
        /// <exception cref="NotImplementedError">Thrown for a second vmap the env refuses (Pendulum's, DR-137).</exception>
        internal TReward Reward(TState state, TAct action, TState nextState, object? rng, TParams? @params = default) {
            RefuseNested(JaxFunction.Reward, @params);
            return JaxBatch.MapRows(Depth, new[] { ("state", (object?)state), ("action", action), ("next_state", nextState), ("rng", rng) },
                row => Rows.Reward((TState)row[0]!, (TAct)row[1]!, (TState)row[2]!, row[3], @params));
        }

        /// <summary>The batched <c>terminal</c>, row by row.</summary>
        /// <param name="state">The states.</param>
        /// <param name="rng">The keys, or <see langword="null"/>.</param>
        /// <param name="params">The params, the same for every row, or <c>default</c>.</param>
        /// <returns>The flags, stacked.</returns>
        /// <exception cref="ValueError">Thrown when the arguments cannot be mapped together.</exception>
        internal TTerminal Terminal(TState state, object? rng, TParams? @params = default) =>
            JaxBatch.MapRows(Depth, new[] { ("state", (object?)state), ("rng", rng) }, row => Rows.Terminal((TState)row[0]!, row[1], @params));

        /// <summary>The batched <c>state_info</c>: the infos stacked key by key (empty for the JAX envs).</summary>
        /// <param name="state">The states.</param>
        /// <param name="params">The params, or <c>default</c>.</param>
        /// <returns>A new info.</returns>
        /// <exception cref="ValueError">Thrown when the states cannot be mapped.</exception>
        internal Info StateInfo(TState state, TParams? @params = default) =>
            JaxBatch.MapRows(Depth, new[] { ("state", (object?)state) }, row => Rows.StateInfo((TState)row[0]!, @params));

        /// <summary>The batched <c>transition_info</c> (stored as <c>step_info</c>): the infos stacked key by key.</summary>
        /// <param name="state">The states before.</param>
        /// <param name="action">The actions.</param>
        /// <param name="nextState">The states after.</param>
        /// <param name="params">The params, or <c>default</c>.</param>
        /// <returns>A new info.</returns>
        /// <exception cref="ValueError">Thrown when the arguments cannot be mapped together.</exception>
        internal Info TransitionInfo(TState state, TAct action, TState nextState, TParams? @params = default) =>
            JaxBatch.MapRows(Depth, new[] { ("state", (object?)state), ("action", action), ("next_state", nextState) },
                row => Rows.TransitionInfo((TState)row[0]!, (TAct)row[1]!, (TState)row[2]!, @params));

        /// <summary>
        ///     Refuses a function vmapped more than once where the env says XLA's two-level program places its values otherwise
        ///     than row by row (DR-137): raising rather than returning numbers that differ from Gymnasium's in the last bits.
        /// </summary>
        /// <param name="kind">The function.</param>
        /// <param name="params">The params passed, or <c>default</c>.</param>
        /// <exception cref="NotImplementedError">Thrown when the env refuses the function at this depth.</exception>
        private void RefuseNested(JaxFunction kind, TParams? @params) {
            bool withParams = @params is not null;
            if (Depth > 1 && Rows.RefusesTwice?.Invoke(kind, withParams) == true)
                throw new NotImplementedError($"{Env.GetType().Name}'s {PythonName(kind)} vmapped twice{(withParams ? " with params" : "")}: XLA's two-level program is not reproduced; vmap once over the flattened batch.");
        }

        /// <summary>A function's Python name, for the refusal's text.</summary>
        /// <param name="kind">The function.</param>
        /// <returns>Gymnasium's name of it.</returns>
        private static string PythonName(JaxFunction kind) => kind switch {
            JaxFunction.Initial => "initial",
            JaxFunction.Transition => "transition",
            JaxFunction.Observation => "observation",
            JaxFunction.Reward => "reward",
            JaxFunction.Terminal => "terminal",
            JaxFunction.StateInfo => "state_info",
            _ => "transition_info",
        };
    }

    /// <summary>
    ///     Mapping a single-row function over leading axes, as <c>jax.vmap</c> maps a function's pytree arguments: arrays and
    ///     tuple records of arrays are mapped (each array over its leading axes), <see langword="null"/> is <c>None</c> and passes
    ///     through, and the results are stacked into the same structure.
    /// </summary>
    internal static class JaxBatch {
        /// <summary>
        ///     Validates the mapped arguments and returns the leading shape they share: every array of every argument must have
        ///     <paramref name="depth"/> axes or more, with the same sizes there.
        /// </summary>
        /// <param name="depth">The number of leading axes mapped.</param>
        /// <param name="mapped">The arguments by name; <see langword="null"/> ones are not mapped.</param>
        /// <returns>The shared leading shape.</returns>
        /// <exception cref="ValueError">
        ///     Thrown (Gym.NET's texts, DR-136) for an argument with too few axes or one that is not an array, for leading sizes
        ///     that differ, and when no argument holds an array.
        /// </exception>
        internal static long[] LeadingShape(int depth, (string Name, object? Value)[] mapped) {
            long[]? leading = null;
            string? first = null;
            foreach ((string name, object? value) in mapped) {
                foreach (NDArray leaf in Leaves(value, name)) {
                    long[] shape = leaf.shape;
                    if (shape.Length < depth)
                        throw new ValueError($"vmap maps every argument over {(depth == 1 ? "its leading axis" : $"its {depth} leading axes")}, and {name} has shape {JaxArray.PyShape(shape)}.");
                    long[] own = shape.Take(depth).ToArray();
                    if (leading is null) {
                        leading = own;
                        first = name;
                    } else if (!leading.SequenceEqual(own)) {
                        throw new ValueError($"vmap maps every argument over the same leading axes, and {first} has {JaxArray.PyShape(leading)} where {name} has {JaxArray.PyShape(own)}.");
                    }
                }
            }

            return leading ?? throw new ValueError("vmap needs an array argument to map over, and every argument is None.");
        }

        /// <summary>
        ///     Maps a single-row function over the arguments' leading axes and stacks the results: an empty batch runs the
        ///     function once on zero rows to learn the results' shapes, as JAX's tracing does, and returns empty arrays of them.
        /// </summary>
        /// <typeparam name="TOut">The result type: an array, a tuple record of arrays, or an <see cref="Info"/>.</typeparam>
        /// <param name="depth">The number of leading axes mapped.</param>
        /// <param name="mapped">The arguments by name, in the function's order.</param>
        /// <param name="row">The function, given each row's arguments in the same order.</param>
        /// <returns>The stacked results, new arrays the caller owns.</returns>
        /// <exception cref="ValueError">Thrown when the arguments cannot be mapped together.</exception>
        internal static TOut MapRows<TOut>(int depth, (string Name, object? Value)[] mapped, Func<object?[], TOut> row) {
            long[] leading = LeadingShape(depth, mapped);
            long count = leading.Aggregate(1L, (p, d) => p * d);
            // Each argument flattened to (count, rest...), so a row is one index whatever the depth.
            NDArray[]?[] flat = mapped.Select(m => m.Value is null ? null : Leaves(m.Value, m.Name).Select(leaf => Flatten(leaf, depth, count)).ToArray()).ToArray();
            try {
                if (count == 0)
                    return Empty(leading, mapped, flat, row);

                var results = new List<TOut>((int)count);
                try {
                    for (long r = 0; r < count; r++) {
                        object?[] args = RowArguments(mapped, flat, r);
                        try {
                            results.Add(row(args));
                        } finally {
                            ReleaseAll(args);
                        }
                    }

                    return Stack(results, leading);
                } finally {
                    foreach (TOut result in results)
                        Release(result);
                }
            } finally {
                foreach (NDArray[]? leaves in flat)
                    if (leaves is not null)
                        foreach (NDArray leaf in leaves)
                            leaf.Dispose();
            }
        }

        /// <summary>
        ///     JAX's <c>array.at[rows].set(values)</c> on the leading axis, as the vector envs' autoreset builds the next state
        ///     from the state before the step: a new array equal to <paramref name="array"/> with the given rows replaced by
        ///     <paramref name="values"/>' rows in order, converted to the array's dtype as JAX's scatter converts them.
        /// </summary>
        /// <param name="array">The array, with at least one axis; not modified.</param>
        /// <param name="rows">The rows to replace, each within the leading axis.</param>
        /// <param name="values">One row per index, of the array's row shape.</param>
        /// <returns>The new array, which the caller owns.</returns>
        /// <exception cref="ArgumentNullException">Thrown when an argument is <see langword="null"/>.</exception>
        /// <remarks>
        ///     Footgun: Gymnasium's <c>state.at</c> exists only on a JAX array, so a NumPy array assigned to its vector env's
        ///     <c>state</c> raises <c>AttributeError</c> at a reset step; Gym.NET's arrays are one kind, and the rows are set in
        ///     the assigned array's dtype.
        /// </remarks>
        internal static NDArray AtSet(NDArray array, int[] rows, NDArray values) {
            if (array is null)
                throw new ArgumentNullException(nameof(array));
            if (rows is null)
                throw new ArgumentNullException(nameof(rows));
            if (values is null)
                throw new ArgumentNullException(nameof(values));
            NDArray result = array.copy();
            try {
                using NDArray converted = values.astype(array.dtype);
                for (int j = 0; j < rows.Length; j++) {
                    using NDArray row = converted[j];
                    result[rows[j]] = row;
                }

                return result;
            } catch {
                // The copy never reached the caller: it is this call's to release.
                result.Dispose();
                throw;
            }
        }

        /// <summary>The arrays of an argument: itself for an array, its items for a tuple record of arrays, none for <see langword="null"/>.</summary>
        /// <param name="value">The argument.</param>
        /// <param name="name">Its name, for the error.</param>
        /// <returns>The arrays.</returns>
        /// <exception cref="ValueError">Thrown for a value that is no array and holds none (a 0-d value vmap cannot map).</exception>
        internal static IReadOnlyList<NDArray> Leaves(object? value, string name) {
            switch (value) {
                case null:
                    return Array.Empty<NDArray>();
                case NDArray array:
                    return new[] { array };
                case ITuple tuple:
                    var leaves = new NDArray[tuple.Length];
                    for (int i = 0; i < tuple.Length; i++)
                        leaves[i] = tuple[i] as NDArray ?? throw new ValueError($"vmap maps arrays, and {name}'s item {i} is {tuple[i]?.GetType().Name ?? "None"}.");
                    return leaves;
                default:
                    throw new ValueError($"vmap maps arrays, and {name} is a {value.GetType().Name} with no axis to map.");
            }
        }

        /// <summary>An array's leading axes merged into one, as a new array the caller owns.</summary>
        /// <param name="leaf">The array.</param>
        /// <param name="depth">The number of leading axes.</param>
        /// <param name="count">Their product.</param>
        /// <returns>The <c>(count, rest...)</c> copy.</returns>
        private static NDArray Flatten(NDArray leaf, int depth, long count) {
            long[] shape = new[] { count }.Concat(leaf.shape.Skip(depth)).ToArray();
            // reshape may view the argument's buffer: the copy is this mapping's own, released when the mapping ends.
            using NDArray view = leaf.reshape(new Shape(shape));
            return view.copy();
        }

        /// <summary>One row's arguments: each array's row <paramref name="r"/> copied, a record rebuilt from its arrays' rows.</summary>
        /// <param name="mapped">The arguments.</param>
        /// <param name="flat">Their flattened arrays.</param>
        /// <param name="r">The row.</param>
        /// <returns>The row's arguments, which the caller releases.</returns>
        private static object?[] RowArguments((string Name, object? Value)[] mapped, NDArray[]?[] flat, long r) {
            var args = new object?[mapped.Length];
            for (int i = 0; i < mapped.Length; i++) {
                if (flat[i] is not { } leaves) {
                    args[i] = null;
                    continue;
                }

                var rows = new NDArray[leaves.Length];
                for (int j = 0; j < leaves.Length; j++) {
                    using NDArray view = leaves[j][(int)r];
                    rows[j] = view.copy();
                }

                args[i] = Rebuild(mapped[i].Value!, rows);
            }

            return args;
        }

        /// <summary>A value of <paramref name="template"/>'s structure over new arrays: the array itself, or a new tuple record of them.</summary>
        /// <param name="template">An argument or a result of the structure wanted.</param>
        /// <param name="leaves">The arrays.</param>
        /// <returns>The value.</returns>
        private static object Rebuild(object template, NDArray[] leaves) =>
            template is NDArray ? leaves[0] : Activator.CreateInstance(template.GetType(), leaves.Cast<object>().ToArray())!;

        /// <summary>The results stacked over the rows and given the leading shape: a new array, record or info.</summary>
        /// <typeparam name="TOut">The result type.</typeparam>
        /// <param name="results">One result per row, at least one.</param>
        /// <param name="leading">The leading shape.</param>
        /// <returns>The stacked result, new arrays the caller owns.</returns>
        private static TOut Stack<TOut>(List<TOut> results, long[] leading) {
            if (results[0] is Info firstInfo) {
                var info = new Info();
                foreach (string key in firstInfo.Keys)
                    info[key] = firstInfo[key] is NDArray ? StackLeaf(results.Select(r => (NDArray)((Info)(object)r!)[key]!).ToArray(), leading) : firstInfo[key];
                return (TOut)(object)info;
            }

            IReadOnlyList<NDArray> firstLeaves = Leaves(results[0], "the result");
            var stacked = new NDArray[firstLeaves.Count];
            for (int j = 0; j < stacked.Length; j++) {
                int leaf = j;
                stacked[j] = StackLeaf(results.Select(r => Leaves(r, "the result")[leaf]).ToArray(), leading);
            }

            return (TOut)Rebuild(results[0]!, stacked);
        }

        /// <summary>One array per row stacked into <c>(leading..., row shape...)</c>, a new array.</summary>
        /// <param name="rows">The rows' arrays.</param>
        /// <param name="leading">The leading shape.</param>
        /// <returns>The stacked array.</returns>
        private static NDArray StackLeaf(NDArray[] rows, long[] leading) {
            NDArray stacked = np.stack(rows);
            if (leading.Length == 1)
                return stacked;
            using (stacked) {
                using NDArray view = stacked.reshape(new Shape(leading.Concat(rows[0].shape).ToArray()));
                return view.copy();
            }
        }

        /// <summary>
        ///     The results of an empty batch: the function runs once on zero-filled rows of the arguments' row shapes (its shape
        ///     errors surface as JAX's tracing raises them), and each result array becomes an empty one of
        ///     <c>(leading..., its shape...)</c> and dtype.
        /// </summary>
        /// <typeparam name="TOut">The result type.</typeparam>
        /// <param name="leading">The leading shape, holding a 0.</param>
        /// <param name="mapped">The arguments.</param>
        /// <param name="flat">Their flattened arrays.</param>
        /// <param name="row">The function.</param>
        /// <returns>The empty results.</returns>
        private static TOut Empty<TOut>(long[] leading, (string Name, object? Value)[] mapped, NDArray[]?[] flat, Func<object?[], TOut> row) {
            var args = new object?[mapped.Length];
            for (int i = 0; i < mapped.Length; i++)
                args[i] = flat[i] is { } leaves ? Rebuild(mapped[i].Value!, leaves.Select(l => np.zeros(new Shape(l.shape.Skip(1).ToArray()), l.dtype)).ToArray()) : null;
            TOut template;
            try {
                template = row(args);
            } finally {
                ReleaseAll(args);
            }

            try {
                if (template is Info info) {
                    // An info's arrays become empty batches too; its other values pass through, as stacking would keep them.
                    var empty = new Info();
                    foreach (KeyValuePair<string, object?> entry in info)
                        empty[entry.Key] = entry.Value is NDArray array ? np.zeros(new Shape(leading.Concat(array.shape).ToArray()), array.dtype) : entry.Value;
                    return (TOut)(object)empty;
                }

                NDArray[] empties = Leaves(template, "the result").Select(l => np.zeros(new Shape(leading.Concat(l.shape).ToArray()), l.dtype)).ToArray();
                return (TOut)Rebuild(template!, empties);
            } finally {
                Release(template);
            }
        }

        /// <summary>Releases every array a row's arguments hold.</summary>
        /// <param name="args">The arguments.</param>
        private static void ReleaseAll(object?[] args) {
            foreach (object? arg in args)
                Release(arg);
        }

        /// <summary>Releases an array or a disposable record of arrays that this mapping created.</summary>
        /// <param name="value">The value.</param>
        private static void Release(object? value) {
            switch (value) {
                case NDArray array:
                    array.Dispose();
                    break;
                case IDisposable disposable:
                    disposable.Dispose();
                    break;
            }
        }
    }
}
