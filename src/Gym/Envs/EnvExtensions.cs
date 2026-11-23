#nullable enable
using System;
using Gym.Envs.Registration;
using Gym.Utils;
using NumSharp;

namespace Gym.Envs {
    /// <summary>
    ///     What any <see cref="IEnv"/> can do without its observation and action types being known (DR-118):
    ///     <see cref="Wrap"/>, Python's <c>env = Wrapper(env, **kwargs)</c>.
    /// </summary>
    public static class EnvExtensions {
        /// <summary>
        ///     Wraps <paramref name="env"/> in the wrapper <paramref name="wrapper"/> describes, the wrapper class closed over
        ///     the env's own observation and action types: Python's <c>env = Wrapper(env, **kwargs)</c> for an env from the
        ///     untyped <c>Make</c>, a spec, a vector env or <c>new</c>. <c>Make</c> applies its <c>wrappers</c> list the same way.
        ///     Chain it to wrap again: <c>env.Wrap(new NormalizeObservationOptions()).Wrap(new RecordEpisodeStatisticsOptions())</c>.
        /// </summary>
        /// <param name="env">The env to wrap, any env or wrapper.</param>
        /// <param name="wrapper">
        ///     The wrapper and its arguments: a wrapper's generated options record (<c>new RecordEpisodeStatisticsOptions {
        ///     BufferLength = 50 }</c>) or <see cref="WrapperOptions.Of"/>.
        /// </param>
        /// <returns>
        ///     The new wrapper, which owns <paramref name="env"/>: disposing it disposes the env beneath, so dispose the
        ///     returned env and not <paramref name="env"/>. Its <see cref="IEnv.Spec"/> records the wrapper when the wrapper
        ///     records its arguments, so <c>Make(wrapped.Spec)</c> builds the same stack again.
        /// </returns>
        /// <exception cref="TypeError">
        ///     Thrown when <paramref name="env"/> is <see langword="null"/> (Gymnasium's <c>Expected env to be a
        ///     `gymnasium.Env` but got &lt;class 'NoneType'&gt;</c>); when the arguments do not bind (<c>X.__init__() got an
        ///     unexpected keyword argument 'y'</c>, a missing required one, a value of the wrong type); when the class cannot be
        ///     closed over the env's types (a closed class of other types, a constraint the types do not meet); or when the
        ///     class is not an env.
        /// </exception>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="wrapper"/> is <see langword="null"/>.</exception>
        /// <exception cref="Exception">
        ///     Whatever the wrapper's constructor raises for this env, as it raises it: <c>RecordVideo</c>'s
        ///     <see cref="ValueError"/> for an env that renders no images, <c>NormalizeObservation</c>'s for a non-positive
        ///     epsilon, ...
        /// </exception>
        /// <remarks>
        ///     When the wrap fails, <paramref name="env"/> stays the caller's and is not disposed, so it can still be used or
        ///     wrapped otherwise; in a chain (<c>Make(...).Wrap(a).Wrap(b)</c>) that means a failing <c>b</c> leaves
        ///     <c>a</c>'s stack undisposed, which <c>Make(..., wrappers: [a, b])</c> disposes for you.
        /// </remarks>
        public static IEnv Wrap(this IEnv env, WrapperOptions wrapper) {
            // Gymnasium's own refusal of a missing env (Wrapper.__init__), raised before the class is closed: with a null env
            // the type arguments could not be inferred, and that message would hide the real mistake.
            if (env is null)
                throw new TypeError($"Expected env to be a `gymnasium.Env` but got {PyBuiltins.TypeRepr(null)}");
            if (wrapper is null)
                throw new ArgumentNullException(nameof(wrapper));
            return EnvRegistry.Wrap(wrapper.WrapperType, env, wrapper.ToKwargs());
        }
    }
}
