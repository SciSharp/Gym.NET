#nullable enable
using System;
using Gym.Experimental.Functional;

namespace Gym.Environments.Envs.Tabular {
    /// <summary>
    ///     <c>jax.jit</c> as the tabular JAX envs pass it to <c>FuncEnv.Transform</c> (Gymnasium's <c>env.transform(jax.jit)</c>,
    ///     DR-121): the identity, because the functional envs' functions already compute what Gymnasium's jitted functions
    ///     return (jit's argument conversion and XLA's arithmetic are written into them, DR-123). Applying it still does what
    ///     Gymnasium's call does to the env's attributes: the functions stay in their slots and <c>step_info</c> appears.
    /// </summary>
    /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/experimental/functional.py#L102">gymnasium/experimental/functional.py (transform)</see>.</remarks>
    internal sealed class JaxJit : IFunctionTransform {
        /// <summary>The one instance; the transform holds no state.</summary>
        internal static JaxJit Instance { get; } = new();

        /// <summary>Creates the transform; use <see cref="Instance"/>.</summary>
        private JaxJit() { }

        /// <summary>Returns the function unchanged: its result is already the jitted one's.</summary>
        /// <typeparam name="TDelegate">The function's delegate type.</typeparam>
        /// <param name="function">The function.</param>
        /// <returns><paramref name="function"/> itself.</returns>
        public TDelegate Apply<TDelegate>(TDelegate function) where TDelegate : Delegate => function;
    }
}
