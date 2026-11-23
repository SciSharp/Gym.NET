#nullable enable
using Gym.Environments.Envs.Tabular;
using Gym.Experimental.Functional;

namespace Gym.Environments.Envs {
    /// <summary>
    ///     JAX's two function transformations as Gymnasium applies them to its JAX functional envs, for
    ///     <c>FuncEnv.Transform</c>: <c>env.Transform(Jax.Jit)</c> and <c>env.Transform(Jax.Vmap)</c> read as Python's
    ///     <c>env.transform(jax.jit)</c> and <c>env.transform(jax.vmap)</c> (DR-134). They work on Gym.NET's JAX functional envs:
    ///     <see cref="Phys2d.CartPoleFunctional"/>, <see cref="Phys2d.PendulumFunctional"/>,
    ///     <see cref="CliffWalkingFunctional"/> and <see cref="BlackjackFunctional"/>.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     The functional envs' functions compute what Gymnasium's jitted functions return (XLA's arithmetic is written into
    ///     them), so <see cref="Jit"/> leaves them as they are; <see cref="Vmap"/> batches them, as Gymnasium's vector envs
    ///     batch theirs (and Gym.NET's: <see cref="Phys2d.CartPoleJaxVectorEnv"/> applies both). Either order gives the same
    ///     numbers, as it does in JAX (measured).
    ///     </para>
    ///     <para>
    ///     Footguns of <see cref="Vmap"/>:
    ///     </para>
    ///     <list type="bullet">
    ///         <item>Every array argument is mapped over its leading axis, keys included (a uint32 <c>(n, 2)</c> array); <c>None</c>
    ///         passes through. A batch whose arguments disagree in their leading sizes raises <c>ValueError</c> with Gym.NET's own
    ///         text, where JAX's lists every argument's type (DR-136).</item>
    ///         <item>Params given to a batched function apply to every row (DR-135), a Gym.NET extension: Gymnasium raises for a
    ///         params instance and only takes per-env params (an array in every field). The numbers equal Gymnasium's per-env
    ///         params of equal values, CartPole's included, whose batched transition and <c>initial</c> follow size rules
    ///         measured on the reference CPU (AVX2 and FMA, no AVX-512); another CPU's XLA can place them otherwise.</item>
    ///         <item>A second <see cref="Vmap"/> batches over two leading axes where row by row is exact; CartPole's transition,
    ///         CartPole's <c>initial</c> with params and Pendulum's reward raise <c>NotImplementedError</c> when called twice
    ///         vmapped, since XLA's two-level programs place their values otherwise (measured, DR-137).</item>
    ///         <item>Only these envs' own functions can be batched: a function of another <c>FuncEnv</c>, one assigned over a
    ///         JAX env's, or a subclass's override of one, raises <c>TypeError</c> (JAX's vmap needs functions written in
    ///         JAX).</item>
    ///         <item>A batch is computed row by row: no speed gain over calling the function per row.</item>
    ///     </list>
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/functional_jax_env.py#L153">gymnasium/envs/functional_jax_env.py (transform(jax.vmap))</see>.</para>
    /// </remarks>
    public static class Jax {
        /// <summary>
        ///     <c>jax.jit</c>: the identity on the JAX functional envs, whose functions already return the jitted program's
        ///     results. Applying it still does what Gymnasium's call does to the env's attributes (<c>step_info</c> appears).
        /// </summary>
        public static IFunctionTransform Jit => JaxJit.Instance;

        /// <summary>
        ///     <c>jax.vmap</c>: each function of a JAX functional env batched over a leading axis, bit for bit as Gymnasium's vmapped
        ///     function returns it on JAX 0.12.1 (see the class's footguns).
        /// </summary>
        public static IFunctionTransform Vmap => JaxVmap.Instance;
    }
}
