#nullable enable
using System;

namespace Gym.Utils {
    /// <summary>
    ///     Asks Gym.NET's source generator for an options record (DR-34): on a <c>partial</c> env or wrapper class it writes a
    ///     <c>&lt;Class&gt;Options</c> record with one property per parameter of the public constructor <c>make</c> binds to (a
    ///     wrapper's <c>env</c> excepted), its <see cref="IGymOptions.ToKwargs"/>, and a constructor of the class that takes
    ///     the record. <c>Gymnasium.Make("CartPole-v1", new CartPoleEnvOptions { RenderMode = "rgb_array" })</c> is then
    ///     checked by the compiler where a dictionary of kwargs is not.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     The record follows the constructor on every build, so it cannot drift from it. Only the properties that are set
    ///     become kwargs: the registered spec's values and the constructor's defaults stand for the others. A class that is
    ///     not <c>partial</c> fails to compile (CS0260), as the generator adds the constructor to it.
    ///     </para>
    ///     <para>
    ///     Every record derives from <see cref="Envs.EnvOptions"/> (DR-117). On a wrapper (a class implementing
    ///     <see cref="Envs.IWrapper"/> whose constructor takes <c>env</c>) it derives from <see cref="Envs.WrapperOptions"/>
    ///     and names the class, so the record also wraps any env in it, closed over that env's types:
    ///     <c>Gymnasium.Make(id, wrappers: [new MyWrapperOptions { ... }])</c> or <c>env.Wrap(...)</c>. Declare the class at
    ///     namespace level: the generator writes the record beside it.
    ///     </para>
    /// </remarks>
    [AttributeUsage(AttributeTargets.Class, AllowMultiple = false, Inherited = false)]
    public sealed class GymOptionsAttribute : Attribute { }

    /// <summary>
    ///     Makes a <c>partial</c> positional record a Python tuple (DR-13): the generator writes implicit conversions to and from
    ///     <see langword="object"/>?[] (Gym.NET's tuple, what a <c>Tuple</c> space samples), Python's <c>==</c> member by member,
    ///     and Python's <c>repr</c>, <c>(1, 2)</c>. <c>[GymTuple] public partial record BlackjackObservation(NDArray PlayerSum,
    ///     NDArray DealerCard, NDArray UsableAce);</c> reads a Blackjack observation by name.
    /// </summary>
    /// <remarks>
    ///     The conversions share the members' values (arrays are not copied). Equality is Python's, not the record's:
    ///     arrays compare by value, so the hash is the member count, the only thing equal records always share. The record
    ///     also implements <see cref="System.Runtime.CompilerServices.ITuple"/>, so code that holds it as an
    ///     <see langword="object"/> (a <c>Tuple</c> space's membership, the env checker, <c>PyEquality</c>) reads it as the
    ///     tuple it stands for.
    /// </remarks>
    [AttributeUsage(AttributeTargets.Class, AllowMultiple = false, Inherited = false)]
    public sealed class GymTupleAttribute : Attribute { }

    /// <summary>
    ///     Makes a <c>partial</c> positional record a Python dict (DR-13): the generator writes implicit conversions to and from
    ///     <c>Info</c> (what a <c>Dict</c> space samples), keyed by each member's Python name (<c>[PyName]</c>, else its
    ///     snake_case), Python's <c>==</c> and <c>repr</c>.
    /// </summary>
    /// <remarks>Converting from a dict without one of the keys raises <see cref="NumSharp.KeyError"/>, as Python's indexing does.</remarks>
    [AttributeUsage(AttributeTargets.Class, AllowMultiple = false, Inherited = false)]
    public sealed class GymDictAttribute : Attribute { }
}
