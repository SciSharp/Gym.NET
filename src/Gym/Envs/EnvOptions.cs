#nullable enable
using System;
using System.Linq;
using System.Text;
using Gym.Utils;
using NumSharp;

namespace Gym.Envs {
    /// <summary>
    ///     The common base of every generated <c>&lt;Class&gt;Options</c> record (DR-34, DR-117): an env's
    ///     (<c>CartPoleEnvOptions</c>), a vector env's (<c>CartPoleVectorEnvOptions</c>) and, through
    ///     <see cref="WrapperOptions"/>, a wrapper's (<c>RecordEpisodeStatisticsOptions</c>). One type for all of them, so an
    ///     API can take an options record as such instead of as an <see cref="object"/>.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     A record holds keyword arguments and nothing else: <see cref="ToKwargs"/> returns only the properties that were set,
    ///     by Python name, so a registered spec's kwargs and a constructor's defaults stay in force for the rest. <c>Make</c>
    ///     takes one as its <c>kwargs</c> (<c>new CartPoleEnvOptions { RenderMode = "rgb_array" }</c>), and the class it
    ///     describes has a generated constructor that takes it.
    ///     </para>
    ///     <para>
    ///     The records come from the generator (<c>[GymOptions]</c> on the class); derive by hand only from
    ///     <see cref="WrapperOptions"/>, or use <see cref="WrapperOptions.Of"/>. A hand-written record must keep
    ///     <see cref="ToKwargs"/>'s contract: a new dict on every call, keyed by Python names, never holding <c>env</c>.
    ///     </para>
    /// </remarks>
    public abstract record EnvOptions : IGymOptions {
        /// <summary>
        ///     The set properties as keyword arguments by Python name, in the constructor's order: what <c>Make</c> passes over
        ///     the spec's kwargs, or what a wrapper is built with. A property left unset is absent, so the default applies.
        /// </summary>
        /// <returns>A new dict the caller owns; its values are the record's own, shared rather than copied.</returns>
        public abstract Info ToKwargs();
    }

    /// <summary>
    ///     A wrapper to apply, with its constructor's arguments (DR-117): the base of every wrapper's generated options record
    ///     (<c>new RecordEpisodeStatisticsOptions { BufferLength = 50 }</c>) and of <see cref="Of"/>'s. It is how
    ///     <c>Gymnasium.Make(..., wrappers: [...])</c> and <see cref="EnvExtensions.Wrap"/> wrap an <see cref="IEnv"/> whose
    ///     observation and action types are known only at run time: the wrapper class is closed over the types of the env it
    ///     wraps, the way <c>make</c> closes its own <c>TimeLimit</c>, so a Blackjack env (<c>Env&lt;object?[], NDArray&gt;</c>)
    ///     gets a <c>RecordEpisodeStatistics&lt;object?[], NDArray&gt;</c> without a cast or a guess.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     The record names the class and holds the arguments; nothing is built until it wraps an env, so one record can wrap
    ///     many envs, and each wrap builds a new wrapper from <see cref="EnvOptions.ToKwargs"/>. A wrapper that keeps an argument (a
    ///     delegate, a video writer) receives the record's own object each time: share such a record between envs only when
    ///     the object tolerates being shared.
    ///     </para>
    ///     <para>
    ///     The typed path stays: <c>new RecordEpisodeStatistics&lt;NDArray, NDArray&gt;(env)</c> over an
    ///     <c>Env&lt;NDArray, NDArray&gt;</c> gives the typed wrapper and its own members, which a wrapped <see cref="IEnv"/>
    ///     reaches only through the attribute protocol (<c>GetWrapperAttr</c>) or a cast.
    ///     </para>
    /// </remarks>
    public abstract record WrapperOptions : EnvOptions {
        /// <summary>
        ///     The wrapper class these options build. A generic class is its definition (<c>typeof(RecordEpisodeStatistics&lt;,&gt;)</c>),
        ///     closed when it wraps an env over the types that env and the arguments imply; a closed or non-generic class is
        ///     used as it is, so it refuses an env of other types.
        /// </summary>
        public abstract Type WrapperType { get; }

        /// <summary>
        ///     Options for any wrapper class, with its arguments by Python name: the way to wrap with a class that has no
        ///     generated record (<c>Autoreset</c>, <c>PassiveEnvChecker</c>, a class of your own without <c>[GymOptions]</c>),
        ///     or to pass arguments the way <c>Make</c>'s kwargs take them. The compiler checks neither the names nor the types
        ///     here; the wrap does, with Python's <c>__init__()</c> messages.
        /// </summary>
        /// <param name="wrapperType">
        ///     The wrapper class: a generic class's definition (<c>typeof(MyWrapper&lt;,&gt;)</c>) to close over each env's
        ///     types, or a closed or non-generic class.
        /// </param>
        /// <param name="kwargs">
        ///     The constructor's other arguments, as <c>Make</c>'s kwargs take them: a dictionary, an anonymous object
        ///     (<c>new { buffer_length = 50 }</c>) or an options record; <see langword="null"/> for none. Read once, here: a
        ///     dictionary changed later does not change the options.
        /// </param>
        /// <returns>Options whose <see cref="WrapperType"/> is <paramref name="wrapperType"/>; they compare by class and by Python's equality of the arguments.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="wrapperType"/> is <see langword="null"/>.</exception>
        /// <exception cref="TypeError">
        ///     Thrown when the class is not an env (<c>X is not an env, so it cannot wrap one</c>), is abstract or an interface
        ///     (<c>Can't instantiate abstract class X</c>), or when <paramref name="kwargs"/> names <c>env</c> (<c>X() got
        ///     multiple values for keyword argument 'env'</c>) or is no mapping (<c>argument after ** must be a mapping, not
        ///     int</c>).
        /// </exception>
        /// <exception cref="ArgumentOutOfRangeException">Thrown for a string-valued enum argument outside its declared values (<c>(RenderMode)99</c>).</exception>
        public static WrapperOptions Of(Type wrapperType, object? kwargs = null) {
            if (wrapperType is null)
                throw new ArgumentNullException(nameof(wrapperType));
            string name = PyAttributes.PyTypeName(wrapperType);
            // Refused here, where the list is written, rather than at make, after an env was already built and disposed.
            if (!wrapperType.GetInterfaces().Contains(typeof(IEnv)) && wrapperType != typeof(IEnv))
                throw new TypeError($"{name} is not an env, so it cannot wrap one");
            if (wrapperType.IsAbstract || wrapperType.IsInterface)
                throw new TypeError($"Can't instantiate abstract class {name}");

            Info arguments = PyKwargs.From(kwargs);
            if (arguments.ContainsKey("env"))
                throw new TypeError($"{name}() got multiple values for keyword argument 'env'");
            return new ClassAndKwargs(wrapperType, arguments);
        }

        /// <summary>
        ///     Leaves <see cref="WrapperType"/> out of a record's <c>ToString</c>: the class shows in the record's own name
        ///     (<c>RecordEpisodeStatisticsOptions { BufferLength = 50 }</c>), and a generic definition prints as
        ///     <c>RecordEpisodeStatistics`2[TObs,TAct]</c>, which only adds noise.
        /// </summary>
        /// <param name="builder">The text being built; nothing is appended.</param>
        /// <returns><see langword="false"/>: no member was printed, so the record's own members follow without a separator.</returns>
        protected override bool PrintMembers(StringBuilder builder) => false;

        /// <summary>
        ///     What <see cref="Of"/> returns: a class and the arguments read from the caller's kwargs. Compared by class and by
        ///     Python's equality of the arguments (<see cref="Info.PyEquals"/>), since <see cref="Info"/> itself compares by
        ///     reference (DR-92).
        /// </summary>
        private sealed record ClassAndKwargs : WrapperOptions {
            /// <summary>The arguments, owned by this record and never handed out: <see cref="ToKwargs"/> returns copies.</summary>
            private readonly Info _kwargs;

            /// <summary>Holds the class and the arguments <see cref="Of"/> checked.</summary>
            /// <param name="wrapperType">The wrapper class.</param>
            /// <param name="kwargs">The arguments by Python name; the record keeps this dict.</param>
            internal ClassAndKwargs(Type wrapperType, Info kwargs) {
                WrapperType = wrapperType;
                _kwargs = kwargs;
            }

            /// <summary>The class <see cref="Of"/> was given.</summary>
            public override Type WrapperType { get; }

            /// <summary>A copy of the arguments, so a wrapper's own changes to its dict never reach the next wrap.</summary>
            /// <returns>A new dict the caller owns; the values are shared.</returns>
            public override Info ToKwargs() => new(_kwargs);

            /// <summary>The same class and arguments equal under Python's <c>==</c>.</summary>
            /// <param name="other">The other options, or <see langword="null"/>.</param>
            /// <returns><see langword="true"/> when both match.</returns>
            public bool Equals(ClassAndKwargs? other) =>
                other is not null && WrapperType == other.WrapperType && _kwargs.PyEquals(other._kwargs);

            /// <summary>A hash consistent with <see cref="Equals(ClassAndKwargs)"/>: the class and the number of arguments.</summary>
            /// <returns>The hash.</returns>
            public override int GetHashCode() => HashCode.Combine(WrapperType, _kwargs.Count);

            /// <summary>The call that made it: <c>WrapperOptions.Of(TimeAwareObservation, {'flatten': False})</c>.</summary>
            /// <returns>The text.</returns>
            public override string ToString() => $"WrapperOptions.Of({PyAttributes.PyTypeName(WrapperType)}, {PyBuiltins.Repr(_kwargs)})";
        }
    }
}
