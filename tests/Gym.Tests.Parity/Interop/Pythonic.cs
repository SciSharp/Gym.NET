using System;
using System.Collections.Generic;
using System.Linq;
using Gym.Tests.Parity.Interop;
using NumSharp;
using NumSharp.Interop.PythonNet;
using Python.Runtime;

// The tree's type names are Python's module and class names (numpy, gymnasium, spaces, box, ...), lower-case on purpose so
// call sites read like the Python they drive; CS8981's "may become reserved" note is future-proofing this file accepts, as
// NumSharp.Core does for np, linalg and fft.
#pragma warning disable CS8981

namespace Gym.Tests.Parity {
    /// <summary>
    ///     The <b>pythonic</b> surface of the parity suite (the pythonic skill, as NumSharp and OptunaSharp spell it): a root
    ///     <c>static class Python</c> whose nested classes form a tree reaching each FIXED Python call the suite makes, so the
    ///     C# reads like the Python it drives: <c>Python.gymnasium.make("CartPole-v1")</c>,
    ///     <c>Python.gymnasium.Env.step(env, action)</c>, <c>Python.gymnasium.spaces.Discrete(4, seed: 0)</c>.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     It is always spelled <c>Python.*</c>: inside <c>Gym.Tests.Parity</c> the class shadows pythonnet's
    ///     <c>Python.Runtime</c> namespace, so pythonnet types are reached through the file-level <c>using Python.Runtime;</c>,
    ///     never through a <c>Python.Runtime.X</c> qualifier.
    ///     </para>
    ///     <para>
    ///     A Python object's members are nested classes that take the object, mirroring Python's unbound spelling
    ///     (<c>Space.sample(space)</c>). Where a class is both called (its constructor) and used through its members, and C#
    ///     cannot give a method and a nested class the same name, the constructor is reached through the package that
    ///     re-exports the class and the members through the module that defines it, both real Python paths:
    ///     <c>gymnasium.spaces.Discrete(4)</c> and <c>gymnasium.spaces.discrete.Discrete.n(space)</c>;
    ///     <c>pygame.Vector2(x, y)</c> and <c>pygame.math.Vector2.rotate_rad(v, a)</c>.
    ///     </para>
    ///     <para>
    ///     Every member calls the C-API and must run under the GIL (inside <see cref="PythonRuntime.Run(Action)"/>). A
    ///     returned <see cref="PyObject"/> is a new reference owned by the caller: dispose it under the GIL. Arguments stay
    ///     owned by their callers. Module handles come from <see cref="PythonRuntime.Import"/>'s cache and are never disposed
    ///     here. Arrays cross through NumSharp's interop (<c>ToNumpyCopy</c>), never element by element. Calls chosen at run
    ///     time (type reflection, generic <c>dict.items()</c> walks) stay in <see cref="Oracle.ValueFacts"/>, the suite's
    ///     value marshaling, as the skill prescribes.
    ///     </para>
    /// </remarks>
    internal static class Python {
        /// <summary>
        ///     The snippet runner (the skill's flavor B): executes a multi-statement Python body in a throwaway scope and
        ///     returns one variable, for code that must read 1:1 like Python rather than as a chain of facade calls.
        /// </summary>
        /// <param name="setup">The statements.</param>
        /// <param name="resultVar">The variable (or expression) to return once they ran.</param>
        /// <param name="names">Values bound in the scope before the body runs; they stay owned by the caller.</param>
        /// <returns>A new owned reference; dispose it under the GIL.</returns>
        /// <exception cref="PythonException">Thrown when the body raises.</exception>
        internal static PyObject evalStmts(string setup, string resultVar, params (string Name, PyObject Value)[] names) {
            using PyModule scope = Py.CreateScope();
            foreach ((string name, PyObject value) in names)
                scope.Set(name, value);
            scope.Exec(setup);
            return scope.Eval(resultVar);
        }

        /// <summary><c>import sys</c>.</summary>
        internal static class sys {
            /// <summary>The cached module; never dispose it.</summary>
            private static PyObject Module => PythonRuntime.Import("sys");

            /// <summary><c>sys.dont_write_bytecode</c>: whether imports skip writing <c>__pycache__</c>.</summary>
            /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
            internal static bool dont_write_bytecode {
                get {
                    using PyObject value = Module.GetAttr("dont_write_bytecode");
                    return value.IsTrue();
                }
            }

            /// <summary><c>sys.flags</c>.</summary>
            internal static class flags {
                /// <summary><c>sys.flags.hash_randomization</c>: 0 when <c>PYTHONHASHSEED=0</c> reached the interpreter's start.</summary>
                /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                internal static long hash_randomization {
                    get {
                        using PyObject flagsObject = Module.GetAttr("flags");
                        using PyObject value = flagsObject.GetAttr("hash_randomization");
                        return value.As<long>();
                    }
                }
            }
        }

        /// <summary><c>import os</c>.</summary>
        internal static class os {
            /// <summary><c>os.environ</c>.</summary>
            internal static class environ {
                /// <summary>
                ///     <c>os.environ.get(key)</c>: the variable as Python sees it, which is the C runtime's copy of the
                ///     environment, not the Win32 block <see cref="Environment.SetEnvironmentVariable(string, string)"/> writes.
                /// </summary>
                /// <param name="key">The variable's name.</param>
                /// <returns>A new owned reference: the value as a <c>str</c>, or <c>None</c> when unset.</returns>
                /// <exception cref="PythonException">Thrown when the lookup fails.</exception>
                internal static PyObject get(string key) {
                    using PyObject environment = PythonRuntime.Import("os").GetAttr("environ");
                    using PyObject getter = environment.GetAttr("get");
                    using var name = new PyString(key);
                    return getter.Invoke(name);
                }
            }
        }

        /// <summary><c>import platform</c>.</summary>
        internal static class platform {
            /// <summary>
            ///     <c>platform.python_version()</c> as a CLR string (the skill's <c>_t</c> typed variant: the value only ever
            ///     leaves Python, for the stack report), for example <c>3.12.12</c>.
            /// </summary>
            /// <returns>The version string.</returns>
            /// <exception cref="PythonException">Thrown when the call fails.</exception>
            internal static string python_version_t() {
                using PyObject function = PythonRuntime.Import("platform").GetAttr("python_version");
                using PyObject version = function.Invoke();
                return version.As<string>();
            }
        }

        /// <summary><c>import gc</c>.</summary>
        internal static class gc {
            /// <summary><c>gc.collect()</c>: a full Python collection, part of the leak gate's release turn.</summary>
            /// <exception cref="PythonException">Thrown when the call fails.</exception>
            internal static void collect() {
                using PyObject function = PythonRuntime.Import("gc").GetAttr("collect");
                using PyObject _ = function.Invoke();
            }
        }

        /// <summary>Python's built-in functions.</summary>
        internal static class builtins {
            /// <summary><c>int(x)</c>: Python's conversion to an integer, raising <c>ValueError</c> for text that is not one.</summary>
            /// <param name="x">The value; stays owned by the caller.</param>
            /// <returns>A new owned reference.</returns>
            /// <exception cref="PythonException">Thrown when <c>int()</c> raises.</exception>
            internal static PyObject @int(PyObject x) {
                using PyObject function = PythonRuntime.Builtins.GetAttr("int");
                return function.Invoke(x);
            }

            /// <summary><c>repr(x)</c>: what Python prints for the object, which Gym.NET's <c>ToString()</c> reproduces.</summary>
            /// <param name="x">The value; stays owned by the caller.</param>
            /// <returns>A new owned reference to the <c>str</c>.</returns>
            /// <exception cref="PythonException">Thrown when <c>repr()</c> raises.</exception>
            internal static PyObject repr(PyObject x) {
                using PyObject function = PythonRuntime.Builtins.GetAttr("repr");
                return function.Invoke(x);
            }

            /// <summary><c>str(x)</c>: the informal text, which for an env is <c>Env.__str__</c> (<c>&lt;TimeLimit&lt;...&gt;&gt;</c>).</summary>
            /// <param name="x">The value; stays owned by the caller.</param>
            /// <returns>A new owned reference to the <c>str</c>.</returns>
            /// <exception cref="PythonException">Thrown when <c>str()</c> raises.</exception>
            internal static PyObject str(PyObject x) {
                using PyObject function = PythonRuntime.Builtins.GetAttr("str");
                return function.Invoke(x);
            }

            /// <summary><c>complex(real, imag)</c>: a Python complex number (two float64 parts), as a .NET <see cref="System.Numerics.Complex"/> crosses.</summary>
            /// <param name="real">The real part.</param>
            /// <param name="imag">The imaginary part.</param>
            /// <returns>A new owned reference to the <c>complex</c>.</returns>
            /// <exception cref="PythonException">Thrown when <c>complex()</c> raises.</exception>
            internal static PyObject complex(double real, double imag) {
                using PyObject function = PythonRuntime.Builtins.GetAttr("complex");
                using var re = new PyFloat(real);
                using var im = new PyFloat(imag);
                return function.Invoke(re, im);
            }

            /// <summary><c>getattr(obj, name)</c>: plain attribute access (<c>env.gravity</c>), which a wrapper does not forward.</summary>
            /// <param name="obj">The object; stays owned by the caller.</param>
            /// <param name="name">The attribute.</param>
            /// <returns>A new owned reference to the value.</returns>
            /// <exception cref="PythonException">Thrown when the object has no such attribute (<c>AttributeError</c>).</exception>
            internal static PyObject getattr(PyObject obj, string name) {
                using PyObject function = PythonRuntime.Builtins.GetAttr("getattr");
                using var attribute = new PyString(name);
                return function.Invoke(obj, attribute);
            }

            /// <summary><c>setattr(obj, name, value)</c>: plain attribute assignment (<c>env.gravity = 5.0</c>).</summary>
            /// <param name="obj">The object; stays owned by the caller.</param>
            /// <param name="name">The attribute.</param>
            /// <param name="value">The value; stays owned by the caller.</param>
            /// <returns>A new owned reference to <c>None</c>, so the call can be captured like any other.</returns>
            /// <exception cref="PythonException">Thrown when the assignment raises (a property without a setter).</exception>
            internal static PyObject setattr(PyObject obj, string name, PyObject value) {
                using PyObject function = PythonRuntime.Builtins.GetAttr("setattr");
                using var attribute = new PyString(name);
                return function.Invoke(obj, attribute, value);
            }

            /// <summary><c>divmod(a, b)</c>: <c>(a // b, a % b)</c>.</summary>
            /// <param name="a">The dividend; stays owned by the caller.</param>
            /// <param name="b">The divisor; stays owned by the caller.</param>
            /// <returns>A new owned reference to the pair.</returns>
            /// <exception cref="PythonException">Thrown for a zero divisor (<c>ZeroDivisionError</c>).</exception>
            internal static PyObject divmod(PyObject a, PyObject b) {
                using PyObject function = PythonRuntime.Builtins.GetAttr("divmod");
                return function.Invoke(a, b);
            }

            /// <summary><c>round(x)</c>: the nearest int, ties to even.</summary>
            /// <param name="x">The number; stays owned by the caller.</param>
            /// <returns>A new owned reference to the int.</returns>
            /// <exception cref="PythonException">Thrown for NaN (<c>ValueError</c>) and the infinities (<c>OverflowError</c>).</exception>
            internal static PyObject round(PyObject x) {
                using PyObject function = PythonRuntime.Builtins.GetAttr("round");
                return function.Invoke(x);
            }

            /// <summary><c>round(x, ndigits)</c>: the float rounded to <paramref name="ndigits"/> decimal places.</summary>
            /// <param name="x">The number; stays owned by the caller.</param>
            /// <param name="ndigits">The number of places; stays owned by the caller.</param>
            /// <returns>A new owned reference to the float.</returns>
            /// <exception cref="PythonException">Thrown when the result overflows (<c>OverflowError</c>).</exception>
            internal static PyObject round(PyObject x, PyObject ndigits) {
                using PyObject function = PythonRuntime.Builtins.GetAttr("round");
                return function.Invoke(x, ndigits);
            }

            /// <summary><c>min(a, b)</c>.</summary>
            /// <param name="a">The first value; stays owned by the caller.</param>
            /// <param name="b">The second value; stays owned by the caller.</param>
            /// <returns>A new owned reference to the one Python picks.</returns>
            /// <exception cref="PythonException">Thrown when the values cannot be compared.</exception>
            internal static PyObject min(PyObject a, PyObject b) {
                using PyObject function = PythonRuntime.Builtins.GetAttr("min");
                return function.Invoke(a, b);
            }

            /// <summary><c>max(a, b)</c>.</summary>
            /// <param name="a">The first value; stays owned by the caller.</param>
            /// <param name="b">The second value; stays owned by the caller.</param>
            /// <returns>A new owned reference to the one Python picks.</returns>
            /// <exception cref="PythonException">Thrown when the values cannot be compared.</exception>
            internal static PyObject max(PyObject a, PyObject b) {
                using PyObject function = PythonRuntime.Builtins.GetAttr("max");
                return function.Invoke(a, b);
            }

            /// <summary><c>list(x)</c>: drains an iterable (Gymnasium's <c>iterate</c> returns an iterator) into a list.</summary>
            /// <param name="x">The iterable; stays owned by the caller.</param>
            /// <returns>A new owned reference to the list.</returns>
            /// <exception cref="PythonException">Thrown when iterating raises.</exception>
            internal static PyObject list(PyObject x) {
                using PyObject function = PythonRuntime.Builtins.GetAttr("list");
                return function.Invoke(x);
            }

            /// <summary><c>len(x)</c>.</summary>
            /// <param name="x">The sized object; stays owned by the caller.</param>
            /// <returns>A new owned reference to the int.</returns>
            /// <exception cref="PythonException">Thrown when the object has no length.</exception>
            internal static PyObject len(PyObject x) {
                using PyObject function = PythonRuntime.Builtins.GetAttr("len");
                return function.Invoke(x);
            }

            /// <summary>
            ///     <c>type(name, bases, dict)</c>: creates a class at run time. The reverse bridge names each Gymnasium-side class
            ///     after the .NET env class it stands for this way, so <c>str(env)</c> and the stack <c>make</c> prints read as
            ///     Gymnasium's own (<c>&lt;TimeLimit&lt;...&lt;CartPoleEnv&lt;CartPole-v1&gt;&gt;&gt;&gt;</c>).
            /// </summary>
            /// <param name="name">The class name.</param>
            /// <param name="bases">The base classes, a tuple; stays owned by the caller.</param>
            /// <param name="dict">The class body's attributes (Python copies them into the class); stays owned by the caller.</param>
            /// <returns>A new owned reference to the class.</returns>
            /// <exception cref="PythonException">Thrown when the class cannot be created (a base that is not a class, a metaclass conflict).</exception>
            internal static PyObject type(string name, PyObject bases, PyObject dict) {
                using PyObject function = PythonRuntime.Builtins.GetAttr("type");
                using var className = new PyString(name);
                return function.Invoke(className, bases, dict);
            }

            /// <summary><c>UserWarning</c>, the category of Gymnasium's <c>logger.warn</c>.</summary>
            /// <returns>A new owned reference to the class.</returns>
            /// <exception cref="PythonException">Thrown when the lookup fails.</exception>
            internal static PyObject UserWarning() => PythonRuntime.Builtins.GetAttr("UserWarning");

            /// <summary><c>DeprecationWarning</c>, the category of Gymnasium's <c>logger.deprecation</c>.</summary>
            /// <returns>A new owned reference to the class.</returns>
            /// <exception cref="PythonException">Thrown when the lookup fails.</exception>
            internal static PyObject DeprecationWarning() => PythonRuntime.Builtins.GetAttr("DeprecationWarning");
        }

        /// <summary><c>import warnings</c>.</summary>
        internal static class warnings {
            /// <summary>
            ///     <c>warnings.warn(message, category)</c>: issues a warning in Python, subject to Python's filters and
            ///     <c>catch_warnings</c> blocks, attributed to the innermost Python frame (for the reverse bridge, the
            ///     Gymnasium-side env method that crossed to .NET).
            /// </summary>
            /// <param name="message">The text, as <c>str(w.message)</c> will read.</param>
            /// <param name="category">The warning class (<see cref="builtins.UserWarning"/>); stays owned by the caller.</param>
            /// <exception cref="PythonException">Thrown when a filter turns the warning into an error (<c>simplefilter('error')</c>).</exception>
            internal static void warn(string message, PyObject category) {
                using PyObject function = PythonRuntime.Import("warnings").GetAttr("warn");
                using var text = new PyString(message);
                using PyObject _ = function.Invoke(text, category);
            }
        }

        /// <summary><c>import operator</c>: Python's operators as functions, so <c>a // b</c> and <c>a % b</c> are facade rows.</summary>
        internal static class @operator {
            /// <summary>The cached module; never dispose it.</summary>
            private static PyObject Module => PythonRuntime.Import("operator");

            /// <summary><c>operator.floordiv(a, b)</c>, Python's <c>a // b</c>.</summary>
            /// <param name="a">The dividend; stays owned by the caller.</param>
            /// <param name="b">The divisor; stays owned by the caller.</param>
            /// <returns>A new owned reference to the quotient.</returns>
            /// <exception cref="PythonException">Thrown for a zero divisor (<c>ZeroDivisionError</c>).</exception>
            internal static PyObject floordiv(PyObject a, PyObject b) {
                using PyObject function = Module.GetAttr("floordiv");
                return function.Invoke(a, b);
            }

            /// <summary><c>operator.mod(a, b)</c>, Python's <c>a % b</c>.</summary>
            /// <param name="a">The dividend; stays owned by the caller.</param>
            /// <param name="b">The divisor; stays owned by the caller.</param>
            /// <returns>A new owned reference to the remainder.</returns>
            /// <exception cref="PythonException">Thrown for a zero divisor (<c>ZeroDivisionError</c>).</exception>
            internal static PyObject mod(PyObject a, PyObject b) {
                using PyObject function = Module.GetAttr("mod");
                return function.Invoke(a, b);
            }

            /// <summary><c>operator.eq(a, b)</c>, Python's <c>a == b</c> (a space's <c>__eq__</c>).</summary>
            /// <param name="a">The left operand; stays owned by the caller.</param>
            /// <param name="b">The right operand; stays owned by the caller.</param>
            /// <returns>A new owned reference to the result.</returns>
            /// <exception cref="PythonException">Thrown when the comparison raises.</exception>
            internal static PyObject eq(PyObject a, PyObject b) {
                using PyObject function = Module.GetAttr("eq");
                return function.Invoke(a, b);
            }

            /// <summary><c>operator.getitem(a, b)</c>, Python's <c>a[b]</c> (a composite space's subspace, a tuple's item).</summary>
            /// <param name="a">The container; stays owned by the caller.</param>
            /// <param name="b">The index or key; stays owned by the caller.</param>
            /// <returns>A new owned reference to the item.</returns>
            /// <exception cref="PythonException">Thrown when indexing raises (<c>IndexError</c>, <c>KeyError</c>).</exception>
            internal static PyObject getitem(PyObject a, PyObject b) {
                using PyObject function = Module.GetAttr("getitem");
                return function.Invoke(a, b);
            }
        }

        /// <summary><c>import numpy as np</c>: the few NumPy calls the suite makes directly (arrays cross through NumSharp's interop).</summary>
        internal static class numpy {
            /// <summary>The cached module; never dispose it.</summary>
            private static PyObject Module => PythonRuntime.Import("numpy");

            /// <summary><c>np.__version__</c>.</summary>
            /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
            internal static string __version__ {
                get {
                    using PyObject value = Module.GetAttr("__version__");
                    return value.As<string>();
                }
            }

            /// <summary><c>np.__file__</c>: where NumPy was imported from, which tells a venv's copy from the base installation's.</summary>
            /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
            internal static string __file__ {
                get {
                    using PyObject value = Module.GetAttr("__file__");
                    return value.As<string>();
                }
            }

            /// <summary><c>np.dtype(name)</c>, for dtype arguments (<c>spaces.Box(..., dtype=np.dtype("float32"))</c> equals <c>dtype=np.float32</c>).</summary>
            /// <param name="name">A NumPy dtype name, for example <c>float32</c>.</param>
            /// <returns>A new owned reference.</returns>
            /// <exception cref="PythonException">Thrown for an unknown name.</exception>
            internal static PyObject dtype(string name) {
                using PyObject function = Module.GetAttr("dtype");
                using var text = new PyString(name);
                return function.Invoke(text);
            }

            /// <summary><c>np.int8(value)</c>.</summary>
            /// <param name="value">The value.</param>
            /// <returns>A new owned reference to the NumPy scalar.</returns>
            /// <exception cref="PythonException">Thrown when the call fails.</exception>
            internal static PyObject int8(sbyte value) => Scalar("int8", new PyInt(value));

            /// <summary><c>np.int32(value)</c>.</summary>
            /// <param name="value">The value.</param>
            /// <returns>A new owned reference to the NumPy scalar.</returns>
            /// <exception cref="PythonException">Thrown when the call fails.</exception>
            internal static PyObject int32(int value) => Scalar("int32", new PyInt(value));

            /// <summary><c>np.int64(value)</c>.</summary>
            /// <param name="value">The value.</param>
            /// <returns>A new owned reference to the NumPy scalar.</returns>
            /// <exception cref="PythonException">Thrown when the call fails.</exception>
            internal static PyObject int64(long value) => Scalar("int64", new PyInt(value));

            /// <summary><c>np.uint8(value)</c>.</summary>
            /// <param name="value">The value.</param>
            /// <returns>A new owned reference to the NumPy scalar.</returns>
            /// <exception cref="PythonException">Thrown when the call fails.</exception>
            internal static PyObject uint8(byte value) => Scalar("uint8", new PyInt(value));

            /// <summary><c>np.uint64(value)</c>.</summary>
            /// <param name="value">The value.</param>
            /// <returns>A new owned reference to the NumPy scalar.</returns>
            /// <exception cref="PythonException">Thrown when the call fails.</exception>
            internal static PyObject uint64(ulong value) => Scalar("uint64", new PyInt(value));

            /// <summary><c>np.float32(value)</c>, from the float32 value itself (no rounding on the way).</summary>
            /// <param name="value">The value.</param>
            /// <returns>A new owned reference to the NumPy scalar.</returns>
            /// <exception cref="PythonException">Thrown when the call fails.</exception>
            internal static PyObject float32(float value) => Scalar("float32", new PyFloat(value));

            /// <summary><c>np.float64(value)</c>.</summary>
            /// <param name="value">The value.</param>
            /// <returns>A new owned reference to the NumPy scalar.</returns>
            /// <exception cref="PythonException">Thrown when the call fails.</exception>
            internal static PyObject float64(double value) => Scalar("float64", new PyFloat(value));

            /// <summary><c>np.atleast_1d(x)</c>.</summary>
            /// <param name="x">The value; stays owned by the caller.</param>
            /// <returns>A new owned reference.</returns>
            /// <exception cref="PythonException">Thrown when the call fails.</exception>
            internal static PyObject atleast_1d(PyObject x) {
                using PyObject function = Module.GetAttr("atleast_1d");
                return function.Invoke(x);
            }

            /// <summary>
            ///     <c>np.asarray(x)</c>: a NumPy scalar becomes a 0-d array of its dtype (<c>np.int64(1)</c> → <c>array(1)</c>),
            ///     the form NumSharp's import takes and Gym.NET holds a scalar in (DR-08); an array comes back as it is.
            /// </summary>
            /// <param name="x">The value; stays owned by the caller.</param>
            /// <returns>A new owned reference to the array.</returns>
            /// <exception cref="PythonException">Thrown when the value has no array form (a ragged sequence).</exception>
            internal static PyObject asarray(PyObject x) {
                using PyObject function = Module.GetAttr("asarray");
                return function.Invoke(x);
            }

            /// <summary>
            ///     <c>np.asarray(x, dtype=np.dtype(dtype))</c>: the value as an array of that dtype, converted by NumPy itself (a
            ///     tuple of NumPy scalars and Python numbers, or an array of another dtype, becomes a new array; an array of that
            ///     dtype comes back as it is).
            /// </summary>
            /// <param name="x">The value; stays owned by the caller.</param>
            /// <param name="dtype">A NumPy dtype name, for example <c>float64</c>.</param>
            /// <returns>A new owned reference to the array.</returns>
            /// <exception cref="PythonException">Thrown when the value has no array form of that dtype (a ragged or non-numeric sequence).</exception>
            internal static PyObject asarray(PyObject x, string dtype) {
                using PyObject function = Module.GetAttr("asarray");
                using PyObject type = numpy.dtype(dtype);
                using var positional = new PyTuple(new[] { x });
                using var keywords = new PyDict();
                keywords["dtype"] = type;
                return function.Invoke(positional, keywords);
            }

            /// <summary><c>np.clip(a, a_min, a_max)</c>.</summary>
            /// <param name="a">The value; stays owned by the caller.</param>
            /// <param name="a_min">The lower bound; stays owned by the caller.</param>
            /// <param name="a_max">The upper bound; stays owned by the caller.</param>
            /// <returns>A new owned reference: a NumPy scalar for scalar arguments.</returns>
            /// <exception cref="PythonException">Thrown when the call fails.</exception>
            internal static PyObject clip(PyObject a, PyObject a_min, PyObject a_max) {
                using PyObject function = Module.GetAttr("clip");
                return function.Invoke(a, a_min, a_max);
            }

            /// <summary><c>np.sign(x)</c>.</summary>
            /// <param name="x">The value; stays owned by the caller.</param>
            /// <returns>A new owned reference: a NumPy scalar for a scalar argument.</returns>
            /// <exception cref="PythonException">Thrown when the call fails.</exception>
            internal static PyObject sign(PyObject x) {
                using PyObject function = Module.GetAttr("sign");
                return function.Invoke(x);
            }

            /// <summary>Calls a NumPy scalar type on a Python number and releases the number.</summary>
            /// <param name="type">The scalar type's name.</param>
            /// <param name="value">The Python number; disposed here.</param>
            /// <returns>A new owned reference to the scalar.</returns>
            private static PyObject Scalar(string type, PyObject value) {
                using (value) {
                    using PyObject constructor = Module.GetAttr(type);
                    return constructor.Invoke(value);
                }
            }

            /// <summary>
            ///     <c>np.ndarray</c> instance members: NumPy's own reading of an array, which the session cells hold against
            ///     NumSharp's import (<see cref="Oracle.ValueFacts.FromPython"/>) so the suite's byte reader is verified, not assumed.
            /// </summary>
            internal static class ndarray {
                /// <summary><c>a.dtype</c>.</summary>
                /// <param name="a">The array.</param>
                /// <returns>A new owned reference to the <c>numpy.dtype</c>.</returns>
                /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                internal static PyObject dtype(PyObject a) => a.GetAttr("dtype");

                /// <summary>
                ///     <c>a[()]</c>: the NumPy scalar a 0-d array holds (<c>np.uint16(0)</c>), which is the Python counterpart of a 0-d
                ///     NumSharp array (NumSharp has no scalar types); for an array of more dimensions, the array itself.
                /// </summary>
                /// <param name="a">The array; stays owned by the caller.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the indexing fails.</exception>
                internal static PyObject item_scalar(PyObject a) {
                    using var empty = new PyTuple();
                    return a.GetItem(empty);
                }

                /// <summary><c>a.shape</c>.</summary>
                /// <param name="a">The array.</param>
                /// <returns>A new owned reference to the shape tuple.</returns>
                /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                internal static PyObject shape(PyObject a) => a.GetAttr("shape");

                /// <summary><c>a.tobytes()</c>: the elements in C order as a Python <c>bytes</c>, for calls that take bytes (<c>pygame.image.frombytes</c>).</summary>
                /// <param name="a">The array.</param>
                /// <returns>A new owned reference to the bytes.</returns>
                /// <exception cref="PythonException">Thrown when the call fails.</exception>
                internal static PyObject tobytes(PyObject a) {
                    using PyObject method = a.GetAttr("tobytes");
                    return method.Invoke();
                }

                /// <summary>
                ///     <c>a.tobytes()</c> as a CLR array (the <c>_t</c> typed variant): the elements in C order, whatever the
                ///     array's strides, converted by pythonnet rather than NumSharp. pythonnet's conversion is slow for large
                ///     buffers (about 84 ms for a 600 × 400 × 3 frame), so keep it to the session's small probes.
                /// </summary>
                /// <param name="a">The array.</param>
                /// <returns>The bytes.</returns>
                /// <exception cref="PythonException">Thrown when the call fails.</exception>
                internal static byte[] tobytes_t(PyObject a) {
                    using PyObject method = a.GetAttr("tobytes");
                    using PyObject bytes = method.Invoke();
                    return bytes.As<byte[]>();
                }
            }

            /// <summary><c>np.random</c>.</summary>
            internal static class random {
                /// <summary><c>np.random.Generator</c> instance members (unbound: they take the generator).</summary>
                internal static class Generator {
                    /// <summary><c>g.uniform(low, high, size)</c>.</summary>
                    /// <param name="g">The generator.</param>
                    /// <param name="low">The lower bound.</param>
                    /// <param name="high">The upper bound.</param>
                    /// <param name="size">The shape, or <see langword="null"/> for a scalar draw.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when the call fails.</exception>
                    internal static PyObject uniform(PyObject g, double low, double high, long[]? size = null) {
                        using var lo = new PyFloat(low);
                        using var hi = new PyFloat(high);
                        return Call(g, "uniform", new PyObject[] { lo, hi }, ("size", size));
                    }

                    /// <summary><c>g.integers(low, high, size, dtype)</c>.</summary>
                    /// <param name="g">The generator.</param>
                    /// <param name="low">The lower bound, or the exclusive upper bound when <paramref name="high"/> is <see langword="null"/>.</param>
                    /// <param name="high">The exclusive upper bound, or <see langword="null"/>.</param>
                    /// <param name="size">The shape, or <see langword="null"/> for a scalar draw.</param>
                    /// <param name="dtype">The dtype, or <see langword="null"/> for NumPy's default (int64).</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when the call fails.</exception>
                    internal static PyObject integers(PyObject g, long low, long? high = null, long[]? size = null, PyObject? dtype = null) {
                        using var lo = new PyInt(low);
                        using PyObject? hi = high is { } h ? new PyInt(h) : null;
                        var positional = hi is null ? new PyObject[] { lo } : new PyObject[] { lo, hi };
                        return Call(g, "integers", positional, ("size", size), ("dtype", dtype));
                    }

                    /// <summary><c>g.choice(a, size, p=p)</c> over an array.</summary>
                    /// <param name="g">The generator.</param>
                    /// <param name="a">The population; stays owned by the caller.</param>
                    /// <param name="size">The shape, or <see langword="null"/> for one draw.</param>
                    /// <param name="p">The probabilities, or <see langword="null"/> for uniform draws; stays owned by the caller.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when the call fails.</exception>
                    internal static PyObject choice(PyObject g, PyObject a, long[]? size = null, PyObject? p = null) {
                        return Call(g, "choice", new[] { a }, ("size", size), ("p", p));
                    }

                    /// <summary><c>g.choice(n, size, p=p)</c> over <c>range(n)</c>.</summary>
                    /// <param name="g">The generator.</param>
                    /// <param name="a">The population size.</param>
                    /// <param name="size">The shape, or <see langword="null"/> for one draw.</param>
                    /// <param name="p">The probabilities, or <see langword="null"/>; stays owned by the caller.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when the call fails.</exception>
                    internal static PyObject choice(PyObject g, long a, long[]? size = null, PyObject? p = null) {
                        using var n = new PyInt(a);
                        return Call(g, "choice", new PyObject[] { n }, ("size", size), ("p", p));
                    }

                    /// <summary><c>g.normal(size=size)</c>: standard normal draws.</summary>
                    /// <param name="g">The generator.</param>
                    /// <param name="size">The shape.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when the call fails.</exception>
                    internal static PyObject normal(PyObject g, long[] size) => Call(g, "normal", Array.Empty<PyObject>(), ("size", size));

                    /// <summary><c>g.exponential(size=size)</c>.</summary>
                    /// <param name="g">The generator.</param>
                    /// <param name="size">The shape.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when the call fails.</exception>
                    internal static PyObject exponential(PyObject g, long[] size) => Call(g, "exponential", Array.Empty<PyObject>(), ("size", size));

                    /// <summary><c>g.random(size)</c>: uniform draws in [0, 1).</summary>
                    /// <param name="g">The generator.</param>
                    /// <param name="size">The shape.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when the call fails.</exception>
                    internal static PyObject random(PyObject g, long[] size) => Call(g, "random", Array.Empty<PyObject>(), ("size", size));

                    /// <summary><c>g.standard_normal(size)</c>.</summary>
                    /// <param name="g">The generator.</param>
                    /// <param name="size">The shape.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when the call fails.</exception>
                    internal static PyObject standard_normal(PyObject g, long[] size) => Call(g, "standard_normal", Array.Empty<PyObject>(), ("size", size));

                    /// <summary><c>g.bit_generator</c>.</summary>
                    /// <param name="g">The generator.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                    internal static PyObject bit_generator(PyObject g) => g.GetAttr("bit_generator");

                    /// <summary>
                    ///     Calls a generator method with positional arguments and the keyword arguments that are set: a
                    ///     <see langword="long"/> array becomes a shape tuple, a <see cref="PyObject"/> is passed as is, and
                    ///     <see langword="null"/> is left out so NumPy applies its own default.
                    /// </summary>
                    /// <param name="g">The generator.</param>
                    /// <param name="method">The method's name.</param>
                    /// <param name="positional">The positional arguments; they stay owned by the caller.</param>
                    /// <param name="keywords">The keyword arguments.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="ArgumentException">Thrown for a keyword value of another type.</exception>
                    private static PyObject Call(PyObject g, string method, PyObject[] positional, params (string Name, object? Value)[] keywords) {
                        using PyObject bound = g.GetAttr(method);
                        using var arguments = new PyDict();
                        foreach ((string name, object? value) in keywords) {
                            switch (value) {
                                case null:
                                    break;
                                case long[] shape: {
                                    using PyObject tuple = Oracle.PyConvert.ToTuple(shape);
                                    arguments[name] = tuple;
                                    break;
                                }
                                case PyObject python:
                                    arguments[name] = python;
                                    break;
                                default:
                                    throw new ArgumentException($"Keyword '{name}' has an unsupported value type {value.GetType().Name}.", nameof(keywords));
                            }
                        }

                        return bound.Invoke(positional, arguments);
                    }
                }

                /// <summary><c>np.random.BitGenerator</c> instance members.</summary>
                internal static class BitGenerator {
                    /// <summary><c>bit_generator.state</c>: for PCG64, <c>{'bit_generator', 'state': {'state', 'inc'}, 'has_uint32', 'uinteger'}</c>.</summary>
                    /// <param name="bitGenerator">The bit generator.</param>
                    /// <returns>A new owned reference to the state dictionary.</returns>
                    /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                    internal static PyObject state(PyObject bitGenerator) => bitGenerator.GetAttr("state");
                }
            }
        }

        /// <summary><c>import gymnasium</c>, from <c>refs/Gymnasium</c>.</summary>
        internal static class gymnasium {
            /// <summary>The cached module; never dispose it.</summary>
            private static PyObject Module => PythonRuntime.Import("gymnasium");

            /// <summary><c>gymnasium.__version__</c>.</summary>
            /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
            internal static string __version__ {
                get {
                    using PyObject value = Module.GetAttr("__version__");
                    return value.As<string>();
                }
            }

            /// <summary><c>gymnasium.__file__</c>: must lie in <c>refs/Gymnasium</c>.</summary>
            /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
            internal static string __file__ {
                get {
                    using PyObject value = Module.GetAttr("__file__");
                    return value.As<string>();
                }
            }

            /// <summary><c>gymnasium.make(id, render_mode=render_mode, **kwargs)</c>.</summary>
            /// <param name="id">A registered id, for example <c>CartPole-v1</c>.</param>
            /// <param name="render_mode"><c>rgb_array</c>, <c>human</c>, or <see langword="null"/>.</param>
            /// <param name="kwargs">Constructor keyword arguments in Python spelling; values converted by <see cref="Oracle.PyConvert.ToPython"/>.</param>
            /// <returns>A new owned reference to the made env (with its wrapper stack).</returns>
            /// <exception cref="PythonException">Thrown when <c>make</c> raises.</exception>
            internal static PyObject make(string id, string? render_mode = null, IReadOnlyDictionary<string, object?>? kwargs = null) {
                using PyObject function = Module.GetAttr("make");
                using var name = new PyString(id);
                using var arguments = Oracle.PyConvert.ToKwargs(kwargs);
                using PyObject mode = Oracle.PyConvert.ToPython(render_mode);
                arguments["render_mode"] = mode;
                return function.Invoke(new PyObject[] { name }, arguments);
            }

            /// <summary>
            ///     <c>gymnasium.make(spec, render_mode=render_mode, **kwargs)</c> with an <c>EnvSpec</c> instead of an id: the
            ///     spec need not be registered, so the reverse bridge makes Gymnasium's stack over a Gym.NET env from a spec whose
            ///     entry point is the Gymnasium-side class standing for the .NET env.
            /// </summary>
            /// <param name="spec">The <c>EnvSpec</c>; stays owned by the caller.</param>
            /// <param name="render_mode"><c>rgb_array</c>, <c>human</c>, or <see langword="null"/>.</param>
            /// <param name="kwargs">Constructor keyword arguments in Python spelling; values converted by <see cref="Oracle.PyConvert.ToPython"/>.</param>
            /// <returns>A new owned reference to the made env (with its wrapper stack).</returns>
            /// <exception cref="PythonException">Thrown when <c>make</c> raises (the env creator's errors arrive wrapped in <c>make</c>'s text).</exception>
            internal static PyObject make(PyObject spec, string? render_mode = null, IReadOnlyDictionary<string, object?>? kwargs = null) {
                using PyObject function = Module.GetAttr("make");
                using var arguments = Oracle.PyConvert.ToKwargs(kwargs);
                using PyObject mode = Oracle.PyConvert.ToPython(render_mode);
                arguments["render_mode"] = mode;
                return function.Invoke(new[] { spec }, arguments);
            }

            /// <summary>
            ///     <c>gymnasium.make_vec(id, num_envs=num_envs, vectorization_mode=vectorization_mode, vector_kwargs=vector_kwargs,
            ///     **kwargs)</c>: a vector env of copies of the env, its own vectorized class when the spec has one.
            /// </summary>
            /// <param name="id">The id.</param>
            /// <param name="num_envs">The number of sub-envs.</param>
            /// <param name="vectorization_mode"><c>"sync"</c>, <c>"vector_entry_point"</c>, <c>"async"</c>, or <see langword="null"/> for the spec's default.</param>
            /// <param name="vector_kwargs">The vector env's constructor arguments in Python spelling, or <see langword="null"/>; values converted by <see cref="Oracle.PyConvert.ToPython"/>.</param>
            /// <param name="kwargs">The env's constructor arguments in Python spelling, or <see langword="null"/>.</param>
            /// <param name="wrappers">A Python list of functions applied to each sub-env (<c>wrappers=</c>), or <see langword="null"/>; stays owned by the caller.</param>
            /// <returns>A new owned reference to the vector env.</returns>
            /// <exception cref="PythonException">Thrown when <c>make_vec</c> raises.</exception>
            internal static PyObject make_vec(string id, long num_envs = 1, string? vectorization_mode = null, IReadOnlyDictionary<string, object?>? vector_kwargs = null,
                IReadOnlyDictionary<string, object?>? kwargs = null, PyObject? wrappers = null) {
                using PyObject function = Module.GetAttr("make_vec");
                using var name = new PyString(id);
                using var arguments = Oracle.PyConvert.ToKwargs(kwargs);
                using var count = new PyInt(num_envs);
                arguments["num_envs"] = count;
                using PyObject mode = Oracle.PyConvert.ToPython(vectorization_mode);
                arguments["vectorization_mode"] = mode;
                using PyObject vectorArguments = vector_kwargs is null ? Oracle.PyConvert.ToPython(null) : (PyObject)Oracle.PyConvert.ToKwargs(vector_kwargs);
                arguments["vector_kwargs"] = vectorArguments;
                if (wrappers is not null)
                    arguments["wrappers"] = wrappers;
                return function.Invoke(new PyObject[] { name }, arguments);
            }

            /// <summary><c>gymnasium.spec(env_id)</c>: the registered spec, or the registry's error for a missing id.</summary>
            /// <param name="env_id">The id.</param>
            /// <returns>A new owned reference to the spec.</returns>
            /// <exception cref="PythonException">Thrown with Gymnasium's error for a malformed or unregistered id.</exception>
            internal static PyObject spec(string env_id) {
                using PyObject function = Module.GetAttr("spec");
                using var id = new PyString(env_id);
                return function.Invoke(id);
            }

            /// <summary><c>gymnasium.register(id, entry_point, **options)</c>: registers an id in the live registry.</summary>
            /// <param name="id">The id.</param>
            /// <param name="entry_point">The entry-point string.</param>
            /// <param name="options">
            ///     <c>register</c>'s other keyword arguments in Python spelling (<c>max_episode_steps</c>, <c>kwargs</c>, ...), or
            ///     <see langword="null"/>; values converted by <see cref="Oracle.PyConvert.ToPython"/>.
            /// </param>
            /// <returns>A new owned reference to <c>None</c>.</returns>
            /// <exception cref="PythonException">Thrown with Gymnasium's error for a malformed id or a registration conflict.</exception>
            internal static PyObject register(string id, string entry_point, IReadOnlyDictionary<string, object?>? options = null) {
                using PyObject function = Module.GetAttr("register");
                using var idValue = new PyString(id);
                using var entryPoint = new PyString(entry_point);
                using var arguments = Oracle.PyConvert.ToKwargs(options);
                return function.Invoke(new PyObject[] { idValue, entryPoint }, arguments);
            }

            /// <summary><c>gymnasium.registry</c>, the live registry dict.</summary>
            internal static class registry {
                /// <summary><c>gymnasium.registry.pop(env_id, None)</c>: unregisters an id, as the tests' cleanups do.</summary>
                /// <param name="env_id">The id.</param>
                /// <returns>A new owned reference to the removed spec, or <c>None</c>.</returns>
                /// <exception cref="PythonException">Thrown when the call fails.</exception>
                internal static PyObject pop(string env_id) {
                    using PyObject registryDict = Module.GetAttr("registry");
                    using PyObject method = registryDict.GetAttr("pop");
                    using var id = new PyString(env_id);
                    using PyObject none = Oracle.PyConvert.ToPython(null);
                    return method.Invoke(id, none);
                }
            }

            /// <summary><c>gymnasium.Env</c> instance members (unbound: they take the env).</summary>
            internal static class Env {
                /// <summary><c>env.reset(seed=seed, options=options)</c>.</summary>
                /// <param name="env">The env.</param>
                /// <param name="seed">The seed, or <see langword="null"/> to keep the generator.</param>
                /// <param name="options">Reset options in Python spelling (<c>low</c>, <c>high</c>), or <see langword="null"/>.</param>
                /// <returns>A new owned reference to <c>(observation, info)</c>.</returns>
                /// <exception cref="PythonException">Thrown when the reset raises.</exception>
                internal static PyObject reset(PyObject env, long? seed = null, IReadOnlyDictionary<string, object?>? options = null) {
                    using PyObject method = env.GetAttr("reset");
                    using var arguments = new PyDict();
                    using PyObject seedValue = Oracle.PyConvert.ToPython(seed);
                    arguments["seed"] = seedValue;
                    using PyObject optionsValue = options is null ? Oracle.PyConvert.ToPython(null) : (PyObject)Oracle.PyConvert.ToKwargs(options);
                    arguments["options"] = optionsValue;
                    return method.Invoke(Array.Empty<PyObject>(), arguments);
                }

                /// <summary>
                ///     <c>env.reset(seed=seed)</c> with a seed given as a Python value: an int of any size (past int64, which
                ///     <c>PRNGKey</c> refuses) or a negative one (which Gymnasium refuses).
                /// </summary>
                /// <param name="env">The env.</param>
                /// <param name="seed">The seed; stays owned by the caller.</param>
                /// <returns>A new owned reference to <c>(observation, info)</c>.</returns>
                /// <exception cref="PythonException">Thrown when the reset raises.</exception>
                internal static PyObject reset(PyObject env, PyObject seed) {
                    using PyObject method = env.GetAttr("reset");
                    using var arguments = new PyDict();
                    arguments["seed"] = seed;
                    return method.Invoke(Array.Empty<PyObject>(), arguments);
                }

                /// <summary><c>env.step(action)</c>.</summary>
                /// <param name="env">The env.</param>
                /// <param name="action">The action; stays owned by the caller.</param>
                /// <returns>A new owned reference to <c>(observation, reward, terminated, truncated, info)</c>.</returns>
                /// <exception cref="PythonException">Thrown when the step raises.</exception>
                internal static PyObject step(PyObject env, PyObject action) {
                    using PyObject method = env.GetAttr("step");
                    return method.Invoke(action);
                }

                /// <summary><c>env.render()</c>.</summary>
                /// <param name="env">The env.</param>
                /// <returns>A new owned reference: an <c>(H, W, 3)</c> uint8 array for <c>render_mode="rgb_array"</c>.</returns>
                /// <exception cref="PythonException">Thrown when rendering raises.</exception>
                internal static PyObject render(PyObject env) {
                    using PyObject method = env.GetAttr("render");
                    return method.Invoke();
                }

                /// <summary><c>env.close()</c>.</summary>
                /// <param name="env">The env.</param>
                /// <exception cref="PythonException">Thrown when closing raises.</exception>
                internal static void close(PyObject env) {
                    using PyObject method = env.GetAttr("close");
                    using PyObject _ = method.Invoke();
                }

                /// <summary><c>env.unwrapped</c>.</summary>
                /// <param name="env">The env.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                internal static PyObject unwrapped(PyObject env) => env.GetAttr("unwrapped");

                /// <summary><c>env.action_space</c>.</summary>
                /// <param name="env">The env.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                internal static PyObject action_space(PyObject env) => env.GetAttr("action_space");

                /// <summary><c>env.observation_space</c>.</summary>
                /// <param name="env">The env.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                internal static PyObject observation_space(PyObject env) => env.GetAttr("observation_space");

                /// <summary><c>env.metadata</c>: <c>render_modes</c>, <c>render_fps</c>, ... in Python spelling.</summary>
                /// <param name="env">The env.</param>
                /// <returns>A new owned reference to the dict.</returns>
                /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                internal static PyObject metadata(PyObject env) => env.GetAttr("metadata");

                /// <summary><c>env.np_random</c>. Reading it creates an entropy-seeded generator when the env has none yet.</summary>
                /// <param name="env">The env.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                internal static PyObject np_random(PyObject env) => env.GetAttr("np_random");

                /// <summary><c>env.np_random = value</c>: after it, <c>np_random_seed</c> is -1.</summary>
                /// <param name="env">The env.</param>
                /// <param name="value">The generator; stays owned by the caller (the env keeps its own reference).</param>
                /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                internal static void np_random(PyObject env, PyObject value) => env.SetAttr("np_random", value);

                /// <summary><c>env.np_random_seed</c>. Like <c>np_random</c>, reading it creates a generator when none exists.</summary>
                /// <param name="env">The env.</param>
                /// <returns>A new owned reference to the int.</returns>
                /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                internal static PyObject np_random_seed(PyObject env) => env.GetAttr("np_random_seed");

                /// <summary><c>env.spec</c>: the env's spec, or for a wrapper its env's extended with the wrapper.</summary>
                /// <param name="env">The env.</param>
                /// <returns>A new owned reference to the <c>EnvSpec</c>, or <c>None</c>.</returns>
                /// <exception cref="PythonException">Thrown when computing the spec raises.</exception>
                internal static PyObject spec(PyObject env) => env.GetAttr("spec");

                /// <summary><c>env.spec = value</c>, what <c>make</c> does to the unwrapped env.</summary>
                /// <param name="env">The env (a wrapper refuses: its <c>spec</c> has no setter).</param>
                /// <param name="value">The spec; stays owned by the caller.</param>
                /// <exception cref="PythonException">Thrown when the assignment raises.</exception>
                internal static void spec(PyObject env, PyObject value) => env.SetAttr("spec", value);

                /// <summary><c>env.render_mode</c>.</summary>
                /// <param name="env">The env.</param>
                /// <returns>A new owned reference to the <c>str</c>, or <c>None</c>.</returns>
                /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                internal static PyObject render_mode(PyObject env) => env.GetAttr("render_mode");

                /// <summary><c>env.has_wrapper_attr(name)</c>.</summary>
                /// <param name="env">The env.</param>
                /// <param name="name">The attribute.</param>
                /// <returns>A new owned reference to the bool.</returns>
                /// <exception cref="PythonException">Thrown when the call raises.</exception>
                internal static PyObject has_wrapper_attr(PyObject env, string name) {
                    using PyObject method = env.GetAttr("has_wrapper_attr");
                    using var attribute = new PyString(name);
                    return method.Invoke(attribute);
                }

                /// <summary><c>env.get_wrapper_attr(name)</c>.</summary>
                /// <param name="env">The env.</param>
                /// <param name="name">The attribute.</param>
                /// <returns>A new owned reference to the value.</returns>
                /// <exception cref="PythonException">Thrown when no layer has the attribute (<c>AttributeError</c>).</exception>
                internal static PyObject get_wrapper_attr(PyObject env, string name) {
                    using PyObject method = env.GetAttr("get_wrapper_attr");
                    using var attribute = new PyString(name);
                    return method.Invoke(attribute);
                }

                /// <summary><c>env.set_wrapper_attr(name, value, force=force)</c>.</summary>
                /// <param name="env">The env.</param>
                /// <param name="name">The attribute.</param>
                /// <param name="value">The value; stays owned by the caller.</param>
                /// <param name="force">Create the attribute on the outermost layer when no layer has it.</param>
                /// <returns>A new owned reference to the bool: whether a layer was assigned.</returns>
                /// <exception cref="PythonException">Thrown when the assignment raises.</exception>
                internal static PyObject set_wrapper_attr(PyObject env, string name, PyObject value, bool force = true) {
                    using PyObject method = env.GetAttr("set_wrapper_attr");
                    using var attribute = new PyString(name);
                    using var arguments = new PyDict();
                    using PyObject forceValue = force.ToPython();
                    arguments["force"] = forceValue;
                    return method.Invoke(new[] { attribute, value }, arguments);
                }
            }

            /// <summary><c>gymnasium.wrappers</c>: the wrapper constructors (their members live in <c>gymnasium.wrappers.common</c>).</summary>
            internal static class wrappers {
                /// <summary>The cached module; never dispose it.</summary>
                private static PyObject Module => PythonRuntime.Import("gymnasium.wrappers");

                /// <summary><c>wrappers.TimeLimit(env, max_episode_steps)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="max_episode_steps">The limit, any Python value (<c>None</c> and negatives are refused); stays owned by the caller.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a limit that is not a positive int (<c>TypeError</c>, <c>ValueError</c>).</exception>
                internal static PyObject TimeLimit(PyObject env, PyObject max_episode_steps) {
                    using PyObject constructor = Module.GetAttr("TimeLimit");
                    return constructor.Invoke(env, max_episode_steps);
                }

                /// <summary><c>wrappers.OrderEnforcing(env, disable_render_order_enforcing=...)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="disable_render_order_enforcing">Allow <c>render()</c> before the first reset.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown when the construction fails.</exception>
                internal static PyObject OrderEnforcing(PyObject env, bool disable_render_order_enforcing = false) {
                    using PyObject constructor = Module.GetAttr("OrderEnforcing");
                    using var arguments = new PyDict();
                    using PyObject flag = disable_render_order_enforcing.ToPython();
                    arguments["disable_render_order_enforcing"] = flag;
                    return constructor.Invoke(new[] { env }, arguments);
                }

                /// <summary><c>wrappers.NormalizeObservation(env, epsilon=epsilon)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="epsilon">The variance's offset.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a non-positive epsilon (<c>InvalidBound</c>) or a shapeless space.</exception>
                internal static PyObject NormalizeObservation(PyObject env, double epsilon = 1e-8) {
                    using PyObject constructor = Module.GetAttr("NormalizeObservation");
                    using var arguments = new PyDict();
                    using var value = new PyFloat(epsilon);
                    arguments["epsilon"] = value;
                    return constructor.Invoke(new[] { env }, arguments);
                }

                /// <summary><c>wrappers.NormalizeReward(env, gamma=gamma, epsilon=epsilon)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="gamma">The discount of the tracked return.</param>
                /// <param name="epsilon">The variance's offset.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a gamma outside [0, 1] or a non-positive epsilon (<c>InvalidBound</c>).</exception>
                internal static PyObject NormalizeReward(PyObject env, double gamma = 0.99, double epsilon = 1e-8) {
                    using PyObject constructor = Module.GetAttr("NormalizeReward");
                    using var arguments = new PyDict();
                    using var gammaValue = new PyFloat(gamma);
                    using var epsilonValue = new PyFloat(epsilon);
                    arguments["gamma"] = gammaValue;
                    arguments["epsilon"] = epsilonValue;
                    return constructor.Invoke(new[] { env }, arguments);
                }

                /// <summary><c>wrappers.TimeAwareObservation(env, flatten=flatten, normalize_time=normalize_time)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="flatten">Whether the observation and time are flattened.</param>
                /// <param name="normalize_time">Whether the time is the fraction of the limit.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown when no step limit is known (<c>ValueError</c>).</exception>
                internal static PyObject TimeAwareObservation(PyObject env, bool flatten = true, bool normalize_time = false) {
                    using PyObject constructor = Module.GetAttr("TimeAwareObservation");
                    using var arguments = new PyDict();
                    using PyObject flattenValue = flatten.ToPython();
                    using PyObject normalizeValue = normalize_time.ToPython();
                    arguments["flatten"] = flattenValue;
                    arguments["normalize_time"] = normalizeValue;
                    return constructor.Invoke(new[] { env }, arguments);
                }

                /// <summary><c>wrappers.FlattenObservation(env)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown when the construction fails.</exception>
                internal static PyObject FlattenObservation(PyObject env) {
                    using PyObject constructor = Module.GetAttr("FlattenObservation");
                    return constructor.Invoke(env);
                }

                /// <summary><c>wrappers.TransformObservation(env, func, observation_space)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="func">The Python function; stays owned by the caller.</param>
                /// <param name="observation_space">The space, or Python's <c>None</c>; stays owned by the caller.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown when the construction fails.</exception>
                internal static PyObject TransformObservation(PyObject env, PyObject func, PyObject observation_space) =>
                    Construct("TransformObservation", env, ("func", func), ("observation_space", observation_space));

                /// <summary><c>wrappers.FilterObservation(env, filter_keys)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="filter_keys">The keys, converted by <see cref="Oracle.PyConvert.ToPython"/> (a value tuple becomes a tuple, a list a list) or a <see cref="PyObject"/> passed as it is.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for keys the space refuses (<c>TypeError</c>, <c>ValueError</c>).</exception>
                internal static PyObject FilterObservation(PyObject env, object? filter_keys) => Construct("FilterObservation", env, ("filter_keys", filter_keys));

                /// <summary><c>wrappers.GrayscaleObservation(env, keep_dim=keep_dim)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="keep_dim">Whether the channel axis is kept.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a space that is no uint8 RGB image.</exception>
                internal static PyObject GrayscaleObservation(PyObject env, bool keep_dim = false) => Construct("GrayscaleObservation", env, ("keep_dim", keep_dim));

                /// <summary><c>wrappers.ReshapeObservation(env, shape)</c>, the shape as a Python tuple.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="shape">The new shape.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a shape whose product differs (<c>ValueError</c>).</exception>
                internal static PyObject ReshapeObservation(PyObject env, long[] shape) {
                    using PyObject shapeTuple = TupleOf(shape);
                    return Construct("ReshapeObservation", env, ("shape", shapeTuple));
                }

                /// <summary><c>wrappers.ResizeObservation(env, shape)</c>, the shape as a Python tuple.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="shape">The new <c>(height, width)</c>, any length (the wrapper refuses all but two).</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a space or shape the wrapper refuses (<c>TypeError</c>, <c>ValueError</c>).</exception>
                internal static PyObject ResizeObservation(PyObject env, long[] shape) {
                    using PyObject tuple = TupleOf(shape);
                    return Construct("ResizeObservation", env, ("shape", tuple));
                }

                /// <summary><c>wrappers.RescaleObservation(env, min_obs, max_obs)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="min_obs">The lower bound: converted by <see cref="Oracle.PyConvert.ToPython"/>, or a <see cref="PyObject"/> (a NumPy scalar) passed as it is.</param>
                /// <param name="max_obs">The upper bound, in the same forms.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for bounds the space refuses.</exception>
                internal static PyObject RescaleObservation(PyObject env, object min_obs, object max_obs) =>
                    Construct("RescaleObservation", env, ("min_obs", min_obs), ("max_obs", max_obs));

                /// <summary><c>wrappers.DtypeObservation(env, dtype)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="dtype">The dtype: a <see cref="PyObject"/> (a NumPy type or dtype) or a dtype name.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a space of another kind (<c>TypeError</c>).</exception>
                internal static PyObject DtypeObservation(PyObject env, object dtype) => Construct("DtypeObservation", env, ("dtype", dtype));

                /// <summary><c>wrappers.AddRenderObservation(env, render_only=..., render_key=..., obs_key=...)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="render_only">Whether the frame replaces the observation.</param>
                /// <param name="render_key">The frame's key.</param>
                /// <param name="obs_key">The observation's key.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a render mode that gives no array.</exception>
                internal static PyObject AddRenderObservation(PyObject env, bool render_only = true, string render_key = "pixels", string obs_key = "state") =>
                    Construct("AddRenderObservation", env, ("render_only", render_only), ("render_key", render_key), ("obs_key", obs_key));

                /// <summary><c>wrappers.DiscretizeObservation(env, bins, multidiscrete=...)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="bins">An int, or a value tuple of ints (a Python tuple).</param>
                /// <param name="multidiscrete">Whether observations are MultiDiscrete.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for an unbounded space or mismatched bins.</exception>
                internal static PyObject DiscretizeObservation(PyObject env, object bins, bool multidiscrete = false) =>
                    Construct("DiscretizeObservation", env, ("bins", bins), ("multidiscrete", multidiscrete));

                /// <summary><c>wrappers.TransformAction(env, func, action_space)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="func">The Python function; stays owned by the caller.</param>
                /// <param name="action_space">The space, or Python's <c>None</c>; stays owned by the caller.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown when the construction fails.</exception>
                internal static PyObject TransformAction(PyObject env, PyObject func, PyObject action_space) =>
                    Construct("TransformAction", env, ("func", func), ("action_space", action_space));

                /// <summary><c>wrappers.ClipAction(env)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for an action space that is no Box (<c>TypeError</c>).</exception>
                internal static PyObject ClipAction(PyObject env) => Construct("ClipAction", env);

                /// <summary><c>wrappers.RescaleAction(env, min_action, max_action)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="min_action">The lower bound: converted by <see cref="Oracle.PyConvert.ToPython"/>, or a <see cref="PyObject"/> passed as it is.</param>
                /// <param name="max_action">The upper bound, in the same forms.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for bounds the space refuses, or equal bounds (<c>InvalidBound</c>).</exception>
                internal static PyObject RescaleAction(PyObject env, object min_action, object max_action) =>
                    Construct("RescaleAction", env, ("min_action", min_action), ("max_action", max_action));

                /// <summary><c>wrappers.DiscretizeAction(env, bins, multidiscrete=...)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="bins">An int, or a value tuple of ints (a Python tuple).</param>
                /// <param name="multidiscrete">Whether actions are MultiDiscrete.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for an unbounded space or mismatched bins.</exception>
                internal static PyObject DiscretizeAction(PyObject env, object bins, bool multidiscrete = false) =>
                    Construct("DiscretizeAction", env, ("bins", bins), ("multidiscrete", multidiscrete));

                /// <summary><c>wrappers.TransformReward(env, func)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="func">The Python function; stays owned by the caller.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown when the construction fails.</exception>
                internal static PyObject TransformReward(PyObject env, PyObject func) => Construct("TransformReward", env, ("func", func));

                /// <summary><c>wrappers.ClipReward(env, min_reward, max_reward)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="min_reward">The lower bound, or <see langword="null"/> (Python's <c>None</c>).</param>
                /// <param name="max_reward">The upper bound, or <see langword="null"/>.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for no bounds or reversed ones (<c>InvalidBound</c>).</exception>
                internal static PyObject ClipReward(PyObject env, object? min_reward, object? max_reward) =>
                    Construct("ClipReward", env, ("min_reward", min_reward), ("max_reward", max_reward));

                /// <summary><c>wrappers.AddWhiteNoise(env, probability_of_noise_per_pixel, is_noise_grayscale=...)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="probability_of_noise_per_pixel">The probability that a pixel is noise.</param>
                /// <param name="is_noise_grayscale">Whether the noise is gray.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a probability outside [0, 1) (<c>InvalidProbability</c>).</exception>
                internal static PyObject AddWhiteNoise(PyObject env, double probability_of_noise_per_pixel, bool is_noise_grayscale = false) =>
                    Construct("AddWhiteNoise", env, ("probability_of_noise_per_pixel", probability_of_noise_per_pixel), ("is_noise_grayscale", is_noise_grayscale));

                /// <summary><c>wrappers.ObstructView(env, obstructed_pixels_ratio, obstruction_width, is_noise_grayscale=...)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="obstructed_pixels_ratio">The share of pixels to cover.</param>
                /// <param name="obstruction_width">The patch side.</param>
                /// <param name="is_noise_grayscale">Whether the noise is gray.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a ratio outside [0, 1) or a width below 1 (<c>ValueError</c>).</exception>
                internal static PyObject ObstructView(PyObject env, double obstructed_pixels_ratio, long obstruction_width, bool is_noise_grayscale = false) =>
                    Construct("ObstructView", env, ("obstructed_pixels_ratio", obstructed_pixels_ratio), ("obstruction_width", obstruction_width), ("is_noise_grayscale", is_noise_grayscale));

                /// <summary><c>wrappers.HumanRendering(env)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a render mode it cannot show or metadata without <c>render_fps</c> (<c>ValueError</c>).</exception>
                internal static PyObject HumanRendering(PyObject env) => Construct("HumanRendering", env);

                /// <summary><c>wrappers.RecordVideo(env, video_folder, episode_trigger=..., step_trigger=..., video_length=..., name_prefix=...)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="video_folder">The folder.</param>
                /// <param name="episode_trigger">A Python function, or <see langword="null"/> (<c>None</c>); stays owned by the caller.</param>
                /// <param name="step_trigger">A Python function, or <see langword="null"/>; stays owned by the caller.</param>
                /// <param name="video_length">The frames per video, 0 for whole episodes.</param>
                /// <param name="name_prefix">The name prefix.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a render mode without images (<c>ValueError</c>) or without moviepy (<c>DependencyNotInstalled</c>).</exception>
                internal static PyObject RecordVideo(PyObject env, string video_folder, PyObject? episode_trigger, PyObject? step_trigger, long video_length = 0, string name_prefix = "rl-video") =>
                    Construct("RecordVideo", env, ("video_folder", video_folder), ("episode_trigger", episode_trigger), ("step_trigger", step_trigger),
                        ("video_length", video_length), ("name_prefix", name_prefix));

                /// <summary><c>wrappers.DelayObservation(env, delay=delay)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="delay">The delay in steps.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a negative delay (<c>ValueError</c>).</exception>
                internal static PyObject DelayObservation(PyObject env, long delay) => Construct("DelayObservation", env, ("delay", delay));

                /// <summary><c>wrappers.FrameStackObservation(env, stack_size, padding_type=padding_type)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="stack_size">The number of observations stacked.</param>
                /// <param name="padding_type"><c>"reset"</c>, <c>"zero"</c>, or a padding element (a <see cref="PyObject"/> stays the caller's; anything else is converted).</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a non-positive size or an unknown padding (<c>ValueError</c>).</exception>
                internal static PyObject FrameStackObservation(PyObject env, long stack_size, object? padding_type = null) =>
                    Construct("FrameStackObservation", env, ("stack_size", stack_size), ("padding_type", padding_type ?? "reset"));

                /// <summary><c>wrappers.MaxAndSkipObservation(env, skip=skip)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="skip">The number of steps each action is repeated.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a skip below 2 or a space without a shape (<c>ValueError</c>).</exception>
                internal static PyObject MaxAndSkipObservation(PyObject env, long skip = 4) => Construct("MaxAndSkipObservation", env, ("skip", skip));

                /// <summary><c>wrappers.StickyAction(env, repeat_action_probability, repeat_action_duration=...)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="repeat_action_probability">The probability that a run of repeats starts.</param>
                /// <param name="repeat_action_duration">An int, or a Python tuple or list built by the caller (a <see cref="PyObject"/> stays the caller's).</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for an invalid probability or duration (<c>InvalidProbability</c>, <c>ValueError</c>, <c>InvalidBound</c>).</exception>
                internal static PyObject StickyAction(PyObject env, double repeat_action_probability, object? repeat_action_duration = null) =>
                    Construct("StickyAction", env, ("repeat_action_probability", repeat_action_probability), ("repeat_action_duration", repeat_action_duration ?? 1L));

                /// <summary><c>wrappers.RepeatAction(env, num_repeats=num_repeats)</c>.</summary>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="num_repeats">The number of steps each action is taken.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown for a count below 1 (<c>ValueError</c>).</exception>
                internal static PyObject RepeatAction(PyObject env, long num_repeats) => Construct("RepeatAction", env, ("num_repeats", num_repeats));

                /// <summary>
                ///     Calls a wrapper class of <c>gymnasium.wrappers</c> with the env and keyword arguments: a <see cref="PyObject"/>
                ///     value is passed as it is (and stays the caller's), anything else is converted by
                ///     <see cref="Oracle.PyConvert.ToPython"/> and released after the call.
                /// </summary>
                /// <param name="name">The class name.</param>
                /// <param name="env">The env; the wrapper keeps its own reference.</param>
                /// <param name="kwargs">The keyword arguments, in order.</param>
                /// <returns>A new owned reference to the wrapper.</returns>
                /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                private static PyObject Construct(string name, PyObject env, params (string Key, object? Value)[] kwargs) {
                    using PyObject constructor = Module.GetAttr(name);
                    using var arguments = new PyDict();
                    var converted = new List<PyObject>();
                    try {
                        foreach ((string key, object? value) in kwargs) {
                            if (value is PyObject given) {
                                arguments[key] = given;
                                continue;
                            }

                            PyObject owned = Oracle.PyConvert.ToPython(value);
                            converted.Add(owned);
                            arguments[key] = owned;
                        }

                        return constructor.Invoke(new[] { env }, arguments);
                    } finally {
                        foreach (PyObject owned in converted)
                            owned.Dispose();
                    }
                }

                /// <summary>A Python tuple of ints, as Gymnasium's shape arguments are.</summary>
                /// <param name="items">The ints.</param>
                /// <returns>A new owned reference to the tuple.</returns>
                private static PyObject TupleOf(long[] items) {
                    PyObject[] ints = items.Select(item => (PyObject)new PyInt(item)).ToArray();
                    try {
                        // The tuple takes its own references to the items.
                        return new PyTuple(ints);
                    } finally {
                        foreach (PyObject item in ints)
                            item.Dispose();
                    }
                }

                /// <summary><c>gymnasium.wrappers.vector</c>: the vector wrappers, each built over a vector env with keyword arguments.</summary>
                internal static class vector {
                    /// <summary>The cached module; never dispose it.</summary>
                    private static PyObject VectorModule => PythonRuntime.Import("gymnasium.wrappers.vector");

                    /// <summary><c>vector.TransformObservation(env, func, observation_space=..., single_observation_space=...)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="func">The Python function of the batch; stays owned by the caller.</param>
                    /// <param name="observation_space">The batched space, or <see langword="null"/>; stays owned by the caller.</param>
                    /// <param name="single_observation_space">The single space, or <see langword="null"/>; stays owned by the caller.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject TransformObservation(PyObject env, PyObject func, PyObject? observation_space = null, PyObject? single_observation_space = null) =>
                        ConstructVector("TransformObservation", env, ("func", func), ("observation_space", observation_space), ("single_observation_space", single_observation_space));

                    /// <summary><c>vector.FilterObservation(env, filter_keys)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="filter_keys">The keys or positions; a <see cref="PyObject"/> passes as it is, anything else is converted.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject FilterObservation(PyObject env, object filter_keys) => ConstructVector("FilterObservation", env, ("filter_keys", filter_keys));

                    /// <summary><c>vector.FlattenObservation(env)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject FlattenObservation(PyObject env) => ConstructVector("FlattenObservation", env);

                    /// <summary><c>vector.GrayscaleObservation(env, keep_dim=keep_dim)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="keep_dim">Whether the channel axis is kept.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject GrayscaleObservation(PyObject env, bool keep_dim = false) => ConstructVector("GrayscaleObservation", env, ("keep_dim", keep_dim));

                    /// <summary><c>vector.ResizeObservation(env, shape)</c>, the shape a Python tuple.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="shape">The new <c>(height, width)</c>.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject ResizeObservation(PyObject env, long[] shape) {
                        using PyObject tuple = TupleOf(shape);
                        return ConstructVector("ResizeObservation", env, ("shape", tuple));
                    }

                    /// <summary><c>vector.ReshapeObservation(env, shape)</c>, the shape a Python tuple.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="shape">The new single shape.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject ReshapeObservation(PyObject env, long[] shape) {
                        using PyObject tuple = TupleOf(shape);
                        return ConstructVector("ReshapeObservation", env, ("shape", tuple));
                    }

                    /// <summary><c>vector.RescaleObservation(env, min_obs, max_obs)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="min_obs">The lower bound.</param>
                    /// <param name="max_obs">The upper bound.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject RescaleObservation(PyObject env, object min_obs, object max_obs) =>
                        ConstructVector("RescaleObservation", env, ("min_obs", min_obs), ("max_obs", max_obs));

                    /// <summary><c>vector.DtypeObservation(env, dtype)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="dtype">The dtype's name.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject DtypeObservation(PyObject env, string dtype) => ConstructVector("DtypeObservation", env, ("dtype", dtype));

                    /// <summary><c>vector.TransformAction(env, func, action_space=..., single_action_space=...)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="func">The Python function of the batch; stays owned by the caller.</param>
                    /// <param name="action_space">The batched space, or <see langword="null"/>; stays owned by the caller.</param>
                    /// <param name="single_action_space">The single space, or <see langword="null"/>; stays owned by the caller.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject TransformAction(PyObject env, PyObject func, PyObject? action_space = null, PyObject? single_action_space = null) =>
                        ConstructVector("TransformAction", env, ("func", func), ("action_space", action_space), ("single_action_space", single_action_space));

                    /// <summary><c>vector.ClipAction(env)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject ClipAction(PyObject env) => ConstructVector("ClipAction", env);

                    /// <summary><c>vector.RescaleAction(env, min_action, max_action)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="min_action">The lower bound.</param>
                    /// <param name="max_action">The upper bound.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject RescaleAction(PyObject env, object min_action, object max_action) =>
                        ConstructVector("RescaleAction", env, ("min_action", min_action), ("max_action", max_action));

                    /// <summary><c>vector.TransformReward(env, func)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="func">The Python function of the reward array; stays owned by the caller.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject TransformReward(PyObject env, PyObject func) => ConstructVector("TransformReward", env, ("func", func));

                    /// <summary><c>vector.ClipReward(env, min_reward, max_reward)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="min_reward">The lower bound, or <see langword="null"/>.</param>
                    /// <param name="max_reward">The upper bound, or <see langword="null"/>.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject ClipReward(PyObject env, object? min_reward, object? max_reward) =>
                        ConstructVector("ClipReward", env, ("min_reward", min_reward), ("max_reward", max_reward));

                    /// <summary><c>vector.NormalizeObservation(env, epsilon=epsilon)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="epsilon">The variance offset.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject NormalizeObservation(PyObject env, double epsilon = 1e-8) => ConstructVector("NormalizeObservation", env, ("epsilon", epsilon));

                    /// <summary><c>vector.NormalizeReward(env, gamma=gamma, epsilon=epsilon)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="gamma">The discount.</param>
                    /// <param name="epsilon">The variance offset.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject NormalizeReward(PyObject env, double gamma = 0.99, double epsilon = 1e-8) =>
                        ConstructVector("NormalizeReward", env, ("gamma", gamma), ("epsilon", epsilon));

                    /// <summary><c>vector.RecordEpisodeStatistics(env, buffer_length=..., stats_key=...)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="buffer_length">How many episodes the queues keep.</param>
                    /// <param name="stats_key">The info key.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject RecordEpisodeStatistics(PyObject env, long buffer_length = 100, string stats_key = "episode") =>
                        ConstructVector("RecordEpisodeStatistics", env, ("buffer_length", buffer_length), ("stats_key", stats_key));

                    /// <summary><c>vector.DictInfoToList(env)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject DictInfoToList(PyObject env) => ConstructVector("DictInfoToList", env);

                    /// <summary><c>vector.HumanRendering(env, screen_size=...)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="screen_size">The window's <c>(width, height)</c>, or <see langword="null"/>.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject HumanRendering(PyObject env, long[]? screen_size = null) {
                        using PyObject? size = screen_size is null ? null : TupleOf(screen_size);
                        return ConstructVector("HumanRendering", env, ("screen_size", size));
                    }

                    /// <summary><c>vector.RecordVideo(env, video_folder, video_aspect_ratio=..., record_first_only=..., episode_trigger=..., step_trigger=..., video_length=...)</c>.</summary>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="video_folder">The folder.</param>
                    /// <param name="video_aspect_ratio">The mosaic's aspect.</param>
                    /// <param name="record_first_only">Whether only the first sub-env is recorded.</param>
                    /// <param name="episode_trigger">A Python function, or <see langword="null"/>; stays owned by the caller.</param>
                    /// <param name="step_trigger">A Python function, or <see langword="null"/>; stays owned by the caller.</param>
                    /// <param name="video_length">The frames per video, 0 for whole episodes.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject RecordVideo(PyObject env, string video_folder, long[] video_aspect_ratio, bool record_first_only, PyObject? episode_trigger,
                        PyObject? step_trigger, long video_length = 0) {
                        using PyObject ratio = TupleOf(video_aspect_ratio);
                        return ConstructVector("RecordVideo", env, ("video_folder", video_folder), ("video_aspect_ratio", ratio), ("record_first_only", record_first_only),
                            ("episode_trigger", episode_trigger), ("step_trigger", step_trigger), ("video_length", video_length));
                    }

                    /// <summary>
                    ///     Calls a class of <c>gymnasium.wrappers.vector</c> with the env and keyword arguments: a <see cref="PyObject"/>
                    ///     value is passed as it is (and stays the caller's), anything else is converted and released after the call.
                    /// </summary>
                    /// <param name="name">The class name.</param>
                    /// <param name="env">The vector env; the wrapper keeps its own reference.</param>
                    /// <param name="kwargs">The keyword arguments, in order.</param>
                    /// <returns>A new owned reference to the wrapper.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    private static PyObject ConstructVector(string name, PyObject env, params (string Key, object? Value)[] kwargs) {
                        using PyObject constructor = VectorModule.GetAttr(name);
                        using var arguments = new PyDict();
                        var converted = new List<PyObject>();
                        try {
                            foreach ((string key, object? value) in kwargs) {
                                if (value is PyObject given) {
                                    arguments[key] = given;
                                    continue;
                                }

                                PyObject owned = Oracle.PyConvert.ToPython(value);
                                converted.Add(owned);
                                arguments[key] = owned;
                            }

                            return constructor.Invoke(new[] { env }, arguments);
                        } finally {
                            foreach (PyObject owned in converted)
                                owned.Dispose();
                        }
                    }
                }

                /// <summary><c>gymnasium.wrappers.utils</c>.</summary>
                internal static class utils {
                    /// <summary>The cached module; never dispose it.</summary>
                    private static PyObject UtilsModule => PythonRuntime.Import("gymnasium.wrappers.utils");

                    /// <summary><c>utils.create_zero_array(space)</c>.</summary>
                    /// <param name="space">The space; stays owned by the caller.</param>
                    /// <returns>A new owned reference to the zero element.</returns>
                    /// <exception cref="PythonException">Thrown for a space without a registered zero (<c>CustomSpaceError</c>).</exception>
                    internal static PyObject create_zero_array(PyObject space) {
                        using PyObject function = UtilsModule.GetAttr("create_zero_array");
                        return function.Invoke(space);
                    }

                    /// <summary><c>utils.rescale_box(box, new_min, new_max)</c>.</summary>
                    /// <param name="box">The Box; stays owned by the caller.</param>
                    /// <param name="new_min">The new lower bound; stays owned by the caller.</param>
                    /// <param name="new_max">The new upper bound; stays owned by the caller.</param>
                    /// <returns>A new owned reference to the <c>(box, forward, backward)</c> tuple.</returns>
                    /// <exception cref="PythonException">Thrown for bounds the box refuses.</exception>
                    internal static PyObject rescale_box(PyObject box, PyObject new_min, PyObject new_max) {
                        using PyObject function = UtilsModule.GetAttr("rescale_box");
                        return function.Invoke(box, new_min, new_max);
                    }
                }

                /// <summary><c>gymnasium.wrappers.common</c>, where the common wrappers are defined.</summary>
                internal static class common {
                    /// <summary><c>OrderEnforcing</c> instance members.</summary>
                    internal static class OrderEnforcing {
                        /// <summary><c>env.has_reset</c>.</summary>
                        /// <param name="env">The wrapper.</param>
                        /// <returns>A new owned reference to the bool.</returns>
                        /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                        internal static PyObject has_reset(PyObject env) => env.GetAttr("has_reset");
                    }
                }
            }

            /// <summary><c>gymnasium.spaces</c>.</summary>
            internal static class spaces {
                /// <summary>The cached module; never dispose it.</summary>
                private static PyObject Module => PythonRuntime.Import("gymnasium.spaces");

                /// <summary><c>spaces.Discrete(n, seed=seed, start=start)</c>.</summary>
                /// <param name="n">The number of elements.</param>
                /// <param name="seed">The space's seed, or <see langword="null"/>.</param>
                /// <param name="start">The smallest element.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the constructor raises (for example <c>n &lt;= 0</c>).</exception>
                internal static PyObject Discrete(long n, long? seed = null, long start = 0) {
                    using PyObject constructor = Module.GetAttr("Discrete");
                    using var count = new PyInt(n);
                    using var arguments = new PyDict();
                    using PyObject seedValue = Oracle.PyConvert.ToPython(seed);
                    using var startValue = new PyInt(start);
                    arguments["seed"] = seedValue;
                    arguments["start"] = startValue;
                    return constructor.Invoke(new PyObject[] { count }, arguments);
                }

                /// <summary><c>spaces.Discrete(n, seed=seed, start=start, dtype=dtype)</c>.</summary>
                /// <param name="n">The number of elements.</param>
                /// <param name="seed">The space's seed, or <see langword="null"/>.</param>
                /// <param name="start">The smallest element.</param>
                /// <param name="dtype">The integer dtype; stays owned by the caller.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                internal static PyObject Discrete(long n, long? seed, long start, PyObject dtype) {
                    using PyObject constructor = Module.GetAttr("Discrete");
                    using var count = new PyInt(n);
                    using var arguments = new PyDict();
                    using PyObject seedValue = Oracle.PyConvert.ToPython(seed);
                    using var startValue = new PyInt(start);
                    arguments["seed"] = seedValue;
                    arguments["start"] = startValue;
                    arguments["dtype"] = dtype;
                    return constructor.Invoke(new PyObject[] { count }, arguments);
                }

                /// <summary><c>spaces.Box(low, high, shape, dtype, seed=seed)</c> with scalar bounds.</summary>
                /// <param name="low">
                ///     The lower bound of every element, converted by <see cref="Oracle.PyConvert.ToPython"/>: a
                ///     <see langword="double"/> becomes a Python <c>float</c> (<c>-inf</c> for unbounded) and a
                ///     <see langword="long"/> a Python <c>int</c>, so <c>Box(0, 5, (8,), np.int32)</c> receives exactly the
                ///     literals a Gymnasium user writes (Box classifies int and float bounds by type).
                /// </param>
                /// <param name="high">The upper bound of every element, converted the same way.</param>
                /// <param name="shape">The shape.</param>
                /// <param name="dtype">The dtype, from <see cref="numpy.dtype"/>; stays owned by the caller.</param>
                /// <param name="seed">The space's seed, or <see langword="null"/>.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                /// <exception cref="ArgumentException">Thrown for a bound of a type <see cref="Oracle.PyConvert.ToPython"/> does not convert.</exception>
                internal static PyObject Box(object low, object high, long[] shape, PyObject dtype, long? seed = null) {
                    using PyObject lo = Oracle.PyConvert.ToPython(low);
                    using PyObject hi = Oracle.PyConvert.ToPython(high);
                    using PyObject dims = Oracle.PyConvert.ToTuple(shape);
                    return BoxCall(new PyObject[] { lo, hi, dims, dtype }, seed);
                }

                /// <summary><c>spaces.Box(low, high, dtype=dtype, seed=seed)</c> with array bounds (NumPy arrays, from NumSharp's interop).</summary>
                /// <param name="low">The lower bounds; stays owned by the caller.</param>
                /// <param name="high">The upper bounds; stays owned by the caller.</param>
                /// <param name="dtype">The dtype; stays owned by the caller.</param>
                /// <param name="seed">The space's seed, or <see langword="null"/>.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                internal static PyObject Box(PyObject low, PyObject high, PyObject dtype, long? seed = null) {
                    return BoxCall(new[] { low, high }, seed, dtype);
                }

                /// <summary>Invokes <c>spaces.Box</c> with the given positional arguments and the keyword ones.</summary>
                /// <param name="positional">The positional arguments; they stay owned by the caller.</param>
                /// <param name="seed">The seed keyword.</param>
                /// <param name="dtype">The dtype keyword, when it is not positional.</param>
                /// <returns>A new owned reference.</returns>
                private static PyObject BoxCall(PyObject[] positional, long? seed, PyObject? dtype = null) {
                    using PyObject constructor = Module.GetAttr("Box");
                    using var arguments = new PyDict();
                    using PyObject seedValue = Oracle.PyConvert.ToPython(seed);
                    arguments["seed"] = seedValue;
                    if (dtype != null)
                        arguments["dtype"] = dtype;
                    return constructor.Invoke(positional, arguments);
                }

                /// <summary><c>spaces.MultiBinary(n, seed=seed)</c>.</summary>
                /// <param name="n">The shape: a Python <c>int</c> or a list/tuple of ints; stays owned by the caller.</param>
                /// <param name="seed">The space's seed, or <see langword="null"/>.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                internal static PyObject MultiBinary(PyObject n, long? seed = null) {
                    using PyObject constructor = Module.GetAttr("MultiBinary");
                    using var arguments = new PyDict();
                    using PyObject seedValue = Oracle.PyConvert.ToPython(seed);
                    arguments["seed"] = seedValue;
                    return constructor.Invoke(new[] { n }, arguments);
                }

                /// <summary><c>spaces.MultiDiscrete(nvec, dtype=dtype, seed=seed, start=start)</c>.</summary>
                /// <param name="nvec">The counts: an array or a (nested) list; stays owned by the caller.</param>
                /// <param name="dtype">The dtype, or <see langword="null"/> for Gymnasium's default <c>np.int64</c>; stays owned by the caller.</param>
                /// <param name="seed">The space's seed, or <see langword="null"/>.</param>
                /// <param name="start">The starts, or <see langword="null"/>; stays owned by the caller.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                internal static PyObject MultiDiscrete(PyObject nvec, PyObject? dtype = null, long? seed = null, PyObject? start = null) {
                    using PyObject constructor = Module.GetAttr("MultiDiscrete");
                    using var arguments = new PyDict();
                    using PyObject seedValue = Oracle.PyConvert.ToPython(seed);
                    arguments["seed"] = seedValue;
                    if (dtype != null)
                        arguments["dtype"] = dtype;
                    if (start != null)
                        arguments["start"] = start;
                    return constructor.Invoke(new[] { nvec }, arguments);
                }

                /// <summary><c>spaces.Tuple(spaces, seed=seed)</c>.</summary>
                /// <param name="spaces">The subspaces, a Python tuple or list; stays owned by the caller.</param>
                /// <param name="seed">The space's seed, or <see langword="null"/>.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                internal static PyObject Tuple(PyObject spaces, long? seed = null) {
                    using PyObject constructor = Module.GetAttr("Tuple");
                    using var arguments = new PyDict();
                    using PyObject seedValue = Oracle.PyConvert.ToPython(seed);
                    arguments["seed"] = seedValue;
                    return constructor.Invoke(new[] { spaces }, arguments);
                }

                /// <summary><c>spaces.Dict(spaces, seed=seed, sort_keys=sort_keys)</c>.</summary>
                /// <param name="spaces">The subspaces: a <c>dict</c> or a list of <c>(key, space)</c> pairs; stays owned by the caller.</param>
                /// <param name="seed">The space's seed, or <see langword="null"/>.</param>
                /// <param name="sortKeys">Gymnasium's <c>sort_keys</c>.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                internal static PyObject Dict(PyObject spaces, long? seed = null, bool sortKeys = true) {
                    using PyObject constructor = Module.GetAttr("Dict");
                    using var arguments = new PyDict();
                    using PyObject seedValue = Oracle.PyConvert.ToPython(seed);
                    using PyObject sort = sortKeys.ToPython();
                    arguments["seed"] = seedValue;
                    arguments["sort_keys"] = sort;
                    return constructor.Invoke(new[] { spaces }, arguments);
                }

                /// <summary><c>spaces.Text(max_length, min_length=min_length, charset=charset, seed=seed)</c>.</summary>
                /// <param name="maxLength">The longest text.</param>
                /// <param name="minLength">The shortest text.</param>
                /// <param name="charset">The characters (a <c>str</c> or a <c>set</c>), or <see langword="null"/> for Gymnasium's alphanumeric default; stays owned by the caller.</param>
                /// <param name="seed">The space's seed, or <see langword="null"/>.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                internal static PyObject Text(long maxLength, long minLength = 1, PyObject? charset = null, long? seed = null) {
                    using PyObject constructor = Module.GetAttr("Text");
                    using var maximum = new PyInt(maxLength);
                    using var arguments = new PyDict();
                    using var minimum = new PyInt(minLength);
                    using PyObject seedValue = Oracle.PyConvert.ToPython(seed);
                    arguments["min_length"] = minimum;
                    arguments["seed"] = seedValue;
                    if (charset != null)
                        arguments["charset"] = charset;
                    return constructor.Invoke(new PyObject[] { maximum }, arguments);
                }

                /// <summary><c>spaces.Sequence(space, seed=seed, stack=stack)</c>.</summary>
                /// <param name="space">The feature space; stays owned by the caller.</param>
                /// <param name="seed">The space's seed, or <see langword="null"/>.</param>
                /// <param name="stack">Gymnasium's <c>stack</c>.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                internal static PyObject Sequence(PyObject space, long? seed = null, bool stack = false) {
                    using PyObject constructor = Module.GetAttr("Sequence");
                    using var arguments = new PyDict();
                    using PyObject seedValue = Oracle.PyConvert.ToPython(seed);
                    using PyObject stacked = stack.ToPython();
                    arguments["seed"] = seedValue;
                    arguments["stack"] = stacked;
                    return constructor.Invoke(new[] { space }, arguments);
                }

                /// <summary><c>spaces.Graph(node_space, edge_space, seed=seed)</c>.</summary>
                /// <param name="nodeSpace">The node feature space; stays owned by the caller.</param>
                /// <param name="edgeSpace">The edge feature space, or Python's <c>None</c>; stays owned by the caller.</param>
                /// <param name="seed">The space's seed, or <see langword="null"/>.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                internal static PyObject Graph(PyObject nodeSpace, PyObject edgeSpace, long? seed = null) {
                    using PyObject constructor = Module.GetAttr("Graph");
                    using var arguments = new PyDict();
                    using PyObject seedValue = Oracle.PyConvert.ToPython(seed);
                    arguments["seed"] = seedValue;
                    return constructor.Invoke(new[] { nodeSpace, edgeSpace }, arguments);
                }

                /// <summary><c>spaces.GraphInstance(nodes, edges, edge_links)</c>, a graph to test membership with.</summary>
                /// <param name="nodes">The node features; stays owned by the caller.</param>
                /// <param name="edges">The edge features or <c>None</c>; stays owned by the caller.</param>
                /// <param name="edgeLinks">The links or <c>None</c>; stays owned by the caller.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                internal static PyObject GraphInstance(PyObject nodes, PyObject edges, PyObject edgeLinks) {
                    using PyObject constructor = Module.GetAttr("GraphInstance");
                    return constructor.Invoke(nodes, edges, edgeLinks);
                }

                /// <summary><c>spaces.OneOf(spaces, seed=seed)</c>.</summary>
                /// <param name="spaces">The subspaces, a Python tuple or list; stays owned by the caller.</param>
                /// <param name="seed">The space's seed, or <see langword="null"/>.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                internal static PyObject OneOf(PyObject spaces, long? seed = null) {
                    using PyObject constructor = Module.GetAttr("OneOf");
                    using var arguments = new PyDict();
                    using PyObject seedValue = Oracle.PyConvert.ToPython(seed);
                    arguments["seed"] = seedValue;
                    return constructor.Invoke(new[] { spaces }, arguments);
                }

                /// <summary><c>gymnasium.spaces.utils</c>: flattening spaces and their elements.</summary>
                internal static class utils {
                    /// <summary>The cached module; never dispose it.</summary>
                    private static PyObject Module => PythonRuntime.Import("gymnasium.spaces.utils");

                    /// <summary><c>flatdim(space)</c>.</summary>
                    /// <param name="space">The space; stays owned by the caller.</param>
                    /// <returns>A new owned reference to the int.</returns>
                    /// <exception cref="PythonException">Thrown for a space that cannot be flattened.</exception>
                    internal static PyObject flatdim(PyObject space) {
                        using PyObject function = Module.GetAttr("flatdim");
                        return function.Invoke(space);
                    }

                    /// <summary><c>flatten(space, x)</c>.</summary>
                    /// <param name="space">The space; stays owned by the caller.</param>
                    /// <param name="x">The element; stays owned by the caller.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when flattening raises.</exception>
                    internal static PyObject flatten(PyObject space, PyObject x) {
                        using PyObject function = Module.GetAttr("flatten");
                        return function.Invoke(space, x);
                    }

                    /// <summary><c>unflatten(space, x)</c>.</summary>
                    /// <param name="space">The space; stays owned by the caller.</param>
                    /// <param name="x">The flattened element; stays owned by the caller.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when unflattening raises.</exception>
                    internal static PyObject unflatten(PyObject space, PyObject x) {
                        using PyObject function = Module.GetAttr("unflatten");
                        return function.Invoke(space, x);
                    }

                    /// <summary><c>flatten_space(space)</c>.</summary>
                    /// <param name="space">The space; stays owned by the caller.</param>
                    /// <returns>A new owned reference to the flattened space.</returns>
                    /// <exception cref="PythonException">Thrown for a space that cannot be flattened.</exception>
                    internal static PyObject flatten_space(PyObject space) {
                        using PyObject function = Module.GetAttr("flatten_space");
                        return function.Invoke(space);
                    }

                    /// <summary><c>is_space_dtype_shape_equiv(space_1, space_2)</c>.</summary>
                    /// <param name="space1">The first space; stays owned by the caller.</param>
                    /// <param name="space2">The second space; stays owned by the caller.</param>
                    /// <returns>A new owned reference to the boolean.</returns>
                    /// <exception cref="PythonException">Thrown when the check raises.</exception>
                    internal static PyObject is_space_dtype_shape_equiv(PyObject space1, PyObject space2) {
                        using PyObject function = Module.GetAttr("is_space_dtype_shape_equiv");
                        return function.Invoke(space1, space2);
                    }
                }

                /// <summary><c>gymnasium.spaces.graph</c>, where <c>Graph</c> is defined.</summary>
                internal static class graph {
                    /// <summary><c>Graph</c> members.</summary>
                    internal static class Graph {
                        /// <summary><c>space.sample(mask=mask, probability=probability, num_nodes=num_nodes, num_edges=num_edges)</c>.</summary>
                        /// <param name="space">The graph space.</param>
                        /// <param name="mask">The mask pair, or <see langword="null"/>; stays owned by the caller.</param>
                        /// <param name="probability">The probability pair, or <see langword="null"/>; stays owned by the caller.</param>
                        /// <param name="numNodes">The number of nodes.</param>
                        /// <param name="numEdges">The number of edges, or <see langword="null"/> to draw it.</param>
                        /// <returns>A new owned reference to the <c>GraphInstance</c>.</returns>
                        /// <exception cref="PythonException">Thrown when sampling raises.</exception>
                        internal static PyObject sample(PyObject space, PyObject? mask, PyObject? probability, long numNodes, long? numEdges) {
                            using PyObject method = space.GetAttr("sample");
                            using var arguments = new PyDict();
                            using var nodes = new PyInt(numNodes);
                            using PyObject edges = Oracle.PyConvert.ToPython(numEdges);
                            if (mask != null)
                                arguments["mask"] = mask;
                            if (probability != null)
                                arguments["probability"] = probability;
                            arguments["num_nodes"] = nodes;
                            arguments["num_edges"] = edges;
                            return method.Invoke(Array.Empty<PyObject>(), arguments);
                        }
                    }
                }

                /// <summary><c>gymnasium.spaces.space</c>, where the <c>Space</c> base class is defined.</summary>
                internal static class space {
                    /// <summary><c>Space</c> protocol members, called on any space (Python dispatches them to the subclass).</summary>
                    internal static class Space {
                        /// <summary><c>space.sample()</c>, <c>space.sample(mask=mask)</c>, <c>space.sample(probability=probability)</c>, or both keywords.</summary>
                        /// <param name="space">The space.</param>
                        /// <param name="mask">The mask, or <see langword="null"/>; stays owned by the caller.</param>
                        /// <param name="probability">The probability mask, or <see langword="null"/>; stays owned by the caller.</param>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when sampling raises.</exception>
                        internal static PyObject sample(PyObject space, PyObject? mask = null, PyObject? probability = null) {
                            using PyObject method = space.GetAttr("sample");
                            if (mask is null && probability is null)
                                return method.Invoke();
                            using var arguments = new PyDict();
                            if (mask != null)
                                arguments["mask"] = mask;
                            if (probability != null)
                                arguments["probability"] = probability;
                            return method.Invoke(Array.Empty<PyObject>(), arguments);
                        }

                        /// <summary><c>space.seed(seed)</c> with a seed of any form (<c>None</c>, an int, a list, a dict).</summary>
                        /// <param name="space">The space.</param>
                        /// <param name="seed">The seed; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the seeds used.</returns>
                        /// <exception cref="PythonException">Thrown when seeding raises.</exception>
                        internal static PyObject seed(PyObject space, PyObject seed) {
                            using PyObject method = space.GetAttr("seed");
                            return method.Invoke(seed);
                        }

                        /// <summary><c>space.to_jsonable(sample_n)</c>.</summary>
                        /// <param name="space">The space.</param>
                        /// <param name="samples">A list of samples; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the JSON data.</returns>
                        /// <exception cref="PythonException">Thrown when the conversion raises.</exception>
                        internal static PyObject to_jsonable(PyObject space, PyObject samples) {
                            using PyObject method = space.GetAttr("to_jsonable");
                            return method.Invoke(samples);
                        }

                        /// <summary><c>space.from_jsonable(sample_n)</c>.</summary>
                        /// <param name="space">The space.</param>
                        /// <param name="json">The JSON data; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the list of samples.</returns>
                        /// <exception cref="PythonException">Thrown when the conversion raises.</exception>
                        internal static PyObject from_jsonable(PyObject space, PyObject json) {
                            using PyObject method = space.GetAttr("from_jsonable");
                            return method.Invoke(json);
                        }

                        /// <summary><c>space.is_np_flattenable</c>.</summary>
                        /// <param name="space">The space.</param>
                        /// <returns>A new owned reference to the boolean.</returns>
                        /// <exception cref="PythonException">Thrown when the property raises.</exception>
                        internal static PyObject is_np_flattenable(PyObject space) => space.GetAttr("is_np_flattenable");

                        /// <summary><c>space.contains(x)</c>.</summary>
                        /// <param name="space">The space.</param>
                        /// <param name="x">The candidate; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the boolean.</returns>
                        /// <exception cref="PythonException">Thrown when the check raises.</exception>
                        internal static PyObject contains(PyObject space, PyObject x) {
                            using PyObject method = space.GetAttr("contains");
                            return method.Invoke(x);
                        }

                        /// <summary><c>space.seed(seed)</c>.</summary>
                        /// <param name="space">The space.</param>
                        /// <param name="seed">The seed.</param>
                        /// <returns>A new owned reference to the seeds used.</returns>
                        /// <exception cref="PythonException">Thrown when seeding raises.</exception>
                        internal static PyObject seed(PyObject space, long seed) {
                            using PyObject method = space.GetAttr("seed");
                            using var value = new PyInt(seed);
                            return method.Invoke(value);
                        }

                        /// <summary><c>space.np_random</c>.</summary>
                        /// <param name="space">The space.</param>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                        internal static PyObject np_random(PyObject space) => space.GetAttr("np_random");

                        /// <summary><c>space.shape</c>.</summary>
                        /// <param name="space">The space.</param>
                        /// <returns>A new owned reference to the shape tuple.</returns>
                        /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                        internal static PyObject shape(PyObject space) => space.GetAttr("shape");

                        /// <summary>
                        ///     <c>space.dtype</c>, a <c>numpy.dtype</c> (or <c>None</c> for spaces without one).
                        ///     <see cref="Oracle.ValueFacts.FromPython"/> describes a dtype by its array-interface string
                        ///     (<c>&lt;f4</c>), which is what NumSharp's <c>DType.str</c> spells.
                        /// </summary>
                        /// <param name="space">The space.</param>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                        internal static PyObject dtype(PyObject space) => space.GetAttr("dtype");
                    }
                }

                /// <summary><c>gymnasium.spaces.discrete</c>, where <c>Discrete</c> is defined.</summary>
                internal static class discrete {
                    /// <summary><c>Discrete</c> instance attributes.</summary>
                    internal static class Discrete {
                        /// <summary><c>space.n</c> (an <c>np.int64</c>).</summary>
                        /// <param name="space">The space.</param>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                        internal static PyObject n(PyObject space) => space.GetAttr("n");

                        /// <summary><c>space.start</c> (an <c>np.int64</c>).</summary>
                        /// <param name="space">The space.</param>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                        internal static PyObject start(PyObject space) => space.GetAttr("start");
                    }
                }

                /// <summary><c>gymnasium.spaces.box</c>, where <c>Box</c> is defined.</summary>
                internal static class box {
                    /// <summary><c>Box</c> instance attributes and methods.</summary>
                    internal static class Box {
                        /// <summary><c>space.low</c>.</summary>
                        /// <param name="space">The box.</param>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                        internal static PyObject low(PyObject space) => space.GetAttr("low");

                        /// <summary><c>space.high</c>.</summary>
                        /// <param name="space">The box.</param>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                        internal static PyObject high(PyObject space) => space.GetAttr("high");

                        /// <summary><c>space.bounded_below</c>.</summary>
                        /// <param name="space">The box.</param>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                        internal static PyObject bounded_below(PyObject space) => space.GetAttr("bounded_below");

                        /// <summary><c>space.bounded_above</c>.</summary>
                        /// <param name="space">The box.</param>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                        internal static PyObject bounded_above(PyObject space) => space.GetAttr("bounded_above");

                        /// <summary><c>space.is_bounded(manner)</c>.</summary>
                        /// <param name="space">The box.</param>
                        /// <param name="manner"><c>both</c>, <c>below</c> or <c>above</c>.</param>
                        /// <returns>A new owned reference to the boolean.</returns>
                        /// <exception cref="PythonException">Thrown when the call raises.</exception>
                        internal static PyObject is_bounded(PyObject space, string manner) {
                            using PyObject method = space.GetAttr("is_bounded");
                            using var text = new PyString(manner);
                            return method.Invoke(text);
                        }
                    }
                }
            }

            /// <summary><c>gymnasium.vector</c>.</summary>
            internal static class vector {
                /// <summary>
                ///     <c>VectorEnv</c> members a vector env has beyond an env's (reset, step, render, close and the spaces, metadata and
                ///     spec go through <see cref="Env"/>'s rows, which call them by name).
                /// </summary>
                internal static class VectorEnv {
                    /// <summary><c>envs.reset(seed=[...], options=options)</c>: one seed per sub-env, <c>None</c> keeping that sub-env's generator.</summary>
                    /// <param name="env">The vector env.</param>
                    /// <param name="seeds">The seeds.</param>
                    /// <param name="options">Reset options in Python spelling, or <see langword="null"/>.</param>
                    /// <returns>A new owned reference to <c>(observations, infos)</c>.</returns>
                    /// <exception cref="PythonException">Thrown when the reset raises (a list of the wrong length).</exception>
                    internal static PyObject reset(PyObject env, IReadOnlyList<long?> seeds, IReadOnlyDictionary<string, object?>? options = null) {
                        using PyObject method = env.GetAttr("reset");
                        using var arguments = new PyDict();
                        using PyObject seedList = Oracle.PyConvert.ToPython(seeds.Select(seed => (object?)seed).ToList());
                        arguments["seed"] = seedList;
                        using PyObject optionsValue = options is null ? Oracle.PyConvert.ToPython(null) : (PyObject)Oracle.PyConvert.ToKwargs(options);
                        arguments["options"] = optionsValue;
                        return method.Invoke(Array.Empty<PyObject>(), arguments);
                    }

                    /// <summary><c>envs.num_envs</c>.</summary>
                    /// <param name="env">The vector env.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                    internal static PyObject num_envs(PyObject env) => env.GetAttr("num_envs");

                    /// <summary><c>envs.single_observation_space</c>.</summary>
                    /// <param name="env">The vector env.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                    internal static PyObject single_observation_space(PyObject env) => env.GetAttr("single_observation_space");

                    /// <summary><c>envs.single_action_space</c>.</summary>
                    /// <param name="env">The vector env.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                    internal static PyObject single_action_space(PyObject env) => env.GetAttr("single_action_space");
                }

                /// <summary><c>SyncVectorEnv</c> members.</summary>
                internal static class SyncVectorEnv {
                    /// <summary><c>envs.get_attr(name)</c>: the attribute of every sub-env, as a tuple.</summary>
                    /// <param name="env">The vector env.</param>
                    /// <param name="name">The attribute.</param>
                    /// <returns>A new owned reference to the tuple.</returns>
                    /// <exception cref="PythonException">Thrown when a sub-env has no such attribute.</exception>
                    internal static PyObject get_attr(PyObject env, string name) {
                        using PyObject method = env.GetAttr("get_attr");
                        using var attribute = new PyString(name);
                        return method.Invoke(attribute);
                    }

                    /// <summary><c>envs.set_attr(name, values)</c>: one value per sub-env from a list or tuple, else the same value for all.</summary>
                    /// <param name="env">The vector env.</param>
                    /// <param name="name">The attribute.</param>
                    /// <param name="values">The values; stays owned by the caller.</param>
                    /// <returns>A new owned reference to <c>None</c>.</returns>
                    /// <exception cref="PythonException">Thrown for a list of the wrong length.</exception>
                    internal static PyObject set_attr(PyObject env, string name, PyObject values) {
                        using PyObject method = env.GetAttr("set_attr");
                        using var attribute = new PyString(name);
                        return method.Invoke(attribute, values);
                    }

                    /// <summary><c>envs.call(name)</c>: every sub-env's attribute, called when it is callable.</summary>
                    /// <param name="env">The vector env.</param>
                    /// <param name="name">The attribute or method.</param>
                    /// <returns>A new owned reference to the tuple of results.</returns>
                    /// <exception cref="PythonException">Thrown when a sub-env has no such attribute.</exception>
                    internal static PyObject call(PyObject env, string name) {
                        using PyObject method = env.GetAttr("call");
                        using var attribute = new PyString(name);
                        return method.Invoke(attribute);
                    }
                }

                /// <summary><c>AsyncVectorEnv</c>: its constructor and the members of its two-step protocol.</summary>
                internal static class AsyncVectorEnv {
                    /// <summary>The cached module; never dispose it.</summary>
                    private static PyObject Module => PythonRuntime.Import("gymnasium.vector");

                    /// <summary>
                    ///     <c>AsyncVectorEnv(env_fns, **kwargs)</c>: the workers are spawned processes, so every function must pickle
                    ///     (Gymnasium wraps them in <c>CloudpickleWrapper</c>).
                    /// </summary>
                    /// <param name="env_fns">A Python list of functions; stays owned by the caller.</param>
                    /// <param name="kwargs">Keyword arguments in Python spelling, or <see langword="null"/>; values converted by <see cref="Oracle.PyConvert.ToPython"/>.</param>
                    /// <returns>A new owned reference to the vector env.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    internal static PyObject New(PyObject env_fns, IReadOnlyDictionary<string, object?>? kwargs = null) {
                        using PyObject constructor = Module.GetAttr("AsyncVectorEnv");
                        using var arguments = Oracle.PyConvert.ToKwargs(kwargs);
                        return constructor.Invoke(new[] { env_fns }, arguments);
                    }

                    /// <summary><c>envs.reset_async(seed=seed)</c>.</summary>
                    /// <param name="env">The vector env.</param>
                    /// <param name="seed">The first sub-env's seed, or <see langword="null"/>.</param>
                    /// <returns>A new owned reference to <c>None</c>.</returns>
                    /// <exception cref="PythonException">Thrown when the call raises (a pending call, a closed env).</exception>
                    internal static PyObject reset_async(PyObject env, long? seed = null) {
                        using PyObject method = env.GetAttr("reset_async");
                        using var arguments = new PyDict();
                        using PyObject seedValue = Oracle.PyConvert.ToPython(seed);
                        arguments["seed"] = seedValue;
                        return method.Invoke(Array.Empty<PyObject>(), arguments);
                    }

                    /// <summary><c>envs.reset_wait(timeout=timeout)</c>.</summary>
                    /// <param name="env">The vector env.</param>
                    /// <param name="timeout">Seconds, or <see langword="null"/>.</param>
                    /// <returns>A new owned reference to <c>(observations, infos)</c>.</returns>
                    /// <exception cref="PythonException">Thrown when the call raises (no pending reset, a timeout, a sub-env's error).</exception>
                    internal static PyObject reset_wait(PyObject env, double? timeout = null) => Wait(env, "reset_wait", timeout);

                    /// <summary><c>envs.step_async(actions)</c>.</summary>
                    /// <param name="env">The vector env.</param>
                    /// <param name="actions">The batched actions; stays owned by the caller.</param>
                    /// <returns>A new owned reference to <c>None</c>.</returns>
                    /// <exception cref="PythonException">Thrown when the call raises (a pending call, a closed env, a length mismatch).</exception>
                    internal static PyObject step_async(PyObject env, PyObject actions) {
                        using PyObject method = env.GetAttr("step_async");
                        return method.Invoke(actions);
                    }

                    /// <summary><c>envs.step_wait(timeout=timeout)</c>.</summary>
                    /// <param name="env">The vector env.</param>
                    /// <param name="timeout">Seconds, or <see langword="null"/>.</param>
                    /// <returns>A new owned reference to the 5-tuple.</returns>
                    /// <exception cref="PythonException">Thrown when the call raises (no pending step, a timeout, a sub-env's error).</exception>
                    internal static PyObject step_wait(PyObject env, double? timeout = null) => Wait(env, "step_wait", timeout);

                    /// <summary><c>envs.call_async(name)</c>.</summary>
                    /// <param name="env">The vector env.</param>
                    /// <param name="name">The member's Python name.</param>
                    /// <returns>A new owned reference to <c>None</c>.</returns>
                    /// <exception cref="PythonException">Thrown when the call raises (a pending call, a closed env).</exception>
                    internal static PyObject call_async(PyObject env, string name) {
                        using PyObject method = env.GetAttr("call_async");
                        using var member = new PyString(name);
                        return method.Invoke(member);
                    }

                    /// <summary><c>envs.call_wait(timeout=timeout)</c>.</summary>
                    /// <param name="env">The vector env.</param>
                    /// <param name="timeout">Seconds, or <see langword="null"/>.</param>
                    /// <returns>A new owned reference to the tuple of results.</returns>
                    /// <exception cref="PythonException">Thrown when the call raises (no pending call, a timeout, a sub-env's error).</exception>
                    internal static PyObject call_wait(PyObject env, double? timeout = null) => Wait(env, "call_wait", timeout);

                    /// <summary><c>envs.close(terminate=terminate)</c>.</summary>
                    /// <param name="env">The vector env.</param>
                    /// <param name="terminate">Whether the worker processes are terminated rather than closed in turn.</param>
                    /// <returns>A new owned reference to <c>None</c>.</returns>
                    /// <exception cref="PythonException">Thrown when the close raises (a pending call's sub-env error).</exception>
                    internal static PyObject close(PyObject env, bool terminate = false) {
                        using PyObject method = env.GetAttr("close");
                        using var arguments = new PyDict();
                        using PyObject flag = Oracle.PyConvert.ToPython(terminate);
                        arguments["terminate"] = flag;
                        return method.Invoke(Array.Empty<PyObject>(), arguments);
                    }

                    /// <summary>A <c>*_wait(timeout=timeout)</c> method.</summary>
                    /// <param name="env">The vector env.</param>
                    /// <param name="name">The method.</param>
                    /// <param name="timeout">Seconds, or <see langword="null"/>.</param>
                    /// <returns>A new owned reference to the method's result.</returns>
                    /// <exception cref="PythonException">Thrown when the method raises.</exception>
                    private static PyObject Wait(PyObject env, string name, double? timeout) {
                        using PyObject method = env.GetAttr(name);
                        using var arguments = new PyDict();
                        using PyObject seconds = Oracle.PyConvert.ToPython(timeout);
                        arguments["timeout"] = seconds;
                        return method.Invoke(Array.Empty<PyObject>(), arguments);
                    }
                }

                /// <summary><c>gymnasium.vector.utils</c>: batching spaces and their samples.</summary>
                internal static class utils {
                    /// <summary>The cached module; never dispose it.</summary>
                    private static PyObject Module => PythonRuntime.Import("gymnasium.vector.utils");

                    /// <summary><c>batch_space(space, n)</c>.</summary>
                    /// <param name="space">The space; stays owned by the caller.</param>
                    /// <param name="n">The number of copies.</param>
                    /// <returns>A new owned reference to the batched space.</returns>
                    /// <exception cref="PythonException">Thrown when batching raises.</exception>
                    internal static PyObject batch_space(PyObject space, long n) {
                        using PyObject function = Module.GetAttr("batch_space");
                        using var count = new PyInt(n);
                        return function.Invoke(space, count);
                    }

                    /// <summary><c>batch_differing_spaces(spaces)</c>.</summary>
                    /// <param name="spaces">A list of spaces; stays owned by the caller.</param>
                    /// <returns>A new owned reference to the batched space.</returns>
                    /// <exception cref="PythonException">Thrown when batching raises.</exception>
                    internal static PyObject batch_differing_spaces(PyObject spaces) {
                        using PyObject function = Module.GetAttr("batch_differing_spaces");
                        return function.Invoke(spaces);
                    }

                    /// <summary><c>iterate(space, items)</c>, an iterator; drain it with <see cref="builtins.list"/>.</summary>
                    /// <param name="space">The batched space; stays owned by the caller.</param>
                    /// <param name="items">The batched sample; stays owned by the caller.</param>
                    /// <returns>A new owned reference to the iterator.</returns>
                    /// <exception cref="PythonException">Thrown when the space cannot iterate.</exception>
                    internal static PyObject iterate(PyObject space, PyObject items) {
                        using PyObject function = Module.GetAttr("iterate");
                        return function.Invoke(space, items);
                    }

                    /// <summary><c>concatenate(space, items, out)</c>.</summary>
                    /// <param name="space">The single space; stays owned by the caller.</param>
                    /// <param name="items">The samples, a list or tuple; stays owned by the caller.</param>
                    /// <param name="out">The destination from <see cref="create_empty_array"/>; stays owned by the caller.</param>
                    /// <returns>A new owned reference to the batch.</returns>
                    /// <exception cref="PythonException">Thrown when concatenating raises.</exception>
                    internal static PyObject concatenate(PyObject space, PyObject items, PyObject @out) {
                        using PyObject function = Module.GetAttr("concatenate");
                        return function.Invoke(space, items, @out);
                    }

                    /// <summary><c>create_empty_array(space, n)</c> with Gymnasium's default <c>np.zeros</c>.</summary>
                    /// <param name="space">The single space; stays owned by the caller.</param>
                    /// <param name="n">The number of envs.</param>
                    /// <returns>A new owned reference to the empty batch.</returns>
                    /// <exception cref="PythonException">Thrown when the space has no empty form.</exception>
                    internal static PyObject create_empty_array(PyObject space, long n) {
                        using PyObject function = Module.GetAttr("create_empty_array");
                        using var count = new PyInt(n);
                        return function.Invoke(space, count);
                    }

                    /// <summary><c>create_shared_memory(space, n=n)</c>: <c>multiprocessing</c> arrays of the batched layout.</summary>
                    /// <param name="space">The single space; stays owned by the caller.</param>
                    /// <param name="n">The number of sub-envs.</param>
                    /// <returns>A new owned reference to the buffer (an array, or a tuple or dict of them).</returns>
                    /// <exception cref="PythonException">Thrown for a space with no shared layout (<c>CustomSpaceError</c>, or <c>TypeError</c> for a dynamic shape).</exception>
                    internal static PyObject create_shared_memory(PyObject space, long n) {
                        using PyObject function = Module.GetAttr("create_shared_memory");
                        using var arguments = new PyDict();
                        using var count = new PyInt(n);
                        arguments["n"] = count;
                        return function.Invoke(new[] { space }, arguments);
                    }

                    /// <summary><c>write_to_shared_memory(space, index, value, shared_memory)</c>.</summary>
                    /// <param name="space">The single space; stays owned by the caller.</param>
                    /// <param name="index">The sub-env's slot.</param>
                    /// <param name="value">The observation; stays owned by the caller.</param>
                    /// <param name="shared_memory">The buffer; stays owned by the caller.</param>
                    /// <returns>A new owned reference to <c>None</c>.</returns>
                    /// <exception cref="PythonException">Thrown when the value does not fit the slot.</exception>
                    internal static PyObject write_to_shared_memory(PyObject space, long index, PyObject value, PyObject shared_memory) {
                        using PyObject function = Module.GetAttr("write_to_shared_memory");
                        using var slot = new PyInt(index);
                        return function.Invoke(space, slot, value, shared_memory);
                    }

                    /// <summary><c>read_from_shared_memory(space, shared_memory, n=n)</c>: views of the buffer, or decoded texts.</summary>
                    /// <param name="space">The single space; stays owned by the caller.</param>
                    /// <param name="shared_memory">The buffer; stays owned by the caller.</param>
                    /// <param name="n">The number of sub-envs.</param>
                    /// <returns>A new owned reference to the batch.</returns>
                    /// <exception cref="PythonException">Thrown for a space with no shared layout, or an index past a tuple batch (<c>OneOf</c>).</exception>
                    internal static PyObject read_from_shared_memory(PyObject space, PyObject shared_memory, long n) {
                        using PyObject function = Module.GetAttr("read_from_shared_memory");
                        using var arguments = new PyDict();
                        using var count = new PyInt(n);
                        arguments["n"] = count;
                        return function.Invoke(new[] { space, shared_memory }, arguments);
                    }
                }
            }

            /// <summary><c>gymnasium.utils</c>.</summary>
            internal static class utils {
                /// <summary>
                ///     <c>gymnasium.utils.play</c>; importing it imports pygame and tries matplotlib (switching it to <c>TkAgg</c>
                ///     when it is installed, with only a warning when it is not).
                /// </summary>
                internal static class play {
                    /// <summary>The module, imported on first use; never dispose it.</summary>
                    private static PyObject Module => PythonRuntime.Import("gymnasium.utils.play");

                    /// <summary><c>play.display_arr(screen, arr, video_size, transpose)</c>: draws the frame on the surface.</summary>
                    /// <param name="screen">The surface; stays owned by the caller.</param>
                    /// <param name="arr">The frame; stays owned by the caller.</param>
                    /// <param name="video_size">The size the frame is scaled to, <c>(width, height)</c>.</param>
                    /// <param name="transpose">Whether the frame's first two axes are swapped; <see langword="null"/> is Python's <c>None</c>.</param>
                    /// <exception cref="PythonException">Thrown when the call raises (the dtype assertion, pygame's shape and size errors).</exception>
                    internal static void display_arr(PyObject screen, PyObject arr, (long Width, long Height) video_size, bool? transpose) {
                        using PyObject function = Module.GetAttr("display_arr");
                        using PyObject size = Oracle.PyConvert.ToTuple(new[] { video_size.Width, video_size.Height });
                        using PyObject flag = Oracle.PyConvert.ToPython(transpose);
                        using PyObject _ = function.Invoke(screen, arr, size, flag);
                    }
                }

                /// <summary><c>gymnasium.utils.save_video</c>; importing it needs moviepy (or the test stub of <c>RenderingWrappersLiveParityTests</c>).</summary>
                internal static class save_video {
                    /// <summary>The module, imported on first use; never dispose it.</summary>
                    private static PyObject Module => PythonRuntime.Import("gymnasium.utils.save_video");

                    /// <summary><c>save_video.capped_cubic_video_schedule(episode_id)</c>.</summary>
                    /// <param name="episode_id">The episode number.</param>
                    /// <returns>Whether that episode is recorded.</returns>
                    /// <exception cref="PythonException">Thrown when the call raises (a negative id's <c>TypeError</c>).</exception>
                    internal static bool capped_cubic_video_schedule(long episode_id) {
                        using PyObject function = Module.GetAttr("capped_cubic_video_schedule");
                        using var id = new PyInt(episode_id);
                        using PyObject result = function.Invoke(id);
                        return result.IsTrue();
                    }

                    /// <summary><c>save_video.save_video(frames, video_folder, ..., fps=fps)</c>.</summary>
                    /// <param name="frames">A Python list of frames; stays owned by the caller.</param>
                    /// <param name="video_folder">The folder.</param>
                    /// <param name="episode_trigger">A Python function, or <see langword="null"/>; stays owned by the caller.</param>
                    /// <param name="step_trigger">A Python function, or <see langword="null"/>; stays owned by the caller.</param>
                    /// <param name="video_length">The frames per clip, or <see langword="null"/> for all.</param>
                    /// <param name="episode_index">The episode's number.</param>
                    /// <param name="step_starting_index">The step number of the first frame after the reset's.</param>
                    /// <param name="fps">The frame rate.</param>
                    /// <returns>A new owned reference to the result (<c>None</c>).</returns>
                    /// <exception cref="PythonException">Thrown when the call raises.</exception>
                    internal static PyObject save_video_(PyObject frames, string video_folder, PyObject? episode_trigger, PyObject? step_trigger, long? video_length,
                        long episode_index, long step_starting_index, double fps) {
                        using PyObject function = Module.GetAttr("save_video");
                        using var arguments = new PyDict();
                        var converted = new List<PyObject>();
                        try {
                            void Set(string key, object? value) {
                                if (value is PyObject given) {
                                    arguments[key] = given;
                                    return;
                                }

                                PyObject owned = Oracle.PyConvert.ToPython(value);
                                converted.Add(owned);
                                arguments[key] = owned;
                            }

                            Set("video_folder", video_folder);
                            Set("episode_trigger", episode_trigger);
                            Set("step_trigger", step_trigger);
                            Set("video_length", video_length);
                            Set("episode_index", episode_index);
                            Set("step_starting_index", step_starting_index);
                            Set("fps", fps);
                            return function.Invoke(new[] { frames }, arguments);
                        } finally {
                            foreach (PyObject owned in converted)
                                owned.Dispose();
                        }
                    }
                }

                /// <summary><c>gymnasium.utils.seeding</c>.</summary>
                internal static class seeding {
                    /// <summary><c>seeding.np_random(seed)</c>.</summary>
                    /// <param name="seed">The seed as a Python int (any size), or <see langword="null"/> for entropy; stays owned by the caller.</param>
                    /// <returns>A new owned reference to <c>(rng, np_seed)</c>.</returns>
                    /// <exception cref="PythonException">Thrown when the seed is rejected (<c>gymnasium.error.Error</c>).</exception>
                    internal static PyObject np_random(PyObject? seed) {
                        using PyObject function = PythonRuntime.Import("gymnasium.utils.seeding").GetAttr("np_random");
                        return seed is null ? function.Invoke() : function.Invoke(seed);
                    }
                }

                /// <summary><c>gymnasium.utils.env_match</c>: Gymnasium's own lockstep comparison of two envs.</summary>
                internal static class env_match {
                    /// <summary>
                    ///     <c>check_environments_match(env_a, env_b, num_steps, seed=seed, skip_render=skip_render,
                    ///     info_comparison=info_comparison)</c>: resets both with the seed, steps both with <c>env_a</c>'s sampled
                    ///     actions (resetting both whenever either ends), and asserts equal observations, rewards, flags, infos and,
                    ///     unless skipped or either render mode is <c>None</c>/<c>human</c>, frames.
                    /// </summary>
                    /// <param name="env_a">The env whose action space samples the actions; stays owned by the caller.</param>
                    /// <param name="env_b">The other env; stays owned by the caller.</param>
                    /// <param name="num_steps">How many steps to compare (0 compares the resets only).</param>
                    /// <param name="seed">The reset seed, also the seed of <c>env_a</c>'s action space.</param>
                    /// <param name="skip_render">Leave the frames out.</param>
                    /// <param name="info_comparison"><c>equivalence</c>, <c>superset</c>, <c>keys-equivalence</c>, <c>keys-superset</c> or <c>skip</c>.</param>
                    /// <returns>A new owned reference to <c>None</c>.</returns>
                    /// <exception cref="PythonException">Thrown with the first divergence as an <c>AssertionError</c> (its message names the step and both values).</exception>
                    internal static PyObject check_environments_match(PyObject env_a, PyObject env_b, long num_steps, long seed = 0, bool skip_render = false,
                        string info_comparison = "equivalence") {
                        using PyObject function = PythonRuntime.Import("gymnasium.utils.env_match").GetAttr("check_environments_match");
                        using var steps = new PyInt(num_steps);
                        using var arguments = new PyDict();
                        using var seedValue = new PyInt(seed);
                        using PyObject skipRender = skip_render.ToPython();
                        using var comparison = new PyString(info_comparison);
                        arguments["seed"] = seedValue;
                        arguments["skip_render"] = skipRender;
                        arguments["info_comparison"] = comparison;
                        return function.Invoke(new[] { env_a, env_b, steps }, arguments);
                    }
                }

                /// <summary><c>gymnasium.utils.step_api_compatibility</c>: conversions between the done and terminated/truncated step APIs.</summary>
                internal static class step_api_compatibility {
                    /// <summary>The cached module; never dispose it.</summary>
                    private static PyObject Module => PythonRuntime.Import("gymnasium.utils.step_api_compatibility");

                    /// <summary><c>convert_to_done_step_api(step_returns)</c> for a single env.</summary>
                    /// <param name="step_returns">A 5-tuple (or a 4-tuple, passed through); stays owned by the caller, and its info is edited in place.</param>
                    /// <returns>A new owned reference to the 4-tuple.</returns>
                    /// <exception cref="PythonException">Thrown when the conversion raises.</exception>
                    internal static PyObject convert_to_done_step_api(PyObject step_returns) {
                        using PyObject function = Module.GetAttr("convert_to_done_step_api");
                        return function.Invoke(step_returns);
                    }

                    /// <summary><c>convert_to_terminated_truncated_step_api(step_returns)</c> for a single env.</summary>
                    /// <param name="step_returns">A 4-tuple (or a 5-tuple, passed through); stays owned by the caller, and its info is edited in place.</param>
                    /// <returns>A new owned reference to the 5-tuple.</returns>
                    /// <exception cref="PythonException">Thrown when the conversion raises.</exception>
                    internal static PyObject convert_to_terminated_truncated_step_api(PyObject step_returns) {
                        using PyObject function = Module.GetAttr("convert_to_terminated_truncated_step_api");
                        return function.Invoke(step_returns);
                    }

                    /// <summary><c>step_api_compatibility(step_returns, output_truncation_bool=..., is_vector_env=...)</c>, the dispatcher.</summary>
                    /// <param name="step_returns">A 4- or 5-tuple; stays owned by the caller, and its info is edited in place.</param>
                    /// <param name="output_truncation_bool">Whether the output is the terminated/truncated API.</param>
                    /// <param name="is_vector_env">Whether the returns are a vector env's.</param>
                    /// <returns>A new owned reference to the converted tuple (the argument itself when already in that form).</returns>
                    /// <exception cref="PythonException">Thrown when the conversion raises.</exception>
                    internal static PyObject step_api_compatibility_(PyObject step_returns, bool output_truncation_bool, bool is_vector_env) {
                        using PyObject function = Module.GetAttr("step_api_compatibility");
                        using var arguments = new PyDict();
                        using PyObject output = Oracle.PyConvert.ToPython(output_truncation_bool);
                        using PyObject vector = Oracle.PyConvert.ToPython(is_vector_env);
                        arguments["output_truncation_bool"] = output;
                        arguments["is_vector_env"] = vector;
                        return function.Invoke(new[] { step_returns }, arguments);
                    }
                }
            }

            /// <summary><c>gymnasium.envs</c>, the env families.</summary>
            internal static class envs {
                /// <summary><c>gymnasium.envs.registration</c>: the id grammar and the spec dataclasses.</summary>
                internal static class registration {
                    /// <summary>The cached module; never dispose it.</summary>
                    private static PyObject Module => PythonRuntime.Import("gymnasium.envs.registration");

                    /// <summary><c>parse_env_id(env_id)</c>.</summary>
                    /// <param name="env_id">The id.</param>
                    /// <returns>A new owned reference to <c>(namespace, name, version)</c>.</returns>
                    /// <exception cref="PythonException">Thrown for a malformed id (<c>gymnasium.error.Error</c>).</exception>
                    internal static PyObject parse_env_id(string env_id) {
                        using PyObject function = Module.GetAttr("parse_env_id");
                        using var id = new PyString(env_id);
                        return function.Invoke(id);
                    }

                    /// <summary><c>get_env_id(ns, name, version)</c>.</summary>
                    /// <param name="ns">The namespace, or <see langword="null"/>.</param>
                    /// <param name="name">The name.</param>
                    /// <param name="version">The version, or <see langword="null"/>.</param>
                    /// <returns>A new owned reference to the id.</returns>
                    /// <exception cref="PythonException">Thrown when the call fails.</exception>
                    internal static PyObject get_env_id(string? ns, string name, long? version) {
                        using PyObject function = Module.GetAttr("get_env_id");
                        using PyObject nsValue = Oracle.PyConvert.ToPython(ns);
                        using var nameValue = new PyString(name);
                        using PyObject versionValue = Oracle.PyConvert.ToPython(version);
                        return function.Invoke(nsValue, nameValue, versionValue);
                    }

                    /// <summary><c>WrapperSpec(name, entry_point, kwargs)</c>.</summary>
                    /// <param name="name">The wrapper's class name.</param>
                    /// <param name="entry_point">Its location.</param>
                    /// <param name="kwargs">Its arguments (a dict) or <c>None</c>; stays owned by the caller.</param>
                    /// <returns>A new owned reference to the dataclass.</returns>
                    /// <exception cref="PythonException">Thrown when the construction fails.</exception>
                    internal static PyObject WrapperSpec(string name, string entry_point, PyObject kwargs) {
                        using PyObject constructor = Module.GetAttr("WrapperSpec");
                        using var nameValue = new PyString(name);
                        using var entryPoint = new PyString(entry_point);
                        return constructor.Invoke(nameValue, entryPoint, kwargs);
                    }

                    /// <summary>
                    ///     <c>EnvSpec</c> instance members. The constructor, kwarg-heavy, is a snippet
                    ///     (<see cref="evalStmts"/>) in the cells that build specs.
                    /// </summary>
                    internal static class EnvSpec {
                        /// <summary><c>spec.kwargs</c>: the constructor arguments <c>make</c> passes (a dict).</summary>
                        /// <param name="spec">The spec.</param>
                        /// <returns>A new owned reference to the dict.</returns>
                        /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                        internal static PyObject kwargs(PyObject spec) => spec.GetAttr("kwargs");

                        /// <summary><c>spec.pprint(disable_print=True, include_entry_points=..., print_all=...)</c>.</summary>
                        /// <param name="spec">The spec.</param>
                        /// <param name="include_entry_points">Also print the entry points.</param>
                        /// <param name="print_all">Print every field, defaults included.</param>
                        /// <returns>A new owned reference to the text (<c>disable_print=True</c> returns it).</returns>
                        /// <exception cref="PythonException">Thrown when printing fails.</exception>
                        internal static PyObject pprint(PyObject spec, bool include_entry_points = false, bool print_all = false) {
                            using PyObject method = spec.GetAttr("pprint");
                            using var arguments = new PyDict();
                            using PyObject disable = true.ToPython();
                            using PyObject entryPoints = include_entry_points.ToPython();
                            using PyObject all = print_all.ToPython();
                            arguments["disable_print"] = disable;
                            arguments["include_entry_points"] = entryPoints;
                            arguments["print_all"] = all;
                            return method.Invoke(Array.Empty<PyObject>(), arguments);
                        }

                        /// <summary><c>spec.to_json()</c>.</summary>
                        /// <param name="spec">The spec.</param>
                        /// <returns>A new owned reference to the JSON text.</returns>
                        /// <exception cref="PythonException">Thrown when serializing fails (a callable field, an unserializable kwarg).</exception>
                        internal static PyObject to_json(PyObject spec) {
                            using PyObject method = spec.GetAttr("to_json");
                            return method.Invoke();
                        }

                        /// <summary><c>EnvSpec.from_json(json_env_spec)</c>.</summary>
                        /// <param name="json_env_spec">The JSON text.</param>
                        /// <returns>A new owned reference to the spec.</returns>
                        /// <exception cref="PythonException">Thrown for malformed JSON or fields that do not make a spec.</exception>
                        internal static PyObject from_json(string json_env_spec) {
                            using PyObject type = Module.GetAttr("EnvSpec");
                            using PyObject method = type.GetAttr("from_json");
                            using var text = new PyString(json_env_spec);
                            return method.Invoke(text);
                        }
                    }

                    /// <summary><c>pprint_registry(print_registry, num_cols=..., exclude_namespaces=..., disable_print=True)</c>.</summary>
                    /// <param name="print_registry">The registry dict to print (stays owned by the caller).</param>
                    /// <param name="num_cols">Ids per line.</param>
                    /// <param name="exclude_namespaces">Namespaces to leave out, or <see langword="null"/>.</param>
                    /// <returns>A new owned reference to the text.</returns>
                    /// <exception cref="PythonException">Thrown when printing fails.</exception>
                    internal static PyObject pprint_registry(PyObject print_registry, long num_cols = 3, IReadOnlyList<string>? exclude_namespaces = null) {
                        using PyObject function = Module.GetAttr("pprint_registry");
                        using var arguments = new PyDict();
                        using PyObject columns = Oracle.PyConvert.ToPython(num_cols);
                        using PyObject excluded = Oracle.PyConvert.ToPython(exclude_namespaces?.Select(ns => (object?)ns).ToList());
                        using PyObject disable = true.ToPython();
                        arguments["num_cols"] = columns;
                        arguments["exclude_namespaces"] = excluded;
                        arguments["disable_print"] = disable;
                        return function.Invoke(new[] { print_registry }, arguments);
                    }
                }

                /// <summary><c>gymnasium.envs.classic_control</c>.</summary>
                internal static class classic_control {
                    /// <summary>
                    ///     <c>classic_control.CartPoleEnv(sutton_barto_reward=..., render_mode=...)</c>: the bare env, as its constructor
                    ///     builds it (no spec, no wrappers); its members are under <c>classic_control.cartpole.CartPoleEnv</c>.
                    /// </summary>
                    /// <param name="render_mode">The render mode, or <see langword="null"/>.</param>
                    /// <param name="sutton_barto_reward">Sutton and Barto's reward scheme.</param>
                    /// <returns>A new owned reference to the env.</returns>
                    /// <exception cref="PythonException">Thrown when the construction fails.</exception>
                    internal static PyObject CartPoleEnv(string? render_mode = null, bool sutton_barto_reward = false) {
                        using PyObject constructor = PythonRuntime.Import("gymnasium.envs.classic_control").GetAttr("CartPoleEnv");
                        using var arguments = new PyDict();
                        using PyObject mode = Oracle.PyConvert.ToPython(render_mode);
                        using PyObject reward = sutton_barto_reward.ToPython();
                        arguments["render_mode"] = mode;
                        arguments["sutton_barto_reward"] = reward;
                        return constructor.Invoke(Array.Empty<PyObject>(), arguments);
                    }

                    /// <summary><c>gymnasium.envs.classic_control.cartpole</c>.</summary>
                    internal static class cartpole {
                        /// <summary><c>CartPoleEnv</c> instance attributes (on the unwrapped env).</summary>
                        internal static class CartPoleEnv {
                            /// <summary><c>env.state</c>: the float64 state array, or <c>None</c> before the first reset.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                            internal static PyObject state(PyObject env) => env.GetAttr("state");

                            /// <summary><c>env.state = value</c> (state injection).</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="value">The new state; stays owned by the caller (the env keeps its own reference).</param>
                            /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                            internal static void state(PyObject env, PyObject value) => env.SetAttr("state", value);

                            /// <summary><c>env.steps_beyond_terminated</c>: <c>None</c>, or the steps taken since the pole fell.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                            internal static PyObject steps_beyond_terminated(PyObject env) => env.GetAttr("steps_beyond_terminated");

                            /// <summary><c>env.kinematics_integrator = value</c>: <c>euler</c>, or anything else for semi-implicit Euler.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="value">The integrator's name.</param>
                            /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                            internal static void kinematics_integrator(PyObject env, string value) {
                                using var text = new PyString(value);
                                env.SetAttr("kinematics_integrator", text);
                            }

                            /// <summary><c>env.tau = value</c>: the integration step in seconds.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="value">The step.</param>
                            /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                            internal static void tau(PyObject env, double value) {
                                using var number = new PyFloat(value);
                                env.SetAttr("tau", number);
                            }
                        }
                    }

                    /// <summary><c>gymnasium.envs.classic_control.mountain_car</c>.</summary>
                    internal static class mountain_car {
                        /// <summary><c>MountainCarEnv</c> instance attributes (on the unwrapped env).</summary>
                        internal static class MountainCarEnv {
                            /// <summary><c>env.state</c>: the state as Gymnasium holds it (its container varies between calls; see <see cref="Oracle.PyGymEnv.GetStateValues"/>).</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown when the attribute is missing (before the first reset, where the source never sets it).</exception>
                            internal static PyObject state(PyObject env) => env.GetAttr("state");

                            /// <summary><c>env.state = value</c>: any value, <c>None</c> included, which the next step then trips on.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="value">The new state; stays owned by the caller (the env keeps its own reference).</param>
                            /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                            internal static void state(PyObject env, PyObject value) => env.SetAttr("state", value);
                        }
                    }

                    /// <summary><c>gymnasium.envs.classic_control.continuous_mountain_car</c>.</summary>
                    internal static class continuous_mountain_car {
                        /// <summary><c>Continuous_MountainCarEnv</c> instance attributes (on the unwrapped env).</summary>
                        internal static class Continuous_MountainCarEnv {
                            /// <summary><c>env.state</c>: the state as Gymnasium holds it (its container varies between calls; see <see cref="Oracle.PyGymEnv.GetStateValues"/>).</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown when the attribute is missing (before the first reset, where the source never sets it).</exception>
                            internal static PyObject state(PyObject env) => env.GetAttr("state");

                            /// <summary><c>env.state = value</c>: any value, <c>None</c> included, which the next step then trips on.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="value">The new state; stays owned by the caller (the env keeps its own reference).</param>
                            /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                            internal static void state(PyObject env, PyObject value) => env.SetAttr("state", value);
                        }
                    }

                    /// <summary><c>gymnasium.envs.classic_control.pendulum</c>.</summary>
                    internal static class pendulum {
                        /// <summary><c>PendulumEnv</c> instance attributes (on the unwrapped env).</summary>
                        internal static class PendulumEnv {
                            /// <summary><c>env.state</c>: the state as Gymnasium holds it (its container varies between calls; see <see cref="Oracle.PyGymEnv.GetStateValues"/>).</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown when the attribute is missing (before the first reset, where the source never sets it).</exception>
                            internal static PyObject state(PyObject env) => env.GetAttr("state");

                            /// <summary><c>env.state = value</c>: any value, <c>None</c> included, which the next step then trips on.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="value">The new state; stays owned by the caller (the env keeps its own reference).</param>
                            /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                            internal static void state(PyObject env, PyObject value) => env.SetAttr("state", value);

                            /// <summary><c>env.last_u</c>: the last clipped torque (a NumPy scalar), <c>None</c> after a reset, missing before.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown when the attribute is missing (<c>AttributeError</c>).</exception>
                            internal static PyObject last_u(PyObject env) => env.GetAttr("last_u");
                        }
                    }

                    /// <summary><c>gymnasium.envs.classic_control.acrobot</c>.</summary>
                    internal static class acrobot {
                        /// <summary><c>AcrobotEnv</c> attributes (class attributes, shadowed per instance by these assignments).</summary>
                        internal static class AcrobotEnv {
                            /// <summary><c>env.state</c>: the state as Gymnasium holds it (its container varies between calls; see <see cref="Oracle.PyGymEnv.GetStateValues"/>).</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown when the attribute is missing (before the first reset, where the source never sets it).</exception>
                            internal static PyObject state(PyObject env) => env.GetAttr("state");

                            /// <summary><c>env.state = value</c>: any value, <c>None</c> included.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="value">The new state; stays owned by the caller (the env keeps its own reference).</param>
                            /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                            internal static void state(PyObject env, PyObject value) => env.SetAttr("state", value);

                            /// <summary><c>env.book_or_nips = value</c>: <c>"nips"</c> selects the paper's equation for the second joint.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="value">The variant's name.</param>
                            /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                            internal static void book_or_nips(PyObject env, string value) {
                                using var text = new PyString(value);
                                env.SetAttr("book_or_nips", text);
                            }

                            /// <summary><c>env.torque_noise_max = value</c>: when positive, each step draws uniform torque noise from <c>np_random</c>.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="value">The noise bound.</param>
                            /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                            internal static void torque_noise_max(PyObject env, double value) {
                                using var number = new PyFloat(value);
                                env.SetAttr("torque_noise_max", number);
                            }
                        }
                    }
                }

                /// <summary><c>gymnasium.envs.toy_text</c>.</summary>
                internal static class toy_text {
                    /// <summary><c>gymnasium.envs.toy_text.frozen_lake</c>.</summary>
                    internal static class frozen_lake {
                        /// <summary><c>generate_random_map(size=size, p=p, seed=seed)</c>: a random map with a path from start to goal.</summary>
                        /// <param name="size">The map's side.</param>
                        /// <param name="p">The probability of a frozen tile.</param>
                        /// <param name="seed">The seed of <c>seeding.np_random</c>.</param>
                        /// <returns>A new owned reference to the list of rows.</returns>
                        /// <exception cref="PythonException">Thrown when the generator refuses the probabilities or the map cannot be built.</exception>
                        internal static PyObject generate_random_map(long size, double p, long seed) {
                            using PyObject function = PythonRuntime.Import("gymnasium.envs.toy_text.frozen_lake").GetAttr("generate_random_map");
                            using var arguments = new PyDict();
                            using var sizeValue = new PyInt(size);
                            using var pValue = new PyFloat(p);
                            using var seedValue = new PyInt(seed);
                            arguments["size"] = sizeValue;
                            arguments["p"] = pValue;
                            arguments["seed"] = seedValue;
                            return function.Invoke(Array.Empty<PyObject>(), arguments);
                        }

                        /// <summary><c>FrozenLakeEnv</c> instance attributes (on the unwrapped env).</summary>
                        internal static class FrozenLakeEnv {
                            /// <summary><c>env.s</c>: the agent's state (an int, or the <c>np.int64</c> a reset draws).</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown before the first reset, where the attribute does not exist yet.</exception>
                            internal static PyObject s(PyObject env) => env.GetAttr("s");

                            /// <summary><c>env.desc</c>: the map as an <c>S1</c> array of shape <c>(nrow, ncol)</c>.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                            internal static PyObject desc(PyObject env) => env.GetAttr("desc");
                        }
                    }

                    /// <summary><c>gymnasium.envs.toy_text.cliffwalking</c>.</summary>
                    internal static class cliffwalking {
                        /// <summary><c>CliffWalkingEnv</c> instance attributes (on the unwrapped env).</summary>
                        internal static class CliffWalkingEnv {
                            /// <summary><c>env.s</c>: the agent's state (the <c>np.int64</c> a reset or a table lookup gives).</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown before the first reset, where the attribute does not exist yet.</exception>
                            internal static PyObject s(PyObject env) => env.GetAttr("s");

                            /// <summary><c>env.s = value</c>: injects a state, which the next step looks up and the next render draws.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="value">The state; stays owned by the caller (the env keeps its own reference).</param>
                            /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                            internal static void s(PyObject env, PyObject value) => env.SetAttr("s", value);
                        }
                    }

                    /// <summary><c>gymnasium.envs.toy_text.taxi</c>.</summary>
                    internal static class taxi {
                        /// <summary><c>TaxiEnv</c> instance attributes and methods (on the unwrapped env).</summary>
                        internal static class TaxiEnv {
                            /// <summary><c>env.s</c>: the encoded state (an <c>np.int64</c> after a reset or a fickle step, else an int).</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown before the first reset, where the attribute does not exist yet.</exception>
                            internal static PyObject s(PyObject env) => env.GetAttr("s");

                            /// <summary><c>env.s = value</c>: injects a state, which the next step looks up and the next render draws.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="value">The state; stays owned by the caller (the env keeps its own reference).</param>
                            /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                            internal static void s(PyObject env, PyObject value) => env.SetAttr("s", value);

                            /// <summary><c>env.desc</c>: the map as a <c>(7, 11)</c> <c>S1</c> array.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                            internal static PyObject desc(PyObject env) => env.GetAttr("desc");

                            /// <summary><c>env.initial_state_distrib</c>: the start distribution, a float64 array of 500.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                            internal static PyObject initial_state_distrib(PyObject env) => env.GetAttr("initial_state_distrib");

                            /// <summary><c>env.taxi_orientation</c>: the sprite's orientation, which renders (not steps) update.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                            internal static PyObject taxi_orientation(PyObject env) => env.GetAttr("taxi_orientation");

                            /// <summary><c>env.fickle_step</c>: whether the passenger may still change their destination this episode.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference (a <c>bool</c>, or the <c>np.bool</c> a fickle reset draws).</returns>
                            /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                            internal static PyObject fickle_step(PyObject env) => env.GetAttr("fickle_step");

                            /// <summary><c>env.fickle_step = value</c>: arms (or disarms) the fickle passenger for the next move with them aboard.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="value">The flag; stays owned by the caller.</param>
                            /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                            internal static void fickle_step(PyObject env, PyObject value) => env.SetAttr("fickle_step", value);

                            /// <summary><c>env.encode(taxi_row, taxi_col, pass_loc, dest_idx)</c>: the state of four parts.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="taxiRow">The taxi's row.</param>
                            /// <param name="taxiCol">The taxi's column.</param>
                            /// <param name="passLoc">The passenger's place.</param>
                            /// <param name="destIdx">The destination.</param>
                            /// <returns>A new owned reference to the state.</returns>
                            /// <exception cref="PythonException">Thrown when the call raises.</exception>
                            internal static PyObject encode(PyObject env, long taxiRow, long taxiCol, long passLoc, long destIdx) {
                                using var row = new PyInt(taxiRow);
                                using var col = new PyInt(taxiCol);
                                using var pass = new PyInt(passLoc);
                                using var dest = new PyInt(destIdx);
                                return env.InvokeMethod("encode", row, col, pass, dest);
                            }

                            /// <summary><c>env.decode(i)</c>: a state's four parts, as a tuple.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="i">The state.</param>
                            /// <returns>A new owned reference to the tuple.</returns>
                            /// <exception cref="PythonException">Thrown for a state beyond the grid (the bare <c>AssertionError</c>).</exception>
                            internal static PyObject decode(PyObject env, long i) {
                                using var state = new PyInt(i);
                                return env.InvokeMethod("decode", state);
                            }

                            /// <summary><c>env.action_mask(state)</c>: the int8 mask of the actions that change the state.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="state">The state.</param>
                            /// <returns>A new owned reference to the mask.</returns>
                            /// <exception cref="PythonException">Thrown for a state beyond the grid.</exception>
                            internal static PyObject action_mask(PyObject env, long state) {
                                using var value = new PyInt(state);
                                return env.InvokeMethod("action_mask", value);
                            }
                        }
                    }

                    /// <summary><c>gymnasium.envs.toy_text.blackjack</c>: the module's card functions.</summary>
                    internal static class blackjack {
                        /// <summary><c>cmp(a, b)</c>: <c>float(a &gt; b) - float(a &lt; b)</c>.</summary>
                        /// <param name="a">The first value; stays owned by the caller.</param>
                        /// <param name="b">The second value; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the float.</returns>
                        /// <exception cref="PythonException">Thrown when the values do not compare.</exception>
                        internal static PyObject cmp(PyObject a, PyObject b) {
                            using PyObject function = PythonRuntime.Import("gymnasium.envs.toy_text.blackjack").GetAttr("cmp");
                            return function.Invoke(a, b);
                        }

                        /// <summary><c>draw_card(np_random)</c>: one card of the deck (one <c>choice</c> draw), as an int.</summary>
                        /// <param name="npRandom">The generator; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the card.</returns>
                        /// <exception cref="PythonException">Thrown when the draw fails.</exception>
                        internal static PyObject draw_card(PyObject npRandom) {
                            using PyObject function = PythonRuntime.Import("gymnasium.envs.toy_text.blackjack").GetAttr("draw_card");
                            return function.Invoke(npRandom);
                        }

                        /// <summary><c>draw_hand(np_random)</c>: two cards, as a list.</summary>
                        /// <param name="npRandom">The generator; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the list.</returns>
                        /// <exception cref="PythonException">Thrown when the draw fails.</exception>
                        internal static PyObject draw_hand(PyObject npRandom) {
                            using PyObject function = PythonRuntime.Import("gymnasium.envs.toy_text.blackjack").GetAttr("draw_hand");
                            return function.Invoke(npRandom);
                        }

                        /// <summary>One of the module's hand functions by name (<c>usable_ace</c>, <c>sum_hand</c>, <c>is_bust</c>, <c>score</c>, <c>is_natural</c>), called on a hand.</summary>
                        /// <param name="name">The function's name.</param>
                        /// <param name="hand">The hand; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the result.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises (a hand of other than numbers).</exception>
                        internal static PyObject hand_function(string name, PyObject hand) {
                            using PyObject function = PythonRuntime.Import("gymnasium.envs.toy_text.blackjack").GetAttr(name);
                            return function.Invoke(hand);
                        }

                        /// <summary><c>BlackjackEnv</c> instance attributes (on the unwrapped env).</summary>
                        internal static class BlackjackEnv {
                            /// <summary><c>env.player</c>: the player's cards, a list.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown before the first reset, where the attribute does not exist yet.</exception>
                            internal static PyObject player(PyObject env) => env.GetAttr("player");

                            /// <summary><c>env.player = value</c>: injects the player's cards.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="value">The list; stays owned by the caller (the env keeps its own reference).</param>
                            /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                            internal static void player(PyObject env, PyObject value) => env.SetAttr("player", value);

                            /// <summary><c>env.dealer</c>: the dealer's cards, a list.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown before the first reset, where the attribute does not exist yet.</exception>
                            internal static PyObject dealer(PyObject env) => env.GetAttr("dealer");

                            /// <summary><c>env.dealer = value</c>: injects the dealer's cards.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <param name="value">The list; stays owned by the caller (the env keeps its own reference).</param>
                            /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                            internal static void dealer(PyObject env, PyObject value) => env.SetAttr("dealer", value);

                            /// <summary><c>env.dealer_top_card_suit</c>: the face-up card's suit, the <c>np.str_</c> a reset draws.</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown before the first reset, where the attribute does not exist yet.</exception>
                            internal static PyObject dealer_top_card_suit(PyObject env) => env.GetAttr("dealer_top_card_suit");

                            /// <summary><c>env.dealer_top_card_value_str</c>: the face-up card's face (<c>A</c>, a digit, or the drawn <c>J</c>/<c>Q</c>/<c>K</c>).</summary>
                            /// <param name="env">The unwrapped env.</param>
                            /// <returns>A new owned reference.</returns>
                            /// <exception cref="PythonException">Thrown before the first reset, where the attribute does not exist yet.</exception>
                            internal static PyObject dealer_top_card_value_str(PyObject env) => env.GetAttr("dealer_top_card_value_str");
                        }
                    }
                }

                /// <summary><c>gymnasium.envs.tabular</c>: the JAX tabular envs, their functional cores and module functions (DR-121).</summary>
                internal static class tabular {
                    /// <summary><c>gymnasium.envs.tabular.blackjack</c>.</summary>
                    internal static class blackjack {
                        /// <summary>The module's name.</summary>
                        private const string Module = "gymnasium.envs.tabular.blackjack";

                        /// <summary><c>EnvState(dealer_hand, player_hand, dealer_cards, player_cards, done)</c>: a state to inject.</summary>
                        /// <param name="dealerHand">The dealer's hand; stays owned by the caller.</param>
                        /// <param name="playerHand">The player's hand; stays owned by the caller.</param>
                        /// <param name="dealerCards">The dealer's count; stays owned by the caller.</param>
                        /// <param name="playerCards">The player's count; stays owned by the caller.</param>
                        /// <param name="done">The flag; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the named tuple.</returns>
                        /// <exception cref="PythonException">Thrown when the import fails.</exception>
                        internal static PyObject EnvState(PyObject dealerHand, PyObject playerHand, PyObject dealerCards, PyObject playerCards, PyObject done) {
                            using PyObject type = PythonRuntime.Import(Module).GetAttr("EnvState");
                            return type.Invoke(dealerHand, playerHand, dealerCards, playerCards, done);
                        }

                        /// <summary>
                        ///     One of the module's functions by name, called with positional arguments: <c>random_card(key)</c>,
                        ///     <c>draw_hand(key, hand)</c>, <c>draw_card(key, hand, index)</c>, <c>usable_ace(hand)</c>,
                        ///     <c>sum_hand(hand)</c>, <c>is_bust(hand)</c>, <c>score(hand)</c>, <c>is_natural(hand)</c>,
                        ///     <c>cmp(a, b)</c>, <c>take(env_state)</c>, <c>notake(env_state)</c>, <c>dealer_stop(val)</c>,
                        ///     <c>draw_card_wrapper(val)</c>.
                        /// </summary>
                        /// <param name="name">The function's name.</param>
                        /// <param name="args">The arguments; they stay owned by the caller.</param>
                        /// <returns>A new owned reference to the result.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises.</exception>
                        internal static PyObject function(string name, params PyObject[] args) {
                            using PyObject callable = PythonRuntime.Import(Module).GetAttr(name);
                            return callable.Invoke(args);
                        }

                        /// <summary><c>BlackjackFunctional()</c>: the functional env, not jitted.</summary>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when the import fails.</exception>
                        internal static PyObject BlackjackFunctional() {
                            using PyObject type = PythonRuntime.Import(Module).GetAttr("BlackjackFunctional");
                            return type.Invoke();
                        }

                        /// <summary><c>BlackJackJaxEnv(render_mode=...)</c>: the bare env, without <c>make</c>'s wrappers.</summary>
                        /// <param name="render_mode">The render mode, or <see langword="null"/>.</param>
                        /// <returns>A new owned reference to the env.</returns>
                        /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                        internal static PyObject BlackJackJaxEnv(string? render_mode = null) {
                            using PyObject type = PythonRuntime.Import(Module).GetAttr("BlackJackJaxEnv");
                            using PyObject mode = Oracle.PyConvert.ToPython(render_mode);
                            using var kwargs = new PyDict();
                            kwargs["render_mode"] = mode;
                            return type.Invoke(Array.Empty<PyObject>(), kwargs);
                        }
                    }

                    /// <summary><c>gymnasium.envs.tabular.cliffwalking</c>.</summary>
                    internal static class cliffwalking {
                        /// <summary>The module's name.</summary>
                        private const string Module = "gymnasium.envs.tabular.cliffwalking";

                        /// <summary><c>EnvState(player_position, last_action, fallen)</c>: a state to inject.</summary>
                        /// <param name="playerPosition">The position; stays owned by the caller.</param>
                        /// <param name="lastAction">The last action; stays owned by the caller.</param>
                        /// <param name="fallen">The fall flag; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the named tuple.</returns>
                        /// <exception cref="PythonException">Thrown when the import fails.</exception>
                        internal static PyObject EnvState(PyObject playerPosition, PyObject lastAction, PyObject fallen) {
                            using PyObject type = PythonRuntime.Import(Module).GetAttr("EnvState");
                            return type.Invoke(playerPosition, lastAction, fallen);
                        }

                        /// <summary><c>fell_off(player_position)</c>: whether a position is on the cliff.</summary>
                        /// <param name="playerPosition">The position; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the result.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises.</exception>
                        internal static PyObject fell_off(PyObject playerPosition) {
                            using PyObject callable = PythonRuntime.Import(Module).GetAttr("fell_off");
                            return callable.Invoke(playerPosition);
                        }

                        /// <summary><c>CliffWalkingFunctional()</c>: the functional env, not jitted.</summary>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when the import fails.</exception>
                        internal static PyObject CliffWalkingFunctional() {
                            using PyObject type = PythonRuntime.Import(Module).GetAttr("CliffWalkingFunctional");
                            return type.Invoke();
                        }

                        /// <summary><c>CliffWalkingJaxEnv(render_mode=...)</c>: the bare env, without <c>make</c>'s wrappers.</summary>
                        /// <param name="render_mode">The render mode, or <see langword="null"/>.</param>
                        /// <returns>A new owned reference to the env.</returns>
                        /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                        internal static PyObject CliffWalkingJaxEnv(string? render_mode = null) {
                            using PyObject type = PythonRuntime.Import(Module).GetAttr("CliffWalkingJaxEnv");
                            using PyObject mode = Oracle.PyConvert.ToPython(render_mode);
                            using var kwargs = new PyDict();
                            kwargs["render_mode"] = mode;
                            return type.Invoke(Array.Empty<PyObject>(), kwargs);
                        }
                    }

                    /// <summary>A functional env's functions (a <c>FuncEnv</c> of the tabular envs, jitted or not).</summary>
                    internal static class FuncEnv {
                        /// <summary><c>f.initial(rng)</c>.</summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="rng">The key; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the state.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises.</exception>
                        internal static PyObject initial(PyObject f, PyObject rng) {
                            using PyObject function = f.GetAttr("initial");
                            return function.Invoke(rng);
                        }

                        /// <summary><c>f.transition(state, action, rng)</c>.</summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="state">The state; stays owned by the caller.</param>
                        /// <param name="action">The action; stays owned by the caller.</param>
                        /// <param name="rng">The key; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the next state.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises.</exception>
                        internal static PyObject transition(PyObject f, PyObject state, PyObject action, PyObject rng) {
                            using PyObject function = f.GetAttr("transition");
                            return function.Invoke(state, action, rng);
                        }

                        /// <summary><c>f.observation(state, rng)</c>.</summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="state">The state; stays owned by the caller.</param>
                        /// <param name="rng">The key; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the observation.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises.</exception>
                        internal static PyObject observation(PyObject f, PyObject state, PyObject rng) {
                            using PyObject function = f.GetAttr("observation");
                            return function.Invoke(state, rng);
                        }

                        /// <summary><c>f.reward(state, action, next_state, rng)</c>.</summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="state">The state before; stays owned by the caller.</param>
                        /// <param name="action">The action; stays owned by the caller.</param>
                        /// <param name="nextState">The state after; stays owned by the caller.</param>
                        /// <param name="rng">The key; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the reward.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises.</exception>
                        internal static PyObject reward(PyObject f, PyObject state, PyObject action, PyObject nextState, PyObject rng) {
                            using PyObject function = f.GetAttr("reward");
                            return function.Invoke(state, action, nextState, rng);
                        }

                        /// <summary><c>f.terminal(state, rng)</c>.</summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="state">The state; stays owned by the caller.</param>
                        /// <param name="rng">The key; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the flag.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises.</exception>
                        internal static PyObject terminal(PyObject f, PyObject state, PyObject rng) {
                            using PyObject function = f.GetAttr("terminal");
                            return function.Invoke(state, rng);
                        }

                        /// <summary>
                        ///     <c>f.transform(func)</c>: replaces each function with <c>func(function)</c> in Gymnasium's order, the
                        ///     transformed <c>transition_info</c> stored as <c>step_info</c> (<c>jax.jit</c>, <c>jax.vmap</c>; DR-134).
                        /// </summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="func">The transformation; stays owned by the caller.</param>
                        /// <exception cref="PythonException">Thrown when the transformation raises.</exception>
                        internal static void transform(PyObject f, PyObject func) {
                            using PyObject function = f.GetAttr("transform");
                            using PyObject result = function.Invoke(func);
                        }
                    }

                    /// <summary>A tabular JAX env's attributes (on the unwrapped env): <c>FunctionalJaxEnv</c>'s state and key.</summary>
                    internal static class FunctionalJaxEnv {
                        /// <summary><c>env.state = value</c>: injects a state.</summary>
                        /// <param name="env">The unwrapped env.</param>
                        /// <param name="value">The state; stays owned by the caller (the env keeps its own reference).</param>
                        /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                        internal static void state(PyObject env, PyObject value) => env.SetAttr("state", value);

                        /// <summary><c>env.rng = value</c>: replaces the key the next call splits.</summary>
                        /// <param name="env">The unwrapped env.</param>
                        /// <param name="value">The key; stays owned by the caller (the env keeps its own reference).</param>
                        /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                        internal static void rng(PyObject env, PyObject value) => env.SetAttr("rng", value);

                        /// <summary><c>env.func_env</c>: the functional env the env drives (jitted).</summary>
                        /// <param name="env">The unwrapped env.</param>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when the attribute is missing.</exception>
                        internal static PyObject func_env(PyObject env) => env.GetAttr("func_env");
                    }
                }

                /// <summary><c>gymnasium.envs.phys2d</c>: the JAX phys2d envs, their functional cores, params and vector envs (DR-150).</summary>
                internal static class phys2d {
                    /// <summary><c>gymnasium.envs.phys2d.cartpole</c>.</summary>
                    internal static class cartpole {
                        /// <summary>The module's name.</summary>
                        private const string Module = "gymnasium.envs.phys2d.cartpole";

                        /// <summary><c>CartPoleJaxEnv(render_mode=..., **kwargs)</c>: the bare env, without <c>make</c>'s wrappers.</summary>
                        /// <param name="render_mode">The render mode, or <see langword="null"/>.</param>
                        /// <param name="kwargs">More keyword arguments in Python spelling (<c>options</c>), or <see langword="null"/>.</param>
                        /// <returns>A new owned reference to the env.</returns>
                        /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                        internal static PyObject CartPoleJaxEnv(string? render_mode = null, IReadOnlyDictionary<string, object?>? kwargs = null) =>
                            Construct(Module, "CartPoleJaxEnv", render_mode, kwargs);

                        /// <summary><c>CartPoleJaxVectorEnv(num_envs, render_mode=..., max_episode_steps=..., **kwargs)</c>: the bare vector env.</summary>
                        /// <param name="num_envs">The number of carts.</param>
                        /// <param name="render_mode">The render mode, or <see langword="null"/>.</param>
                        /// <param name="max_episode_steps">The time limit (Gymnasium's default 200).</param>
                        /// <returns>A new owned reference to the vector env.</returns>
                        /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                        internal static PyObject CartPoleJaxVectorEnv(long num_envs, string? render_mode = null, long max_episode_steps = 200) =>
                            ConstructVector(Module, "CartPoleJaxVectorEnv", num_envs, render_mode, max_episode_steps);

                        /// <summary><c>CartPoleFunctional()</c>: the functional env, not jitted (its functions run op by op, eagerly).</summary>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when the import fails.</exception>
                        internal static PyObject CartPoleFunctional() {
                            using PyObject type = PythonRuntime.Import(Module).GetAttr("CartPoleFunctional");
                            return type.Invoke();
                        }

                        /// <summary><c>CartPoleParams(**kwargs)</c>: a params instance, whose fields a jitted function traces.</summary>
                        /// <param name="kwargs">The fields in Python spelling, or <see langword="null"/> for the defaults.</param>
                        /// <returns>A new owned reference to the dataclass.</returns>
                        /// <exception cref="PythonException">Thrown for an unknown field (<c>TypeError</c>).</exception>
                        internal static PyObject CartPoleParams(IReadOnlyDictionary<string, object?>? kwargs = null) {
                            using PyObject type = PythonRuntime.Import(Module).GetAttr("CartPoleParams");
                            using PyDict arguments = Oracle.PyConvert.ToKwargs(kwargs);
                            return type.Invoke(Array.Empty<PyObject>(), arguments);
                        }
                    }

                    /// <summary><c>gymnasium.envs.phys2d.pendulum</c>.</summary>
                    internal static class pendulum {
                        /// <summary>The module's name.</summary>
                        private const string Module = "gymnasium.envs.phys2d.pendulum";

                        /// <summary><c>PendulumJaxEnv(render_mode=..., **kwargs)</c>: the bare env, without <c>make</c>'s wrappers.</summary>
                        /// <param name="render_mode">The render mode, or <see langword="null"/>.</param>
                        /// <param name="kwargs">More keyword arguments in Python spelling (<c>options</c>), or <see langword="null"/>.</param>
                        /// <returns>A new owned reference to the env.</returns>
                        /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                        internal static PyObject PendulumJaxEnv(string? render_mode = null, IReadOnlyDictionary<string, object?>? kwargs = null) =>
                            Construct(Module, "PendulumJaxEnv", render_mode, kwargs);

                        /// <summary><c>PendulumJaxVectorEnv(num_envs, render_mode=..., max_episode_steps=..., **kwargs)</c>: the bare vector env.</summary>
                        /// <param name="num_envs">The number of pendulums.</param>
                        /// <param name="render_mode">The render mode, or <see langword="null"/>.</param>
                        /// <param name="max_episode_steps">The time limit (Gymnasium's default 200).</param>
                        /// <returns>A new owned reference to the vector env.</returns>
                        /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                        internal static PyObject PendulumJaxVectorEnv(long num_envs, string? render_mode = null, long max_episode_steps = 200) =>
                            ConstructVector(Module, "PendulumJaxVectorEnv", num_envs, render_mode, max_episode_steps);

                        /// <summary><c>PendulumFunctional()</c>: the functional env, not jitted (its functions run op by op, eagerly).</summary>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when the import fails.</exception>
                        internal static PyObject PendulumFunctional() {
                            using PyObject type = PythonRuntime.Import(Module).GetAttr("PendulumFunctional");
                            return type.Invoke();
                        }

                        /// <summary><c>PendulumParams(**kwargs)</c>: a params instance, whose fields a jitted function traces.</summary>
                        /// <param name="kwargs">The fields in Python spelling, or <see langword="null"/> for the defaults.</param>
                        /// <returns>A new owned reference to the dataclass.</returns>
                        /// <exception cref="PythonException">Thrown for an unknown field (<c>TypeError</c>).</exception>
                        internal static PyObject PendulumParams(IReadOnlyDictionary<string, object?>? kwargs = null) {
                            using PyObject type = PythonRuntime.Import(Module).GetAttr("PendulumParams");
                            using PyDict arguments = Oracle.PyConvert.ToKwargs(kwargs);
                            return type.Invoke(Array.Empty<PyObject>(), arguments);
                        }
                    }

                    /// <summary>
                    ///     A phys2d functional env's functions with an optional <c>params</c> keyword: left out, the function runs with
                    ///     the class's defaults compiled in; given, a jitted function traces its fields (another compiled program).
                    /// </summary>
                    internal static class FuncEnv {
                        /// <summary><c>f.initial(rng[, params=params])</c>.</summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="rng">The key; stays owned by the caller.</param>
                        /// <param name="params">The params, or <see langword="null"/> to leave the keyword out; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the state.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises.</exception>
                        internal static PyObject initial(PyObject f, PyObject rng, PyObject? @params = null) => Call(f, "initial", @params, rng);

                        /// <summary><c>f.transition(state, action, rng[, params=params])</c>.</summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="state">The state; stays owned by the caller.</param>
                        /// <param name="action">The action; stays owned by the caller.</param>
                        /// <param name="rng">The key; stays owned by the caller.</param>
                        /// <param name="params">The params, or <see langword="null"/> to leave the keyword out; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the next state.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises.</exception>
                        internal static PyObject transition(PyObject f, PyObject state, PyObject action, PyObject rng, PyObject? @params = null) =>
                            Call(f, "transition", @params, state, action, rng);

                        /// <summary><c>f.observation(state, rng[, params=params])</c>.</summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="state">The state; stays owned by the caller.</param>
                        /// <param name="rng">The key; stays owned by the caller.</param>
                        /// <param name="params">The params, or <see langword="null"/> to leave the keyword out; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the observation.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises.</exception>
                        internal static PyObject observation(PyObject f, PyObject state, PyObject rng, PyObject? @params = null) => Call(f, "observation", @params, state, rng);

                        /// <summary><c>f.reward(state, action, next_state, rng[, params=params])</c>.</summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="state">The state before; stays owned by the caller.</param>
                        /// <param name="action">The action; stays owned by the caller.</param>
                        /// <param name="nextState">The state after; stays owned by the caller.</param>
                        /// <param name="rng">The key; stays owned by the caller.</param>
                        /// <param name="params">The params, or <see langword="null"/> to leave the keyword out; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the reward.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises.</exception>
                        internal static PyObject reward(PyObject f, PyObject state, PyObject action, PyObject nextState, PyObject rng, PyObject? @params = null) =>
                            Call(f, "reward", @params, state, action, nextState, rng);

                        /// <summary><c>f.terminal(state, rng[, params=params])</c>.</summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="state">The state; stays owned by the caller.</param>
                        /// <param name="rng">The key; stays owned by the caller.</param>
                        /// <param name="params">The params, or <see langword="null"/> to leave the keyword out; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the flag.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises.</exception>
                        internal static PyObject terminal(PyObject f, PyObject state, PyObject rng, PyObject? @params = null) => Call(f, "terminal", @params, state, rng);

                        /// <summary><c>f.state_info(state[, params=params])</c>: the state's info (an empty dict for the phys2d envs).</summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="state">The state; stays owned by the caller.</param>
                        /// <param name="params">The params, or <see langword="null"/> to leave the keyword out; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the info.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises.</exception>
                        internal static PyObject state_info(PyObject f, PyObject state, PyObject? @params = null) => Call(f, "state_info", @params, state);

                        /// <summary>
                        ///     <c>f.step_info(state, action, next_state[, params=params])</c>: the transformed <c>transition_info</c>, which
                        ///     exists only after <c>transform</c>.
                        /// </summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="state">The state before; stays owned by the caller.</param>
                        /// <param name="action">The action; stays owned by the caller.</param>
                        /// <param name="nextState">The state after; stays owned by the caller.</param>
                        /// <param name="params">The params, or <see langword="null"/> to leave the keyword out; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the info.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises (<c>AttributeError</c> before a transform).</exception>
                        internal static PyObject step_info(PyObject f, PyObject state, PyObject action, PyObject nextState, PyObject? @params = null) =>
                            Call(f, "step_info", @params, state, action, nextState);

                        /// <summary>
                        ///     <c>f.transform(func)</c>: replaces each function with <c>func(function)</c> in Gymnasium's order, the
                        ///     transformed <c>transition_info</c> stored as <c>step_info</c> (<c>jax.jit</c>, <c>jax.vmap</c>; DR-134).
                        /// </summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="func">The transformation; stays owned by the caller.</param>
                        /// <exception cref="PythonException">Thrown when the transformation raises.</exception>
                        internal static void transform(PyObject f, PyObject func) {
                            using PyObject function = f.GetAttr("transform");
                            using PyObject result = function.Invoke(func);
                        }

                        /// <summary><c>f.render_init(**kwargs)</c>: a new screen and clock (and, for Pendulum, no torque).</summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="kwargs">The keywords in Python spelling (<c>screen_width</c>, <c>screen_height</c>), or <see langword="null"/>.</param>
                        /// <returns>A new owned reference to the render state.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises (an unknown keyword's <c>TypeError</c>).</exception>
                        internal static PyObject render_init(PyObject f, IReadOnlyDictionary<string, object?>? kwargs = null) {
                            using PyObject function = f.GetAttr("render_init");
                            using PyDict arguments = Oracle.PyConvert.ToKwargs(kwargs);
                            return function.Invoke(Array.Empty<PyObject>(), arguments);
                        }

                        /// <summary><c>f.render_image(state, render_state[, params=params])</c>: the next render state and the frame.</summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="state">The state; stays owned by the caller.</param>
                        /// <param name="renderState">The render state; stays owned by the caller.</param>
                        /// <param name="params">The params, or <see langword="null"/> to leave the keyword out; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the <c>(render_state, frame)</c> tuple.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises.</exception>
                        internal static PyObject render_image(PyObject f, PyObject state, PyObject renderState, PyObject? @params = null) =>
                            Call(f, "render_image", @params, state, renderState);

                        /// <summary>Calls one of the functions with positional arguments and, when given, the <c>params</c> keyword.</summary>
                        /// <param name="f">The functional env.</param>
                        /// <param name="name">The function's name.</param>
                        /// <param name="params">The params, or <see langword="null"/> to leave the keyword out.</param>
                        /// <param name="args">The positional arguments; they stay owned by the caller.</param>
                        /// <returns>A new owned reference to the result.</returns>
                        /// <exception cref="PythonException">Thrown when the function raises.</exception>
                        private static PyObject Call(PyObject f, string name, PyObject? @params, params PyObject[] args) {
                            using PyObject function = f.GetAttr(name);
                            if (@params is null)
                                return function.Invoke(args);
                            using var kwargs = new PyDict();
                            kwargs["params"] = @params;
                            return function.Invoke(args, kwargs);
                        }
                    }

                    /// <summary>
                    ///     A phys2d vector env's attributes (Gymnasium's <c>FunctionalJaxVectorEnv</c>): the batched state, the key, the
                    ///     step counters and the pending autoresets, read by name through <c>builtins.getattr</c> and written here.
                    /// </summary>
                    internal static class FunctionalJaxVectorEnv {
                        /// <summary><c>env.state = value</c>: injects the batch of states.</summary>
                        /// <param name="env">The vector env.</param>
                        /// <param name="value">The states; stays owned by the caller (the env keeps its own reference).</param>
                        /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                        internal static void state(PyObject env, PyObject value) => env.SetAttr("state", value);

                        /// <summary><c>env.rng = value</c>: replaces the key the next call splits.</summary>
                        /// <param name="env">The vector env.</param>
                        /// <param name="value">The key; stays owned by the caller (the env keeps its own reference).</param>
                        /// <exception cref="PythonException">Thrown when the assignment fails.</exception>
                        internal static void rng(PyObject env, PyObject value) => env.SetAttr("rng", value);

                        /// <summary>
                        ///     <c>env.func_env</c>: the functional env the vector env steps with, jitted and vmapped, so its functions take
                        ///     batches (DR-134); a function assigned on it is what the env's next step calls.
                        /// </summary>
                        /// <param name="env">The vector env.</param>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when the attribute is missing.</exception>
                        internal static PyObject func_env(PyObject env) => env.GetAttr("func_env");
                    }

                    /// <summary>Builds a phys2d single env by class name with <c>render_mode</c> and more keywords.</summary>
                    /// <param name="module">The module.</param>
                    /// <param name="className">The class.</param>
                    /// <param name="renderMode">The render mode, or <see langword="null"/>.</param>
                    /// <param name="kwargs">More keyword arguments in Python spelling, or <see langword="null"/>.</param>
                    /// <returns>A new owned reference to the env.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    private static PyObject Construct(string module, string className, string? renderMode, IReadOnlyDictionary<string, object?>? kwargs) {
                        using PyObject type = PythonRuntime.Import(module).GetAttr(className);
                        using PyDict arguments = Oracle.PyConvert.ToKwargs(kwargs);
                        using PyObject mode = Oracle.PyConvert.ToPython(renderMode);
                        arguments["render_mode"] = mode;
                        return type.Invoke(Array.Empty<PyObject>(), arguments);
                    }

                    /// <summary>Builds a phys2d vector env by class name with its three keywords.</summary>
                    /// <param name="module">The module.</param>
                    /// <param name="className">The class.</param>
                    /// <param name="numEnvs">The number of sub-envs.</param>
                    /// <param name="renderMode">The render mode, or <see langword="null"/>.</param>
                    /// <param name="maxEpisodeSteps">The time limit.</param>
                    /// <returns>A new owned reference to the vector env.</returns>
                    /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                    private static PyObject ConstructVector(string module, string className, long numEnvs, string? renderMode, long maxEpisodeSteps) {
                        using PyObject type = PythonRuntime.Import(module).GetAttr(className);
                        using var arguments = new PyDict();
                        using var count = new PyInt(numEnvs);
                        arguments["num_envs"] = count;
                        using PyObject mode = Oracle.PyConvert.ToPython(renderMode);
                        arguments["render_mode"] = mode;
                        using var limit = new PyInt(maxEpisodeSteps);
                        arguments["max_episode_steps"] = limit;
                        return type.Invoke(Array.Empty<PyObject>(), arguments);
                    }
                }

                /// <summary><c>gymnasium.envs.mujoco</c>.</summary>
                internal static class mujoco {
                    /// <summary><c>gymnasium.envs.mujoco.utils</c>: the state vectors Gymnasium's MuJoCo tests compare.</summary>
                    internal static class utils {
                        /// <summary>
                        ///     <c>get_state(env, state_type)</c>: the elements of <c>mjtState</c> value <paramref name="state_type"/>
                        ///     (<c>mjSTATE_FULLPHYSICS</c> is 24607 on MuJoCo 4.0.0) as one new float64 array.
                        /// </summary>
                        /// <param name="env">A MuJoCo env, wrapped or not; stays owned by the caller.</param>
                        /// <param name="state_type">The state signature's bits, as <c>mj_stateSize</c> takes them.</param>
                        /// <returns>A new owned reference to the array.</returns>
                        /// <exception cref="PythonException">Thrown when the env has no MuJoCo model or the signature is invalid.</exception>
                        internal static PyObject get_state(PyObject env, int state_type) {
                            using PyObject function = PythonRuntime.Import("gymnasium.envs.mujoco.utils").GetAttr("get_state");
                            using var type = new PyInt(state_type);
                            return function.Invoke(env, type);
                        }
                    }
                }

                /// <summary><c>gymnasium.envs.box2d</c>.</summary>
                internal static class box2d {
                    /// <summary><c>gymnasium.envs.box2d.lunar_lander</c>.</summary>
                    internal static class lunar_lander {
                        /// <summary><c>lunar_lander.heuristic(env, s)</c>, Gymnasium's own controller.</summary>
                        /// <param name="env">The unwrapped lander.</param>
                        /// <param name="s">The observation; stays owned by the caller.</param>
                        /// <returns>A new owned reference: an int (discrete) or a float64 array of two throttles (continuous).</returns>
                        /// <exception cref="PythonException">Thrown when the controller raises.</exception>
                        internal static PyObject heuristic(PyObject env, PyObject s) {
                            using PyObject function = PythonRuntime.Import("gymnasium.envs.box2d.lunar_lander").GetAttr("heuristic");
                            return function.Invoke(env, s);
                        }
                    }

                    /// <summary><c>gymnasium.envs.box2d.bipedal_walker</c>.</summary>
                    internal static class bipedal_walker {
                        /// <summary><c>BipedalWalkerHeuristics()</c>: a new gait state machine, at its first phase with the left leg moving.</summary>
                        /// <returns>A new owned reference.</returns>
                        /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
                        internal static PyObject BipedalWalkerHeuristics() {
                            using PyObject type = PythonRuntime.Import("gymnasium.envs.box2d.bipedal_walker").GetAttr("BipedalWalkerHeuristics");
                            return type.Invoke();
                        }

                        /// <summary>
                        ///     <c>heuristics.step_heuristic(s)</c>: advances the gait and returns its float64 action, the instance's own
                        ///     <c>a</c> array (which the next call overwrites in place).
                        /// </summary>
                        /// <param name="heuristics">The state machine; stays owned by the caller.</param>
                        /// <param name="s">The observation; stays owned by the caller.</param>
                        /// <returns>A new owned reference to the action array.</returns>
                        /// <exception cref="PythonException">Thrown when the gait raises (an observation too short).</exception>
                        internal static PyObject step_heuristic(PyObject heuristics, PyObject s) => heuristics.InvokeMethod("step_heuristic", s);
                    }
                }
            }
        }

        /// <summary><c>import pygame</c>, the rasterizer oracle.</summary>
        internal static class pygame {
            /// <summary>The cached module; never dispose it.</summary>
            private static PyObject Module => PythonRuntime.Import("pygame");

            /// <summary><c>pygame.Surface((width, height))</c>: a 32-bit XRGB surface, as Gymnasium's envs create them.</summary>
            /// <param name="width">Columns.</param>
            /// <param name="height">Rows.</param>
            /// <returns>A new owned reference.</returns>
            /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
            internal static PyObject Surface(int width, int height) {
                using PyObject constructor = Module.GetAttr("Surface");
                using PyObject size = Oracle.PyConvert.ToTuple(new long[] { width, height });
                return constructor.Invoke(size);
            }

            /// <summary><c>pygame.Vector2(x, y)</c>.</summary>
            /// <param name="x">The x component.</param>
            /// <param name="y">The y component.</param>
            /// <returns>A new owned reference.</returns>
            /// <exception cref="PythonException">Thrown when the constructor raises.</exception>
            internal static PyObject Vector2(double x, double y) {
                using PyObject constructor = Module.GetAttr("Vector2");
                using var xValue = new PyFloat(x);
                using var yValue = new PyFloat(y);
                return constructor.Invoke(xValue, yValue);
            }

            /// <summary><c>pygame.version</c>.</summary>
            internal static class version {
                /// <summary><c>pygame.version.ver</c>, the pygame-ce version.</summary>
                /// <exception cref="PythonException">Thrown when the import or lookup fails.</exception>
                internal static string ver {
                    get {
                        using PyObject value = PythonRuntime.Import("pygame.version").GetAttr("ver");
                        return value.As<string>();
                    }
                }

                /// <summary><c>str(pygame.version.SDL)</c>, the bundled SDL version.</summary>
                /// <exception cref="PythonException">Thrown when the import or lookup fails.</exception>
                internal static string SDL {
                    get {
                        using PyObject value = PythonRuntime.Import("pygame.version").GetAttr("SDL");
                        return value.ToString() ?? "";
                    }
                }
            }

            /// <summary><c>pygame.display</c>.</summary>
            internal static class display {
                /// <summary><c>pygame.display.init()</c>: <c>gfxdraw</c> requires the video system (headless under <c>SDL_VIDEODRIVER=dummy</c>).</summary>
                /// <exception cref="PythonException">Thrown when initialization fails.</exception>
                internal static void init() {
                    using PyObject function = PythonRuntime.Import("pygame.display").GetAttr("init");
                    using PyObject _ = function.Invoke();
                }
            }

            /// <summary><c>pygame.surface</c>, where <c>Surface</c> is defined.</summary>
            internal static class surface {
                /// <summary><c>Surface</c> instance methods.</summary>
                internal static class Surface {
                    /// <summary><c>surface.fill(color)</c>.</summary>
                    /// <param name="surface">The surface.</param>
                    /// <param name="color">The colour as <c>(r, g, b)</c>.</param>
                    /// <exception cref="PythonException">Thrown when filling raises.</exception>
                    internal static void fill(PyObject surface, (int R, int G, int B) color) {
                        using PyObject method = surface.GetAttr("fill");
                        using PyObject rgb = Oracle.PyConvert.ToTuple(new long[] { color.R, color.G, color.B });
                        using PyObject _ = method.Invoke(rgb);
                    }

                    /// <summary><c>surface.get_flags()</c>: the surface's flags as an <c>int</c> (<c>pygame.SRCALPHA</c> is <c>0x10000</c>).</summary>
                    /// <param name="surface">The surface; stays owned by the caller.</param>
                    /// <returns>A new owned reference to the int.</returns>
                    /// <exception cref="PythonException">Thrown when the call fails.</exception>
                    internal static PyObject get_flags(PyObject surface) {
                        using PyObject method = surface.GetAttr("get_flags");
                        return method.Invoke();
                    }

                    /// <summary><c>surface.blit(source, (x, y))</c>: copies, or blends a source with per-pixel alpha, clipped to the surface.</summary>
                    /// <param name="surface">The destination; stays owned by the caller.</param>
                    /// <param name="source">The source; stays owned by the caller.</param>
                    /// <param name="x">Where the source's left column lands.</param>
                    /// <param name="y">Where the source's top row lands.</param>
                    /// <exception cref="PythonException">Thrown when blitting raises.</exception>
                    internal static void blit(PyObject surface, PyObject source, int x, int y) {
                        using PyObject method = surface.GetAttr("blit");
                        using PyObject position = Oracle.PyConvert.ToTuple(new long[] { x, y });
                        using PyObject _ = method.Invoke(source, position);
                    }
                }
            }

            /// <summary><c>pygame.draw</c>: the primitives Gymnasium's envs draw with besides gfxdraw.</summary>
            internal static class draw {
                /// <summary>The cached module; never dispose it.</summary>
                private static PyObject Module => PythonRuntime.Import("pygame.draw");

                /// <summary><c>draw.line(surface, color, start_pos, end_pos)</c>, width 1.</summary>
                /// <param name="surface">The surface; stays owned by the caller.</param>
                /// <param name="color">The colour as <c>(r, g, b, a)</c>.</param>
                /// <param name="start_pos">The start, an <c>(x, y)</c> value tuple of ints or floats (crossed by <see cref="Oracle.PyConvert.ToPython"/>).</param>
                /// <param name="end_pos">The end, likewise.</param>
                /// <exception cref="PythonException">Thrown when drawing raises.</exception>
                internal static void line(PyObject surface, (int R, int G, int B, int A) color, object start_pos, object end_pos) =>
                    Call("line", surface, color, start_pos, end_pos);

                /// <summary><c>draw.rect(surface, color, (x, y, w, h), width)</c>.</summary>
                /// <param name="surface">The surface; stays owned by the caller.</param>
                /// <param name="color">The colour as <c>(r, g, b, a)</c>.</param>
                /// <param name="rect">The rectangle as <c>(x, y, w, h)</c>.</param>
                /// <param name="width">0 fills, a positive width outlines, a negative one draws nothing.</param>
                /// <exception cref="PythonException">Thrown when drawing raises.</exception>
                internal static void rect(PyObject surface, (int R, int G, int B, int A) color, (long X, long Y, long W, long H) rect, long width) =>
                    Call("rect", surface, color, rect, width);

                /// <summary><c>draw.aaline(surface, color, start_pos, end_pos)</c>.</summary>
                /// <param name="surface">The surface; stays owned by the caller.</param>
                /// <param name="color">The colour as <c>(r, g, b, a)</c>.</param>
                /// <param name="start_pos">The start as an <c>(x, y)</c> value tuple.</param>
                /// <param name="end_pos">The end as an <c>(x, y)</c> value tuple.</param>
                /// <exception cref="PythonException">Thrown when drawing raises.</exception>
                internal static void aaline(PyObject surface, (int R, int G, int B, int A) color, object start_pos, object end_pos) =>
                    Call("aaline", surface, color, start_pos, end_pos);

                /// <summary><c>draw.aalines(surface, color, closed, points)</c>.</summary>
                /// <param name="surface">The surface; stays owned by the caller.</param>
                /// <param name="color">The colour as <c>(r, g, b, a)</c>.</param>
                /// <param name="closed">Whether the last point joins the first.</param>
                /// <param name="points">The points, crossed as a list of <c>(x, y)</c> float tuples.</param>
                /// <exception cref="PythonException">Thrown when drawing raises.</exception>
                internal static void aalines(PyObject surface, (int R, int G, int B, int A) color, bool closed, IReadOnlyList<(double X, double Y)> points) =>
                    Call("aalines", surface, color, closed, points.Select(point => (object?)point).ToList());

                /// <summary><c>draw.polygon(surface, color, points, width)</c>.</summary>
                /// <param name="surface">The surface; stays owned by the caller.</param>
                /// <param name="color">The colour as <c>(r, g, b, a)</c>.</param>
                /// <param name="points">The vertices, crossed as a list of <c>(x, y)</c> float tuples.</param>
                /// <param name="width">0 fills, a positive width outlines, a negative one draws nothing.</param>
                /// <exception cref="PythonException">Thrown when drawing raises (too few points).</exception>
                internal static void polygon(PyObject surface, (int R, int G, int B, int A) color, IReadOnlyList<(double X, double Y)> points, long width) =>
                    Call("polygon", surface, color, points.Select(point => (object?)point).ToList(), width);

                /// <summary><c>draw.circle(surface, color, center, radius, width)</c>.</summary>
                /// <param name="surface">The surface; stays owned by the caller.</param>
                /// <param name="color">The colour as <c>(r, g, b, a)</c>.</param>
                /// <param name="center">The centre as an <c>(x, y)</c> float tuple.</param>
                /// <param name="radius">The radius.</param>
                /// <param name="width">0 fills, a negative width draws nothing.</param>
                /// <exception cref="PythonException">Thrown when drawing raises.</exception>
                internal static void circle(PyObject surface, (int R, int G, int B, int A) color, (double X, double Y) center, double radius, long width) =>
                    Call("circle", surface, color, center, radius, width);

                /// <summary><c>draw.lines(surface, color, closed, points, width)</c>.</summary>
                /// <param name="surface">The surface; stays owned by the caller.</param>
                /// <param name="color">The colour as <c>(r, g, b, a)</c>.</param>
                /// <param name="closed">Whether the last point joins the first.</param>
                /// <param name="points">The points, crossed as a list of <c>(x, y)</c> float tuples.</param>
                /// <param name="width">The line width; below 1 draws nothing.</param>
                /// <exception cref="PythonException">Thrown when drawing raises (too few points).</exception>
                internal static void lines(PyObject surface, (int R, int G, int B, int A) color, bool closed, IReadOnlyList<(double X, double Y)> points, long width) =>
                    Call("lines", surface, color, closed, points.Select(point => (object?)point).ToList(), width);

                /// <summary>Calls a draw function with the surface, the colour and arguments converted by <see cref="Oracle.PyConvert.ToPython"/>.</summary>
                /// <param name="name">The function.</param>
                /// <param name="surface">The surface; stays owned by the caller.</param>
                /// <param name="color">The colour.</param>
                /// <param name="rest">The remaining positional arguments as CLR values.</param>
                private static void Call(string name, PyObject surface, (int R, int G, int B, int A) color, params object?[] rest) {
                    using PyObject function = Module.GetAttr(name);
                    var arguments = new List<PyObject> { surface };
                    try {
                        arguments.Add(Oracle.PyConvert.ToTuple(new long[] { color.R, color.G, color.B, color.A }));
                        foreach (object? value in rest)
                            arguments.Add(Oracle.PyConvert.ToPython(value));
                        using PyObject _ = function.Invoke(arguments.ToArray());
                    } finally {
                        // The surface is the caller's; everything after it was created here.
                        for (int i = 1; i < arguments.Count; i++)
                            arguments[i].Dispose();
                    }
                }
            }

            /// <summary><c>pygame.image</c>.</summary>
            internal static class image {
                /// <summary><c>pygame.image.load(path)</c>.</summary>
                /// <param name="path">The file.</param>
                /// <returns>A new owned reference to the surface.</returns>
                /// <exception cref="PythonException">Thrown when loading raises.</exception>
                internal static PyObject load(string path) {
                    using PyObject function = PythonRuntime.Import("pygame.image").GetAttr("load");
                    using var file = new PyString(path);
                    return function.Invoke(file);
                }

                /// <summary><c>pygame.image.frombytes(bytes, (width, height), format)</c>: a surface from raw pixels (copied).</summary>
                /// <param name="bytes">A Python <c>bytes</c>; stays owned by the caller.</param>
                /// <param name="width">The width.</param>
                /// <param name="height">The height.</param>
                /// <param name="format"><c>RGBA</c>, <c>RGB</c>, ...</param>
                /// <returns>A new owned reference to the surface.</returns>
                /// <exception cref="PythonException">Thrown for a size or byte count that does not fit, or an unknown format.</exception>
                internal static PyObject frombytes(PyObject bytes, int width, int height, string format) {
                    using PyObject function = PythonRuntime.Import("pygame.image").GetAttr("frombytes");
                    using PyObject size = Oracle.PyConvert.ToTuple(new long[] { width, height });
                    using var formatName = new PyString(format);
                    return function.Invoke(bytes, size, formatName);
                }
            }

            /// <summary><c>pygame.gfxdraw</c>, SDL_gfx's primitives.</summary>
            internal static class gfxdraw {
                /// <summary>The cached module; never dispose it.</summary>
                private static PyObject Module => PythonRuntime.Import("pygame.gfxdraw");

                /// <summary><c>gfxdraw.aapolygon(surface, points, color)</c>.</summary>
                /// <param name="surface">The surface.</param>
                /// <param name="points">The vertices, one <c>(x, y)</c> row each; they cross as a float64 NumPy array.</param>
                /// <param name="color">The colour as <c>(r, g, b, a)</c>.</param>
                /// <exception cref="PythonException">Thrown when drawing raises.</exception>
                internal static void aapolygon(PyObject surface, double[,] points, (int R, int G, int B, int A) color) => Polygon("aapolygon", surface, points, color);

                /// <summary><c>gfxdraw.filled_polygon(surface, points, color)</c>.</summary>
                /// <param name="surface">The surface.</param>
                /// <param name="points">The vertices, one <c>(x, y)</c> row each; they cross as a float64 NumPy array.</param>
                /// <param name="color">The colour as <c>(r, g, b, a)</c>.</param>
                /// <exception cref="PythonException">Thrown when drawing raises.</exception>
                internal static void filled_polygon(PyObject surface, double[,] points, (int R, int G, int B, int A) color) => Polygon("filled_polygon", surface, points, color);

                /// <summary><c>gfxdraw.aacircle(surface, x, y, r, color)</c>.</summary>
                /// <param name="surface">The surface.</param>
                /// <param name="x">The centre's column.</param>
                /// <param name="y">The centre's row.</param>
                /// <param name="r">The radius.</param>
                /// <param name="color">The colour as <c>(r, g, b, a)</c>.</param>
                /// <exception cref="PythonException">Thrown when drawing raises.</exception>
                internal static void aacircle(PyObject surface, long x, long y, long r, (int R, int G, int B, int A) color) => Ints("aacircle", surface, new long[] { x, y, r }, color);

                /// <summary><c>gfxdraw.filled_circle(surface, x, y, r, color)</c>.</summary>
                /// <param name="surface">The surface.</param>
                /// <param name="x">The centre's column.</param>
                /// <param name="y">The centre's row.</param>
                /// <param name="r">The radius.</param>
                /// <param name="color">The colour as <c>(r, g, b, a)</c>.</param>
                /// <exception cref="PythonException">Thrown when drawing raises.</exception>
                internal static void filled_circle(PyObject surface, long x, long y, long r, (int R, int G, int B, int A) color) => Ints("filled_circle", surface, new long[] { x, y, r }, color);

                /// <summary><c>gfxdraw.hline(surface, x1, x2, y, color)</c>.</summary>
                /// <param name="surface">The surface.</param>
                /// <param name="x1">One end's column.</param>
                /// <param name="x2">The other end's column.</param>
                /// <param name="y">The row.</param>
                /// <param name="color">The colour as <c>(r, g, b, a)</c>.</param>
                /// <exception cref="PythonException">Thrown when drawing raises.</exception>
                internal static void hline(PyObject surface, long x1, long x2, long y, (int R, int G, int B, int A) color) => Ints("hline", surface, new long[] { x1, x2, y }, color);

                /// <summary><c>gfxdraw.vline(surface, x, y1, y2, color)</c>.</summary>
                /// <param name="surface">The surface.</param>
                /// <param name="x">The column.</param>
                /// <param name="y1">One end's row.</param>
                /// <param name="y2">The other end's row.</param>
                /// <param name="color">The colour as <c>(r, g, b, a)</c>.</param>
                /// <exception cref="PythonException">Thrown when drawing raises.</exception>
                internal static void vline(PyObject surface, long x, long y1, long y2, (int R, int G, int B, int A) color) => Ints("vline", surface, new long[] { x, y1, y2 }, color);

                /// <summary>Calls a polygon primitive with the vertices crossed through NumSharp's interop.</summary>
                /// <param name="name">The primitive.</param>
                /// <param name="surface">The surface.</param>
                /// <param name="points">The vertices.</param>
                /// <param name="color">The colour.</param>
                private static void Polygon(string name, PyObject surface, double[,] points, (int R, int G, int B, int A) color) {
                    using PyObject function = Module.GetAttr(name);
                    using NDArray vertices = np.array(points);
                    using PyObject pythonVertices = vertices.ToNumpyCopy();
                    using PyObject rgba = Oracle.PyConvert.ToTuple(new long[] { color.R, color.G, color.B, color.A });
                    using PyObject _ = function.Invoke(surface, pythonVertices, rgba);
                }

                /// <summary>Calls a primitive whose geometry is a few ints.</summary>
                /// <param name="name">The primitive.</param>
                /// <param name="surface">The surface.</param>
                /// <param name="geometry">The ints, in the primitive's order.</param>
                /// <param name="color">The colour.</param>
                private static void Ints(string name, PyObject surface, long[] geometry, (int R, int G, int B, int A) color) {
                    using PyObject function = Module.GetAttr(name);
                    var arguments = new List<PyObject> { surface };
                    try {
                        foreach (long value in geometry)
                            arguments.Add(new PyInt(value));
                        arguments.Add(Oracle.PyConvert.ToTuple(new long[] { color.R, color.G, color.B, color.A }));
                        using PyObject _ = function.Invoke(arguments.ToArray());
                    } finally {
                        // The surface is the caller's; everything after it was created here.
                        for (int i = 1; i < arguments.Count; i++)
                            arguments[i].Dispose();
                    }
                }
            }

            /// <summary><c>pygame.transform</c>.</summary>
            internal static class transform {
                /// <summary><c>pygame.transform.flip(surface, flip_x, flip_y)</c>.</summary>
                /// <param name="surface">The surface.</param>
                /// <param name="flip_x">Whether to mirror horizontally.</param>
                /// <param name="flip_y">Whether to mirror vertically.</param>
                /// <returns>A new owned reference to the flipped copy.</returns>
                /// <exception cref="PythonException">Thrown when flipping raises.</exception>
                internal static PyObject flip(PyObject surface, bool flip_x, bool flip_y) {
                    using PyObject function = PythonRuntime.Import("pygame.transform").GetAttr("flip");
                    using PyObject x = flip_x.ToPython();
                    using PyObject y = flip_y.ToPython();
                    return function.Invoke(surface, x, y);
                }

                /// <summary><c>pygame.transform.scale(surface, (width, height))</c>: nearest-neighbour scaling.</summary>
                /// <param name="surface">The surface; stays owned by the caller.</param>
                /// <param name="width">The new width.</param>
                /// <param name="height">The new height.</param>
                /// <returns>A new owned reference to the scaled copy.</returns>
                /// <exception cref="PythonException">Thrown for a negative size (<c>ValueError</c>).</exception>
                internal static PyObject scale(PyObject surface, int width, int height) {
                    using PyObject function = PythonRuntime.Import("pygame.transform").GetAttr("scale");
                    using PyObject size = Oracle.PyConvert.ToTuple(new long[] { width, height });
                    return function.Invoke(surface, size);
                }

                /// <summary><c>pygame.transform.smoothscale(surface, (width, height))</c>: area-averaging shrink, interpolating expansion.</summary>
                /// <param name="surface">The surface; stays owned by the caller.</param>
                /// <param name="width">The new width.</param>
                /// <param name="height">The new height.</param>
                /// <returns>A new owned reference to the scaled copy.</returns>
                /// <exception cref="PythonException">Thrown for a negative size (<c>ValueError</c>).</exception>
                internal static PyObject smoothscale(PyObject surface, int width, int height) {
                    using PyObject function = PythonRuntime.Import("pygame.transform").GetAttr("smoothscale");
                    using PyObject size = Oracle.PyConvert.ToTuple(new long[] { width, height });
                    return function.Invoke(surface, size);
                }
            }

            /// <summary><c>pygame.surfarray</c>.</summary>
            internal static class surfarray {
                /// <summary><c>pygame.surfarray.array3d(surface)</c>: a <c>(W, H, 3)</c> uint8 copy of the pixels.</summary>
                /// <param name="surface">The surface.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the copy fails.</exception>
                internal static PyObject array3d(PyObject surface) {
                    using PyObject function = PythonRuntime.Import("pygame.surfarray").GetAttr("array3d");
                    return function.Invoke(surface);
                }

                /// <summary><c>pygame.surfarray.array_alpha(surface)</c>: a <c>(W, H)</c> uint8 copy of the per-pixel alpha (255 everywhere without it).</summary>
                /// <param name="surface">The surface.</param>
                /// <returns>A new owned reference.</returns>
                /// <exception cref="PythonException">Thrown when the copy fails.</exception>
                internal static PyObject array_alpha(PyObject surface) {
                    using PyObject function = PythonRuntime.Import("pygame.surfarray").GetAttr("array_alpha");
                    return function.Invoke(surface);
                }
            }

            /// <summary><c>pygame.math</c>, where <c>Vector2</c> is defined.</summary>
            internal static class math {
                /// <summary><c>Vector2</c> instance members.</summary>
                internal static class Vector2 {
                    /// <summary><c>v.rotate_rad(angle)</c>.</summary>
                    /// <param name="v">The vector.</param>
                    /// <param name="angle">The counter-clockwise angle in radians.</param>
                    /// <returns>A new owned reference to the rotated vector.</returns>
                    /// <exception cref="PythonException">Thrown when the call raises.</exception>
                    internal static PyObject rotate_rad(PyObject v, double angle) {
                        using PyObject method = v.GetAttr("rotate_rad");
                        using var value = new PyFloat(angle);
                        return method.Invoke(value);
                    }

                    /// <summary><c>v.x</c>, a Python <c>float</c>; describe it with <see cref="Oracle.ValueFacts.FromPython"/> to compare its bits.</summary>
                    /// <param name="v">The vector.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                    internal static PyObject x(PyObject v) => v.GetAttr("x");

                    /// <summary><c>v.y</c>, a Python <c>float</c>.</summary>
                    /// <param name="v">The vector.</param>
                    /// <returns>A new owned reference.</returns>
                    /// <exception cref="PythonException">Thrown when the attribute lookup fails.</exception>
                    internal static PyObject y(PyObject v) => v.GetAttr("y");
                }
            }
        }

        /// <summary>
        ///     <c>multiprocessing</c>: the start configuration Gymnasium's <c>AsyncVectorEnv</c> spawns its workers with. Embedded,
        ///     <c>sys.executable</c> is the .NET test host, so the spawn start method needs the real interpreter named.
        /// </summary>
        internal static class multiprocessing {
            /// <summary>The cached module; never dispose it.</summary>
            private static PyObject Module => PythonRuntime.Import("multiprocessing");

            /// <summary><c>multiprocessing.set_executable(executable)</c>: the interpreter spawned worker processes run.</summary>
            /// <param name="executable">The interpreter's path.</param>
            /// <exception cref="PythonException">Thrown when the call fails.</exception>
            internal static void set_executable(string executable) {
                using PyObject function = Module.GetAttr("set_executable");
                using var path = new PyString(executable);
                using PyObject _ = function.Invoke(path);
            }

            /// <summary><c>multiprocessing.get_start_method()</c>.</summary>
            /// <returns>The start method's name (<c>spawn</c> on Windows).</returns>
            /// <exception cref="PythonException">Thrown when the call fails.</exception>
            internal static string get_start_method() {
                using PyObject function = Module.GetAttr("get_start_method");
                using PyObject method = function.Invoke();
                return method.As<string>();
            }
        }

        /// <summary><c>cv2</c>, OpenCV's Python module: the oracle of <c>Gym.Utils.Cv2</c> and of <c>ResizeObservation</c>.</summary>
        internal static class cv2 {
            /// <summary>The cached module; never dispose it.</summary>
            private static PyObject Module => PythonRuntime.Import("cv2");

            /// <summary><c>cv2.INTER_LINEAR</c>.</summary>
            internal const int INTER_LINEAR = 1;

            /// <summary><c>cv2.INTER_AREA</c>.</summary>
            internal const int INTER_AREA = 3;

            /// <summary><c>cv2.__version__</c>.</summary>
            /// <exception cref="PythonException">Thrown when the import or lookup fails.</exception>
            internal static string __version__ {
                get {
                    using PyObject value = Module.GetAttr("__version__");
                    return value.As<string>();
                }
            }

            /// <summary><c>cv2.ipp</c>: whether OpenCV hands the calls it can to Intel IPP (process-wide, on by default in the wheels).</summary>
            internal static class ipp {
                /// <summary><c>cv2.ipp.useIPP()</c>.</summary>
                /// <returns>Whether IPP is in use.</returns>
                /// <exception cref="PythonException">Thrown when the call fails.</exception>
                internal static bool useIPP() {
                    using PyObject module = Module.GetAttr("ipp");
                    using PyObject function = module.GetAttr("useIPP");
                    using PyObject result = function.Invoke();
                    return result.As<bool>();
                }

                /// <summary><c>cv2.ipp.setUseIPP(flag)</c>: switches IPP for every later call in the process.</summary>
                /// <param name="flag">Whether to use IPP.</param>
                /// <exception cref="PythonException">Thrown when the call fails.</exception>
                internal static void setUseIPP(bool flag) {
                    using PyObject module = Module.GetAttr("ipp");
                    using PyObject function = module.GetAttr("setUseIPP");
                    using PyObject value = flag.ToPython();
                    using PyObject _ = function.Invoke(value);
                }
            }

            /// <summary><c>cv2.resize(src, dsize, interpolation=interpolation)</c>.</summary>
            /// <param name="src">The image, a NumPy uint8 or float32 array; stays owned by the caller.</param>
            /// <param name="width">The target width (<c>dsize[0]</c>).</param>
            /// <param name="height">The target height (<c>dsize[1]</c>).</param>
            /// <param name="interpolation"><see cref="INTER_AREA"/> or <see cref="INTER_LINEAR"/>.</param>
            /// <returns>A new owned reference to the resized array.</returns>
            /// <exception cref="PythonException">Thrown when OpenCV raises (<c>cv2.error</c>).</exception>
            internal static PyObject resize(PyObject src, int width, int height, int interpolation) {
                using PyObject function = Module.GetAttr("resize");
                using PyObject dsize = Oracle.PyConvert.ToTuple(new long[] { width, height });
                using var kwargs = new PyDict();
                using var flag = new PyInt(interpolation);
                kwargs["interpolation"] = flag;
                return function.Invoke(new[] { src, dsize }, kwargs);
            }
        }

        /// <summary><c>import Box2D</c>, the physics oracle of the box2d envs.</summary>
        internal static class Box2D {
            /// <summary><c>Box2D.__version__</c>.</summary>
            /// <exception cref="PythonException">Thrown when the import or lookup fails.</exception>
            internal static string __version__ {
                get {
                    using PyObject value = PythonRuntime.Import("Box2D").GetAttr("__version__");
                    return value.As<string>();
                }
            }
        }

        /// <summary><c>OpenGL</c>, PyOpenGL (a dependency of <c>mujoco</c>): which GPU drew Gymnasium's MuJoCo frames.</summary>
        internal static class OpenGL {
            /// <summary><c>OpenGL.GL</c>.</summary>
            internal static class GL {
                /// <summary><c>GL_RENDERER</c>: the GPU's name.</summary>
                internal const int GL_RENDERER = 0x1F01;

                /// <summary><c>GL_VERSION</c>: the OpenGL version and the driver's.</summary>
                internal const int GL_VERSION = 0x1F02;

                /// <summary>
                ///     <c>OpenGL.GL.glGetString(name).decode()</c>, of the GL context current on the calling thread: right after
                ///     a MuJoCo env's <c>render()</c>, Gymnasium's offscreen context.
                /// </summary>
                /// <param name="name"><see cref="GL_RENDERER"/> or <see cref="GL_VERSION"/>.</param>
                /// <returns>The string; empty when no context is current (PyOpenGL then returns <c>None</c>).</returns>
                /// <exception cref="PythonException">Thrown when PyOpenGL is missing or the call fails.</exception>
                internal static string glGetString(int name) {
                    using PyObject function = PythonRuntime.Import("OpenGL.GL").GetAttr("glGetString");
                    using var which = new PyInt(name);
                    using PyObject value = function.Invoke(which);
                    if (value.IsNone())
                        return "";
                    using PyObject decode = value.GetAttr("decode");
                    using PyObject text = decode.Invoke();
                    return text.As<string>();
                }
            }
        }

        /// <summary>The <c>mujoco</c> bindings, the oracle of Gym.NET's MuJoCo engine (DR-64).</summary>
        internal static class mujoco {
            /// <summary><c>mujoco.__version__</c>.</summary>
            /// <exception cref="PythonException">Thrown when the import or lookup fails.</exception>
            internal static string __version__ {
                get {
                    using PyObject value = PythonRuntime.Import("mujoco").GetAttr("__version__");
                    return value.As<string>();
                }
            }
        }

        /// <summary>JAX, which Gymnasium's tabular JAX envs run on (DR-122): its version, and the random functions the envs draw with.</summary>
        internal static class jax {
            /// <summary><c>jax.__version__</c>.</summary>
            /// <exception cref="PythonException">Thrown when the import or lookup fails.</exception>
            internal static string __version__ {
                get {
                    using PyObject value = PythonRuntime.Import("jax").GetAttr("__version__");
                    return value.As<string>();
                }
            }

            /// <summary><c>jax.config.jax_threefry_partitionable</c>: on by default since JAX 0.5, the setting Gym.NET's keys follow.</summary>
            /// <exception cref="PythonException">Thrown when the import or lookup fails.</exception>
            internal static bool threefry_partitionable {
                get {
                    using PyObject config = PythonRuntime.Import("jax").GetAttr("config");
                    using PyObject value = config.GetAttr("jax_threefry_partitionable");
                    return value.IsTrue();
                }
            }

            /// <summary>
            ///     <c>jax.jit</c>, the function itself: what <c>FuncEnv.transform(jax.jit)</c> applies to each of a functional env's
            ///     functions (DR-134).
            /// </summary>
            /// <returns>A new owned reference to the function.</returns>
            /// <exception cref="PythonException">Thrown when the import or lookup fails.</exception>
            internal static PyObject jit() => PythonRuntime.Import("jax").GetAttr("jit");

            /// <summary>
            ///     <c>jax.vmap</c>, the function itself: what <c>FuncEnv.transform(jax.vmap)</c> applies to each of a functional env's
            ///     functions, mapping every positional argument over its leading axis (DR-134).
            /// </summary>
            /// <returns>A new owned reference to the function.</returns>
            /// <exception cref="PythonException">Thrown when the import or lookup fails.</exception>
            internal static PyObject vmap() => PythonRuntime.Import("jax").GetAttr("vmap");

            /// <summary><c>jax.numpy</c>: the conversion the module functions' eager calls need (a NumPy hand has no <c>.at</c>).</summary>
            internal static class numpy {
                /// <summary><c>jax.numpy.asarray(x)</c>: a JAX array of a NumPy one, same dtype (64-bit dtypes as jit converts them).</summary>
                /// <param name="x">The array; stays owned by the caller.</param>
                /// <returns>A new owned reference to the JAX array.</returns>
                /// <exception cref="PythonException">Thrown when JAX cannot hold the value.</exception>
                internal static PyObject asarray(PyObject x) {
                    using PyObject function = PythonRuntime.Import("jax.numpy").GetAttr("asarray");
                    return function.Invoke(x);
                }
            }

            /// <summary><c>jax.random</c>: legacy keys, splits and draws, the oracle of the envs' inlined <c>JaxRandom</c>.</summary>
            internal static class random {
                /// <summary><c>jax.random.PRNGKey(seed)</c>: a legacy uint32 <c>(2,)</c> key.</summary>
                /// <param name="seed">The seed, a Python int.</param>
                /// <returns>A new owned reference to the key.</returns>
                /// <exception cref="PythonException">Thrown for a seed JAX refuses (beyond int64: <c>OverflowError</c>).</exception>
                internal static PyObject PRNGKey(PyObject seed) {
                    using PyObject function = PythonRuntime.Import("jax.random").GetAttr("PRNGKey");
                    return function.Invoke(seed);
                }

                /// <summary><c>jax.random.split(key, num)</c>: <paramref name="num"/> new keys as a uint32 <c>(num, 2)</c> array.</summary>
                /// <param name="key">The key.</param>
                /// <param name="num">How many keys.</param>
                /// <returns>A new owned reference to the keys.</returns>
                /// <exception cref="PythonException">Thrown for an invalid key, with JAX's message.</exception>
                internal static PyObject split(PyObject key, int num) {
                    using PyObject function = PythonRuntime.Import("jax.random").GetAttr("split");
                    using var count = new PyInt(num);
                    return function.Invoke(key, count);
                }

                /// <summary><c>jax.random.randint(key, (count,), minval, maxval)</c>: int32 draws.</summary>
                /// <param name="key">The key.</param>
                /// <param name="count">How many values.</param>
                /// <param name="minval">The inclusive lower bound.</param>
                /// <param name="maxval">The exclusive upper bound.</param>
                /// <returns>A new owned reference to the int32 array.</returns>
                /// <exception cref="PythonException">Thrown for an invalid key, with JAX's message.</exception>
                internal static PyObject randint(PyObject key, int count, int minval, int maxval) {
                    using PyObject function = PythonRuntime.Import("jax.random").GetAttr("randint");
                    using var length = new PyInt(count);
                    using var shape = new PyTuple(new PyObject[] { length });
                    using var low = new PyInt(minval);
                    using var high = new PyInt(maxval);
                    return function.Invoke(key, shape, low, high);
                }
            }
        }

        /// <summary>Flax, whose <c>flax.struct</c> Gymnasium's JAX Blackjack imports (DR-122): its version.</summary>
        internal static class flax {
            /// <summary><c>flax.__version__</c>.</summary>
            /// <exception cref="PythonException">Thrown when the import or lookup fails.</exception>
            internal static string __version__ {
                get {
                    using PyObject value = PythonRuntime.Import("flax").GetAttr("__version__");
                    return value.As<string>();
                }
            }
        }
    }
}
