using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Threading;
using System.Xml.Linq;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Gym.SourceGenerators {
    /// <summary>
    ///     Gym.NET's source generator. For every class marked <c>[GymOptions]</c> (DR-34) it writes a <c>&lt;Class&gt;Options</c>
    ///     record from the class's constructor and a constructor that takes it (an <c>EnvOptions</c>, and for a wrapper a
    ///     <c>WrapperOptions</c> naming its class, DR-117); for every record marked <c>[GymTuple]</c> or
    ///     <c>[GymDict]</c> (DR-13) it writes the conversions to and from the generic form, Python's <c>==</c> and Python's
    ///     <c>repr</c>. Generating from the code itself keeps the records in step with the constructors they describe.
    /// </summary>
    /// <remarks>
    ///     Each output is pure text computed from the symbol, so the incremental pipeline caches it by value and regenerates
    ///     only the classes that changed. A class that is not <c>partial</c> fails to compile with the compiler's own error
    ///     (CS0260), which names the class, so no diagnostic of the generator's own is needed.
    /// </remarks>
    [Generator(LanguageNames.CSharp)]
    public sealed class GymRecordsGenerator : IIncrementalGenerator {
        /// <summary>The attribute that asks for an options record (DR-34).</summary>
        private const string OptionsAttribute = "Gym.Utils.GymOptionsAttribute";

        /// <summary>The attribute that makes a positional record a Python tuple (DR-13).</summary>
        private const string TupleAttribute = "Gym.Utils.GymTupleAttribute";

        /// <summary>The attribute that makes a positional record a Python dict (DR-13).</summary>
        private const string DictAttribute = "Gym.Utils.GymDictAttribute";

        /// <summary>The attribute that names a parameter or property by its Python name.</summary>
        private const string PyNameAttribute = "Gym.Utils.PyNameAttribute";

        /// <summary>The base class of the typed info records (DR-91), whose <c>[GymDict]</c> records get <see cref="InfoRecord"/>'s members.</summary>
        private const string EnvInfoBase = "Gym.Envs.EnvInfo";

        /// <summary>The interface every wrapper implements: a <c>[GymOptions]</c> class that does gets a <c>WrapperOptions</c> record (DR-117).</summary>
        private const string WrapperInterface = "Gym.Envs.IWrapper";

        /// <summary>The common base of every options record (DR-117), as generated code names it.</summary>
        private const string EnvOptionsBase = "global::Gym.Envs.EnvOptions";

        /// <summary>The base of a wrapper's options record (DR-117), which adds the wrapper class, as generated code names it.</summary>
        private const string WrapperOptionsBase = "global::Gym.Envs.WrapperOptions";

        /// <summary>Types written fully qualified, special types by their keyword, nullable annotations kept.</summary>
        private static readonly SymbolDisplayFormat TypeFormat =
            SymbolDisplayFormat.FullyQualifiedFormat.AddMiscellaneousOptions(SymbolDisplayMiscellaneousOptions.IncludeNullableReferenceTypeModifier);

        /// <summary>Wires the three attribute pipelines to their emitters.</summary>
        /// <param name="context">The generator's initialization context.</param>
        public void Initialize(IncrementalGeneratorInitializationContext context) {
            IncrementalValuesProvider<GeneratedFile?> options = context.SyntaxProvider.ForAttributeWithMetadataName(OptionsAttribute,
                static (node, _) => node is ClassDeclarationSyntax,
                static (attributeContext, cancellationToken) => OptionsRecord(attributeContext, cancellationToken));
            IncrementalValuesProvider<GeneratedFile?> tuples = context.SyntaxProvider.ForAttributeWithMetadataName(TupleAttribute,
                static (node, _) => node is RecordDeclarationSyntax,
                static (attributeContext, cancellationToken) => CollectionRecord(attributeContext, asDict: false, cancellationToken));
            IncrementalValuesProvider<GeneratedFile?> dicts = context.SyntaxProvider.ForAttributeWithMetadataName(DictAttribute,
                static (node, _) => node is RecordDeclarationSyntax,
                static (attributeContext, cancellationToken) => CollectionRecord(attributeContext, asDict: true, cancellationToken));

            context.RegisterSourceOutput(options, Emit);
            context.RegisterSourceOutput(tuples, Emit);
            context.RegisterSourceOutput(dicts, Emit);
        }

        /// <summary>Adds one generated file, when the transform produced one.</summary>
        /// <param name="context">The output context.</param>
        /// <param name="file">The file, or <see langword="null"/> for a target that cannot be generated for.</param>
        private static void Emit(SourceProductionContext context, GeneratedFile? file) {
            if (file is not null)
                context.AddSource(file.HintName, file.Source);
        }

        /// <summary>
        ///     The options record of a <c>[GymOptions]</c> class: one property per constructor parameter (a wrapper's
        ///     <c>env</c> excepted), each remembering whether it was set, <c>ToKwargs()</c> holding the set ones by Python name,
        ///     and a constructor of the class that takes the record. Every record derives from <c>Gym.Envs.EnvOptions</c>; a
        ///     wrapper's (a class implementing <c>IWrapper</c> whose constructor takes <c>env</c>) derives from
        ///     <c>Gym.Envs.WrapperOptions</c> and names its class as <c>WrapperType</c>, so <c>Make(..., wrappers: [...])</c> and
        ///     <c>env.Wrap(...)</c> can build it over any env (DR-117).
        /// </summary>
        /// <param name="attributeContext">The attributed class.</param>
        /// <param name="cancellationToken">Cancels the transform.</param>
        /// <returns>The file, or <see langword="null"/> for a class without a usable public constructor.</returns>
        private static GeneratedFile? OptionsRecord(GeneratorAttributeSyntaxContext attributeContext, CancellationToken cancellationToken) {
            if (attributeContext.TargetSymbol is not INamedTypeSymbol type)
                return null;

            // The constructor make binds kwargs to first: the public one with the most parameters, without ref, out or params,
            // and not an env's twin taking the RenderMode enum (DR-84, DR-93), which PyKwargs tries last: the record carries
            // Gymnasium's string, as the kwargs do.
            IMethodSymbol? constructor = type.InstanceConstructors
                .Where(c => c.DeclaredAccessibility == Accessibility.Public && c.Parameters.All(p => p.RefKind == RefKind.None && !p.IsParams))
                .Where(c => !c.Parameters.Any(p => p.Type.Name == type.Name + "Options"))
                .OrderBy(c => c.Parameters.Any(p => IsRenderModeEnum(p.Type)) ? 1 : 0)
                .ThenByDescending(c => c.Parameters.Length)
                .FirstOrDefault();
            if (constructor is null)
                return null;
            cancellationToken.ThrowIfCancellationRequested();

            IParameterSymbol[] options = constructor.Parameters.Where(p => p.Name != "env").ToArray();
            IParameterSymbol? env = constructor.Parameters.FirstOrDefault(p => p.Name == "env");
            // A wrapper's record can build its wrapper around an env (DR-117) only when the class is a wrapper and the
            // constructor the record follows takes that env; any other class gets the common base alone.
            bool isWrapper = env is not null && type.AllInterfaces.Any(i => i.ToDisplayString() == WrapperInterface);

            // The record is generic when an option's type mentions the class's type parameters (a TObs fill value).
            ITypeParameterSymbol[] usedTypeParameters = type.TypeParameters.Where(t => options.Any(p => Mentions(p.Type, t))).ToArray();
            // Read after the record's type parameters are known: a copied <typeparamref> must name one of them.
            Dictionary<string, string> parameterDocs = ParameterDocs(constructor, options.Select(p => p.Name), usedTypeParameters.Select(t => t.Name));
            string recordName = type.Name + "Options";
            string recordTypeArguments = usedTypeParameters.Length == 0 ? "" : "<" + string.Join(", ", usedTypeParameters.Select(t => t.Name)) + ">";
            string classTypeParameters = type.TypeParameters.Length == 0 ? "" : "<" + string.Join(", ", type.TypeParameters.Select(t => t.Name)) + ">";
            string accessibility = type.DeclaredAccessibility == Accessibility.Public ? "public" : "internal";

            var source = new StringBuilder();
            source.AppendLine("// <auto-generated/>");
            source.AppendLine("#nullable enable");
            string? ns = type.ContainingNamespace.IsGlobalNamespace ? null : type.ContainingNamespace.ToDisplayString();
            if (ns is not null)
                source.Append("namespace ").Append(ns).AppendLine(" {");

            source.AppendLine("    /// <summary>");
            source.Append("    ///     The keyword arguments of <see cref=\"").Append(DocCref(type)).AppendLine("\"/>'s constructor as a typed record (DR-34), generated");
            source.AppendLine("    ///     from the constructor so it cannot drift from it. A property that is set becomes a keyword argument by its Python");
            source.AppendLine("    ///     name; one left unset is not passed, so <c>make</c> keeps the registered spec's value and the constructor its default.");
            if (isWrapper) {
                // The wrapper's own sentence: how the record is used to wrap, which an env's record has no use for.
                source.AppendLine("    ///     As a <see cref=\"global::Gym.Envs.WrapperOptions\"/> it also wraps any env in this wrapper, closed over the env's");
                source.AppendLine("    ///     own types: <c>Gymnasium.Make(id, wrappers: [...])</c> or <c>env.Wrap(...)</c> (DR-117).");
            }

            source.AppendLine("    /// </summary>");
            source.Append("    ").Append(accessibility).Append(" sealed partial record ").Append(recordName).Append(recordTypeArguments).Append(" : ")
                .Append(isWrapper ? WrapperOptionsBase : EnvOptionsBase).AppendLine(" {");

            foreach (IParameterSymbol parameter in options) {
                string property = PropertyName(parameter.Name);
                string field = "_" + char.ToLowerInvariant(property[0]) + property.Substring(1);
                string typeName = parameter.Type.ToDisplayString(TypeFormat);
                string initializer = parameter.HasExplicitDefaultValue ? " = " + Literal(parameter.ExplicitDefaultValue, parameter.Type) + ";" : " = default!;";
                source.Append("        /// <summary>The value of <see cref=\"").Append(property).AppendLine("\"/>, the constructor's default until set.</summary>");
                source.Append("        private ").Append(typeName).Append(' ').Append(field).AppendLine(initializer);
                source.Append("        /// <summary>Whether <see cref=\"").Append(property).AppendLine("\"/> was set, so it is passed on.</summary>");
                source.Append("        private bool ").Append(field).AppendLine("Set;");
                source.AppendLine("        /// <summary>");
                // The constructor's own <param> text, so the record documents what the constructor does with the value.
                if (parameterDocs.TryGetValue(parameter.Name, out string? documented))
                    source.Append("        ///     ").AppendLine(documented);
                source.Append("        ///     The <c>").Append(PythonName(parameter)).AppendLine("</c> keyword argument, passed on only once set.");
                source.AppendLine("        /// </summary>");
                source.Append("        public ").Append(typeName).Append(' ').Append(property).Append(" { get => ").Append(field).Append("; init { ").Append(field).Append(" = value; ")
                    .Append(field).AppendLine("Set = true; } }");
            }

            if (isWrapper) {
                // A generic class is named unbound and closed per env; a non-generic one is used as it is, so it says so.
                string closing = type.Arity > 0 ? "its definition, closed over the types of each env it wraps" : "used as it is, so an env of other types is refused";
                source.Append("        /// <summary>The wrapper class these options build, <see cref=\"").Append(DocCref(type)).Append("\"/>: ").Append(closing)
                    .AppendLine(".</summary>");
                source.Append("        public override global::System.Type WrapperType => typeof(").Append(UnboundTypeName(type)).AppendLine(");");
            }

            source.AppendLine("        /// <summary>The set properties as keyword arguments by Python name, in constructor order.</summary>");
            source.AppendLine("        /// <returns>A new dict the caller owns.</returns>");
            source.AppendLine("        public override global::Gym.Envs.Info ToKwargs() {");
            source.AppendLine("            var kwargs = new global::Gym.Envs.Info();");
            foreach (IParameterSymbol parameter in options) {
                string property = PropertyName(parameter.Name);
                string field = "_" + char.ToLowerInvariant(property[0]) + property.Substring(1);
                source.Append("            if (").Append(field).Append("Set) kwargs[").Append(SymbolDisplay.FormatLiteral(PythonName(parameter), true)).Append("] = ").Append(field).AppendLine(";");
            }

            source.AppendLine("            return kwargs;");
            source.AppendLine("        }");
            source.AppendLine("    }");
            source.AppendLine();

            // The class's constructor from the record; required parameters left unset are Python's missing-argument error.
            string[] required = options.Where(p => !p.HasExplicitDefaultValue && !p.IsOptional).Select(p => PythonName(p)).ToArray();
            string recordType = recordName + recordTypeArguments;
            source.Append("    partial class ").Append(type.Name).Append(classTypeParameters).AppendLine(" {");
            source.AppendLine("        /// <summary>");
            source.Append("        ///     Builds the ").Append(type.TypeKind == TypeKind.Class ? "instance" : "value").Append(" from its options record: the properties set, the constructor's defaults for the rest.")
                .AppendLine();
            source.AppendLine("        /// </summary>");
            if (env is not null)
                source.AppendLine("        /// <param name=\"env\">The env to wrap.</param>");
            source.AppendLine("        /// <param name=\"options\">The options.</param>");
            source.AppendLine("        /// <exception cref=\"global::System.ArgumentNullException\">Thrown when <paramref name=\"options\"/> is <see langword=\"null\"/>.</exception>");
            if (required.Length > 0)
                source.AppendLine("        /// <exception cref=\"global::NumSharp.TypeError\">Thrown when a required argument is unset, with Python's missing-argument message.</exception>");
            source.Append("        public ").Append(type.Name).Append('(');
            if (env is not null)
                source.Append(env.Type.ToDisplayString(TypeFormat)).Append(" env, ");
            source.Append(recordType).Append(" options) : this(");
            string checkedOptions = $"__CheckOptions(options)";
            source.Append(string.Join(", ", constructor.Parameters.Select(p => p.Name == "env" ? "env" : $"{checkedOptions}.{PropertyName(p.Name)}")));
            source.AppendLine(") { }");
            source.AppendLine();
            source.AppendLine("        /// <summary>Refuses a missing record, and required arguments left unset, as Python refuses a call missing them.</summary>");
            source.AppendLine("        /// <param name=\"options\">The options.</param>");
            source.AppendLine("        /// <returns><paramref name=\"options\"/>.</returns>");
            source.AppendLine("        /// <exception cref=\"global::System.ArgumentNullException\">Thrown when <paramref name=\"options\"/> is <see langword=\"null\"/>.</exception>");
            if (required.Length > 0)
                source.AppendLine("        /// <exception cref=\"global::NumSharp.TypeError\">Thrown when a required argument is unset.</exception>");
            source.Append("        private static ").Append(recordType).Append(" __CheckOptions(").Append(recordType).AppendLine(" options) {");
            source.AppendLine("            if (options is null)");
            source.AppendLine("                throw new global::System.ArgumentNullException(nameof(options));");
            if (required.Length > 0) {
                source.AppendLine("            global::Gym.Envs.Info set = options.ToKwargs();");
                source.Append("            string[] missing = new[] { ").Append(string.Join(", ", required.Select(r => SymbolDisplay.FormatLiteral(r, true)))).AppendLine(" }");
                source.AppendLine("                .Where(name => !set.ContainsKey(name)).ToArray();");
                source.AppendLine("            if (missing.Length > 0) {");
                source.AppendLine("                string[] quoted = missing.Select(name => \"'\" + name + \"'\").ToArray();");
                source.AppendLine("                string names = quoted.Length == 1 ? quoted[0] : quoted.Length == 2 ? quoted[0] + \" and \" + quoted[1]");
                source.AppendLine("                    : string.Join(\", \", quoted, 0, quoted.Length - 1) + \", and \" + quoted[quoted.Length - 1];");
                source.Append("                throw new global::NumSharp.TypeError(\"").Append(type.Name)
                    .AppendLine(".__init__() missing \" + missing.Length + \" required positional argument\" + (missing.Length == 1 ? \"\" : \"s\") + \": \" + names);");
                source.AppendLine("            }");
            }

            source.AppendLine("            return options;");
            source.AppendLine("        }");
            source.AppendLine("    }");
            if (ns is not null)
                source.AppendLine("}");

            string text = source.ToString();
            if (required.Length > 0)
                text = text.Replace("#nullable enable", "#nullable enable\nusing System.Linq;");
            return new GeneratedFile($"{HintPrefix(type)}.Options.g.cs", text);
        }

        /// <summary>
        ///     The members of a <c>[GymTuple]</c> or <c>[GymDict]</c> positional record: implicit conversions to and from the
        ///     generic form (<see langword="object"/>?[] for a tuple, <c>Info</c> for a dict), Python's <c>==</c> through
        ///     <c>PyEquality</c>, a hash consistent with it, and Python's <c>repr</c>; a tuple record also implements
        ///     <c>ITuple</c>, so code holding it as an <see langword="object"/> (a <c>Tuple</c> space's <c>contains</c>) reads its
        ///     items.
        /// </summary>
        /// <param name="attributeContext">The attributed record.</param>
        /// <param name="asDict">Whether the record is a dict (else a tuple).</param>
        /// <param name="cancellationToken">Cancels the transform.</param>
        /// <returns>The file, or <see langword="null"/> for a record without a primary constructor.</returns>
        private static GeneratedFile? CollectionRecord(GeneratorAttributeSyntaxContext attributeContext, bool asDict, CancellationToken cancellationToken) {
            if (attributeContext.TargetSymbol is not INamedTypeSymbol type || attributeContext.TargetNode is not RecordDeclarationSyntax declaration
                || declaration.ParameterList is null)
                return null;

            IMethodSymbol? primary = type.InstanceConstructors.FirstOrDefault(c => c.Parameters.Length == declaration.ParameterList.Parameters.Count
                                                                                  && c.Parameters.Select(p => p.Name).SequenceEqual(declaration.ParameterList.Parameters.Select(p => p.Identifier.ValueText)));
            if (primary is null)
                return null;
            cancellationToken.ThrowIfCancellationRequested();

            string typeParameters = type.TypeParameters.Length == 0 ? "" : "<" + string.Join(", ", type.TypeParameters.Select(t => t.Name)) + ">";
            string self = type.Name + typeParameters;
            string generic = asDict ? "global::Gym.Envs.Info" : "object?[]";
            bool isSealed = type.IsSealed;
            IParameterSymbol[] items = primary.Parameters.ToArray();

            // A typed info record (DR-91) reads its dict with conversions and keeps it inside: its own members, below.
            if (asDict && DerivesFrom(type, EnvInfoBase))
                return InfoRecord(type, self, items, isSealed);

            var source = new StringBuilder();
            source.AppendLine("// <auto-generated/>");
            source.AppendLine("#nullable enable");
            string? ns = type.ContainingNamespace.IsGlobalNamespace ? null : type.ContainingNamespace.ToDisplayString();
            if (ns is not null)
                source.Append("namespace ").Append(ns).AppendLine(" {");
            // A tuple record is also an ITuple: the run-time shape every tuple reader in Gym.NET already accepts (a Tuple space's
            // membership, PyEquality, repr, the step results' array walk), which the static conversions cannot reach through
            // an object reference, such as an env's observation checked by the env checker.
            source.Append("    partial record ").Append(self).AppendLine(asDict ? " {" : " : global::System.Runtime.CompilerServices.ITuple {");
            if (!asDict) {
                source.AppendLine("        /// <summary>The item count, for code that reads any tuple through <see cref=\"global::System.Runtime.CompilerServices.ITuple\"/>.</summary>");
                source.Append("        int global::System.Runtime.CompilerServices.ITuple.Length => ").Append(items.Length.ToString(CultureInfo.InvariantCulture)).AppendLine(";");
                source.AppendLine();
                source.AppendLine("        /// <summary>The item at a position, as the generic form holds it (the member itself, not a copy).</summary>");
                source.AppendLine("        /// <param name=\"index\">The position.</param>");
                source.AppendLine("        /// <returns>The item.</returns>");
                source.AppendLine("        /// <exception cref=\"global::System.IndexOutOfRangeException\">Thrown for a position outside the record.</exception>");
                source.AppendLine("        object? global::System.Runtime.CompilerServices.ITuple.this[int index] => index switch {");
                // Each arm cast to object?: without it the arms' best common type can be one member's (NumSharp converts a
                // long to an NDArray implicitly), and the switch would hand back a 0-d array for a long member.
                for (int index = 0; index < items.Length; index++)
                    source.Append("            ").Append(index.ToString(CultureInfo.InvariantCulture)).Append(" => (object?)").Append(items[index].Name).AppendLine(",");
                source.AppendLine("            _ => throw new global::System.IndexOutOfRangeException(),");
                source.AppendLine("        };");
                source.AppendLine();
            }

            // To the generic form.
            source.AppendLine("        /// <summary>");
            source.Append("        ///     The generic form (DR-13): ").AppendLine(asDict
                ? "an <c>Info</c> with the members by Python name, in declaration order, as a <c>Dict</c> space samples it."
                : "the members as an <see langword=\"object\"/>?[], Gym.NET's Python tuple, as a <c>Tuple</c> space samples it.");
            source.AppendLine("        /// </summary>");
            source.AppendLine("        /// <param name=\"value\">The record.</param>");
            source.AppendLine("        /// <returns>The generic form; its values are the record's, not copies.</returns>");
            source.AppendLine("        /// <exception cref=\"global::System.ArgumentNullException\">Thrown when <paramref name=\"value\"/> is <see langword=\"null\"/>.</exception>");
            source.Append("        public static implicit operator ").Append(generic).Append('(').Append(self).AppendLine(" value) {");
            source.AppendLine("            if (value is null)");
            source.AppendLine("                throw new global::System.ArgumentNullException(nameof(value));");
            if (asDict) {
                source.AppendLine("            return new global::Gym.Envs.Info {");
                foreach (IParameterSymbol item in items)
                    source.Append("                [").Append(SymbolDisplay.FormatLiteral(PythonName(item, PropertyOf(type, item)), true)).Append("] = value.").Append(item.Name).AppendLine(",");
                source.AppendLine("            };");
            } else {
                source.Append("            return new object?[] { ").Append(string.Join(", ", items.Select(i => "value." + i.Name))).AppendLine(" };");
            }

            source.AppendLine("        }");
            source.AppendLine();

            // From the generic form.
            source.AppendLine("        /// <summary>The record of a generic form: the items in order (a tuple) or the entries by Python name (a dict), each cast to its member's type.</summary>");
            source.AppendLine("        /// <param name=\"value\">The generic form.</param>");
            source.AppendLine("        /// <returns>The record, holding the generic form's values.</returns>");
            source.AppendLine("        /// <exception cref=\"global::System.ArgumentNullException\">Thrown when <paramref name=\"value\"/> is <see langword=\"null\"/>.</exception>");
            source.AppendLine(asDict
                ? "        /// <exception cref=\"global::NumSharp.KeyError\">Thrown when a member's key is missing.</exception>"
                : "        /// <exception cref=\"global::NumSharp.ValueError\">Thrown when the item count is not the record's: <c>expected 3 items, got 2</c>.</exception>");
            source.AppendLine("        /// <exception cref=\"global::System.InvalidCastException\">Thrown when a value is not of its member's type.</exception>");
            source.Append("        public static implicit operator ").Append(self).Append('(').Append(generic).AppendLine(" value) {");
            source.AppendLine("            if (value is null)");
            source.AppendLine("                throw new global::System.ArgumentNullException(nameof(value));");
            if (!asDict) {
                source.Append("            if (value.Length != ").Append(items.Length.ToString(CultureInfo.InvariantCulture)).AppendLine(")");
                source.Append("                throw new global::NumSharp.ValueError(\"expected ").Append(items.Length.ToString(CultureInfo.InvariantCulture))
                    .AppendLine(" items, got \" + value.Length);");
            }

            source.Append("            return new ").Append(self).Append('(');
            source.Append(string.Join(", ", items.Select((item, index) => {
                string cast = "(" + item.Type.ToDisplayString(TypeFormat) + ")";
                string read = asDict ? "value[" + SymbolDisplay.FormatLiteral(PythonName(item, PropertyOf(type, item)), true) + "]" : "value[" + index.ToString(CultureInfo.InvariantCulture) + "]";
                return cast + read + "!";
            })));
            source.AppendLine(");");
            source.AppendLine("        }");
            source.AppendLine();

            // Python's == and a consistent hash.
            source.AppendLine("        /// <summary>Python's <c>==</c>: the generic forms are equal (<c>PyEquality</c>), member by member; arrays compare by value.</summary>");
            source.AppendLine("        /// <param name=\"other\">The other record.</param>");
            source.AppendLine("        /// <returns><see langword=\"true\"/> when the records are equal.</returns>");
            source.Append("        public ").Append(isSealed ? "" : "virtual ").Append("bool Equals(").Append(self).AppendLine("? other) =>");
            source.Append("            other is not null && global::Gym.Utils.PyEquality.AreEqual((").Append(generic).Append(")this, (").Append(generic).AppendLine(")other);");
            source.AppendLine();
            source.AppendLine("        /// <summary>A hash consistent with <see cref=\"Equals(object)\"/>: the member count, as array members have no value hash.</summary>");
            source.AppendLine("        /// <returns>The hash.</returns>");
            source.Append("        public override int GetHashCode() => ").Append(items.Length.ToString(CultureInfo.InvariantCulture)).AppendLine(";");
            source.AppendLine();
            source.Append("        /// <summary>Python's <c>repr</c> of the generic form: ").Append(asDict ? "<c>{'a': 1, 'b': 2}</c>" : "<c>(1, 2)</c>").AppendLine(".</summary>");
            source.AppendLine("        /// <returns>The text.</returns>");
            source.Append("        public override string ToString() => global::Gym.Utils.PyBuiltins.Repr((").Append(generic).AppendLine(")this);");
            source.AppendLine("    }");
            if (ns is not null)
                source.AppendLine("}");
            return new GeneratedFile($"{HintPrefix(type)}.{(asDict ? "Dict" : "Tuple")}.g.cs", source.ToString());
        }

        /// <summary>
        ///     The members of a typed info record (DR-91, DR-94): a <c>[GymDict]</c> positional record deriving from
        ///     <c>Gym.Envs.EnvInfo</c>. The conversion from <c>Info</c> reads each member with <c>InfoExtensions.Get&lt;T&gt;</c>'s
        ///     conversions (a NumPy scalar to <see langword="double"/>), a member of a nullable type being optional (its key may
        ///     be absent) and any other required (a missing key raises Python's <c>KeyError</c>), and keeps the dict inside;
        ///     the conversion to <c>Info</c> gives that dict back (or the members); equality compares the members, never the dict.
        /// </summary>
        /// <param name="type">The record.</param>
        /// <param name="self">The record's name with its type parameters.</param>
        /// <param name="items">The primary constructor's parameters, the members in order.</param>
        /// <param name="isSealed">Whether the record is sealed (its <c>Equals</c> then is not virtual).</param>
        /// <returns>The file.</returns>
        private static GeneratedFile InfoRecord(INamedTypeSymbol type, string self, IParameterSymbol[] items, bool isSealed) {
            const string info = "global::Gym.Envs.Info";
            var source = new StringBuilder();
            source.AppendLine("// <auto-generated/>");
            source.AppendLine("#nullable enable");
            string? ns = type.ContainingNamespace.IsGlobalNamespace ? null : type.ContainingNamespace.ToDisplayString();
            if (ns is not null)
                source.Append("namespace ").Append(ns).AppendLine(" {");
            source.Append("    partial record ").Append(self).AppendLine(" {");

            // To the dict: the one the record was read from, else its members.
            source.AppendLine("        /// <summary>The record as an info dict (<c>EnvInfo.ToInfo</c>): the dict it was read from, the env's values kept, else its members by Python name.</summary>");
            source.AppendLine("        /// <param name=\"value\">The record.</param>");
            source.AppendLine("        /// <returns>A new dict; array values are shared, not copied.</returns>");
            source.AppendLine("        /// <exception cref=\"global::System.ArgumentNullException\">Thrown when <paramref name=\"value\"/> is <see langword=\"null\"/>.</exception>");
            source.Append("        public static implicit operator ").Append(info).Append('(').Append(self).AppendLine(" value) {");
            source.AppendLine("            if (value is null)");
            source.AppendLine("                throw new global::System.ArgumentNullException(nameof(value));");
            source.AppendLine("            return value.ToInfo();");
            source.AppendLine("        }");
            source.AppendLine();

            // From the dict: converting reads, optional members for nullable types, the dict kept inside.
            source.AppendLine("        /// <summary>");
            source.AppendLine("        ///     The typed record of an env's info dict (DR-91): each member read with <c>InfoExtensions.Get&lt;T&gt;</c>'s conversions,");
            source.AppendLine("        ///     a nullable member <see langword=\"null\"/> when its key is absent; the record keeps the dict, whose values its indexer reads.");
            source.AppendLine("        /// </summary>");
            source.AppendLine("        /// <param name=\"value\">The info dict, typically <c>step.Info</c>; the record shares it.</param>");
            source.AppendLine("        /// <returns>The record.</returns>");
            source.AppendLine("        /// <exception cref=\"global::System.ArgumentNullException\">Thrown when <paramref name=\"value\"/> is <see langword=\"null\"/>.</exception>");
            source.AppendLine("        /// <exception cref=\"global::NumSharp.KeyError\">Thrown, with Python's message, when the key of a member that is not nullable is missing.</exception>");
            source.AppendLine("        /// <exception cref=\"global::System.InvalidCastException\">Thrown when a value cannot be read as its member's type.</exception>");
            source.AppendLine("        /// <exception cref=\"global::System.OverflowException\">Thrown when an integer does not fit its member's type.</exception>");
            source.Append("        public static implicit operator ").Append(self).Append('(').Append(info).AppendLine(" value) {");
            source.AppendLine("            if (value is null)");
            source.AppendLine("                throw new global::System.ArgumentNullException(nameof(value));");
            source.Append("            return new ").Append(self).AppendLine("(");
            for (int index = 0; index < items.Length; index++) {
                IParameterSymbol item = items[index];
                string key = SymbolDisplay.FormatLiteral(PythonName(item, PropertyOf(type, item)), true);
                string typeName = item.Type.ToDisplayString(TypeFormat);
                source.Append("                ");
                if (IsNullableMember(item)) {
                    source.Append("global::Gym.Envs.InfoExtensions.Get<").Append(typeName).Append(">(value, ").Append(key).Append(')');
                } else {
                    // A required key reads as the dict's indexer would fail: Python's KeyError with the key's repr.
                    source.Append("value.ContainsKey(").Append(key).Append(") ? global::Gym.Envs.InfoExtensions.Get<").Append(typeName).Append(">(value, ").Append(key)
                        .Append(")! : throw new global::NumSharp.KeyError(global::Gym.Utils.PyBuiltins.Repr(").Append(key).Append("))");
                }

                source.AppendLine(index < items.Length - 1 ? "," : ")");
            }

            source.AppendLine("            { Source = value };");
            source.AppendLine("        }");
            source.AppendLine();

            // The members as a dict, a null member's key left out.
            source.AppendLine("        /// <summary>The members as a new dict by Python name, in declaration order, a <see langword=\"null\"/> member's key left out.</summary>");
            source.AppendLine("        /// <returns>A new dict.</returns>");
            source.Append("        protected override ").Append(info).AppendLine(" ToInfoCore() {");
            source.Append("            var info = new ").Append(info).AppendLine("();");
            foreach (IParameterSymbol item in items) {
                string key = SymbolDisplay.FormatLiteral(PythonName(item, PropertyOf(type, item)), true);
                bool nullableValue = item.Type is INamedTypeSymbol { OriginalDefinition.SpecialType: SpecialType.System_Nullable_T };
                if (IsNullableMember(item))
                    source.Append("            if (").Append(item.Name).Append(" is not null) info[").Append(key).Append("] = ").Append(item.Name).AppendLine(nullableValue ? ".Value;" : ";");
                else
                    source.Append("            info[").Append(key).Append("] = ").Append(item.Name).AppendLine(";");
            }

            source.AppendLine("            return info;");
            source.AppendLine("        }");
            source.AppendLine();

            // Record equality over the members (never the dict inside), a hash consistent with it, and Python's repr.
            source.AppendLine("        /// <summary>Record equality (DR-92): the members compare as Python's <c>==</c> compares them (<c>PyEquality</c>), arrays by value; the dict inside takes no part.</summary>");
            source.AppendLine("        /// <param name=\"other\">The other record.</param>");
            source.AppendLine("        /// <returns><see langword=\"true\"/> when the members are equal.</returns>");
            source.Append("        public ").Append(isSealed ? "" : "virtual ").Append("bool Equals(").Append(self).AppendLine("? other) =>");
            source.AppendLine("            other is not null && global::Gym.Utils.PyEquality.AreEqual(ToInfoCore(), other.ToInfoCore());");
            source.AppendLine();
            source.AppendLine("        /// <summary>A hash consistent with <see cref=\"Equals(object)\"/>: the member count, as array members have no value hash.</summary>");
            source.AppendLine("        /// <returns>The hash.</returns>");
            source.Append("        public override int GetHashCode() => ").Append(items.Length.ToString(CultureInfo.InvariantCulture)).AppendLine(";");
            source.AppendLine();
            source.AppendLine("        /// <summary>Python's <c>repr</c> of the info dict (<c>ToInfo()</c>): <c>{'x_position': np.float64(0.1), ...}</c>.</summary>");
            source.AppendLine("        /// <returns>The text.</returns>");
            source.AppendLine("        public override string ToString() => global::Gym.Utils.PyBuiltins.Repr(ToInfo());");
            source.AppendLine("    }");
            if (ns is not null)
                source.AppendLine("}");
            return new GeneratedFile($"{HintPrefix(type)}.Info.g.cs", source.ToString());
        }

        /// <summary>Whether a type derives, directly or not, from the class of the given full name.</summary>
        /// <param name="type">The type.</param>
        /// <param name="baseName">The base class's full name.</param>
        /// <returns><see langword="true"/> when the class is among its bases.</returns>
        private static bool DerivesFrom(INamedTypeSymbol type, string baseName) {
            for (INamedTypeSymbol? level = type.BaseType; level is not null; level = level.BaseType) {
                if (level.ToDisplayString() == baseName)
                    return true;
            }

            return false;
        }

        /// <summary>
        ///     Whether an info record's member is optional: its type is a <see cref="System.Nullable{T}"/> or a reference type
        ///     annotated nullable (<c>NDArray?</c>), the mark of a key the env does not always send.
        /// </summary>
        /// <param name="parameter">The member's primary constructor parameter.</param>
        /// <returns><see langword="true"/> for an optional member.</returns>
        private static bool IsNullableMember(IParameterSymbol parameter) =>
            parameter.Type is INamedTypeSymbol { OriginalDefinition.SpecialType: SpecialType.System_Nullable_T }
            || (parameter.Type.IsReferenceType && parameter.NullableAnnotation == NullableAnnotation.Annotated);

        /// <summary>The property a positional record declares for a primary constructor parameter, where its attributes may sit.</summary>
        /// <param name="type">The record.</param>
        /// <param name="parameter">The parameter.</param>
        /// <returns>The property, or <see langword="null"/>.</returns>
        private static IPropertySymbol? PropertyOf(INamedTypeSymbol type, IParameterSymbol parameter) =>
            type.GetMembers(parameter.Name).OfType<IPropertySymbol>().FirstOrDefault();

        /// <summary>
        ///     A parameter's Python name, as <c>PyKwargs.ParameterName</c> computes it at run time: its <c>[PyName]</c> (or its
        ///     property's), else the snake_case of its name.
        /// </summary>
        /// <param name="parameter">The parameter.</param>
        /// <param name="property">The record property it declares, or <see langword="null"/>.</param>
        /// <returns>The Python name.</returns>
        private static string PythonName(IParameterSymbol parameter, IPropertySymbol? property = null) {
            foreach (AttributeData attribute in parameter.GetAttributes().Concat(property?.GetAttributes() ?? Enumerable.Empty<AttributeData>())) {
                if (attribute.AttributeClass?.ToDisplayString() == PyNameAttribute && attribute.ConstructorArguments.Length == 1
                    && attribute.ConstructorArguments[0].Value is string name)
                    return name;
            }

            return SnakeCase(parameter.Name);
        }

        /// <summary>
        ///     Gym.NET's snake_case rule (<c>PyAttributes.SnakeCase</c>), which must agree with the run-time binding: a word
        ///     starts at an upper-case letter after a lower-case one or a digit, and at the last capital of an acronym.
        /// </summary>
        /// <param name="name">A C# name.</param>
        /// <returns>The snake_case name.</returns>
        private static string SnakeCase(string name) {
            var text = new StringBuilder(name.Length + 4);
            for (int i = 0; i < name.Length; i++) {
                char c = name[i];
                if (char.IsUpper(c)) {
                    bool afterLower = i > 0 && (char.IsLower(name[i - 1]) || char.IsDigit(name[i - 1]));
                    bool endsAcronym = i > 0 && char.IsUpper(name[i - 1]) && i + 1 < name.Length && char.IsLower(name[i + 1]);
                    if (afterLower || endsAcronym)
                        text.Append('_');
                    text.Append(char.ToLowerInvariant(c));
                } else {
                    text.Append(c);
                }
            }

            return text.ToString();
        }

        /// <summary>A parameter name as a property name: PascalCase, the words of a snake_case name joined (<c>enable_wind</c> is <c>EnableWind</c>).</summary>
        /// <param name="name">The parameter name.</param>
        /// <returns>The property name.</returns>
        private static string PropertyName(string name) {
            string[] words = name.Split(new[] { '_' }, StringSplitOptions.RemoveEmptyEntries);
            return string.Concat(words.Select(word => char.ToUpperInvariant(word[0]) + word.Substring(1)));
        }

        /// <summary>
        ///     A constructor parameter's default as a C# expression of its type: a literal with the type's suffix, an enum
        ///     member's cast, <c>default!</c> for <see langword="null"/>.
        /// </summary>
        /// <param name="value">The default value Roslyn reports.</param>
        /// <param name="type">The parameter's type.</param>
        /// <returns>The expression.</returns>
        private static string Literal(object? value, ITypeSymbol type) {
            if (value is null)
                return "default!";
            ITypeSymbol target = type is INamedTypeSymbol { OriginalDefinition.SpecialType: SpecialType.System_Nullable_T } nullable ? nullable.TypeArguments[0] : type;
            string typeName = target.ToDisplayString(TypeFormat);
            if (target.TypeKind == TypeKind.Enum)
                return "(" + typeName + ")(" + SymbolDisplay.FormatPrimitive(value, quoteStrings: true, useHexadecimalNumbers: false) + ")";
            switch (value) {
                case bool flag:
                    return flag ? "true" : "false";
                case string text:
                    return SymbolDisplay.FormatLiteral(text, quote: true);
                case char character:
                    return SymbolDisplay.FormatLiteral(character, quote: true);
                case float single:
                    return float.IsNaN(single) ? "float.NaN" : float.IsPositiveInfinity(single) ? "float.PositiveInfinity"
                        : float.IsNegativeInfinity(single) ? "float.NegativeInfinity" : single.ToString("R", CultureInfo.InvariantCulture) + "F";
                case double number:
                    return double.IsNaN(number) ? "double.NaN" : double.IsPositiveInfinity(number) ? "double.PositiveInfinity"
                        : double.IsNegativeInfinity(number) ? "double.NegativeInfinity" : number.ToString("R", CultureInfo.InvariantCulture) + "D";
                case decimal money:
                    return money.ToString(CultureInfo.InvariantCulture) + "M";
                default:
                    // Every integer type: a cast keeps narrow types exact, the literal itself is in range.
                    return "(" + typeName + ")" + SymbolDisplay.FormatPrimitive(value, quoteStrings: true, useHexadecimalNumbers: false);
            }
        }

        /// <summary>
        ///     The <c>&lt;param&gt;</c> texts of a constructor's documentation, by parameter name, as single lines, ready to sit
        ///     on the record's properties. Read from the compiler's documentation when the project produces it, else from the
        ///     <c>///</c> comment lines themselves, which the compiler keeps as plain trivia when documentation is off.
        /// </summary>
        /// <param name="constructor">The constructor.</param>
        /// <param name="optionNames">
        ///     The parameters that become record properties: a <c>&lt;paramref&gt;</c> to one of them turns into a
        ///     <c>&lt;see cref&gt;</c> to its property.
        /// </param>
        /// <param name="recordTypeParameters">The record's own type parameters, the only ones a copied <c>&lt;typeparamref&gt;</c> may name.</param>
        /// <returns>The texts.</returns>
        /// <remarks>
        ///     A property has no parameters, so a <c>&lt;paramref&gt;</c> copied as it stands is a broken reference: the
        ///     compiler warns (CS1734) in every project that generates documentation, the consumer's included. References to
        ///     other parameters (a wrapper's <c>env</c>) and to type parameters the record lacks become <c>&lt;c&gt;</c> text.
        /// </remarks>
        private static Dictionary<string, string> ParameterDocs(IMethodSymbol constructor, IEnumerable<string> optionNames, IEnumerable<string> recordTypeParameters) {
            var docs = new Dictionary<string, string>(StringComparer.Ordinal);
            var properties = new HashSet<string>(optionNames, StringComparer.Ordinal);
            var typeParameters = new HashSet<string>(recordTypeParameters, StringComparer.Ordinal);
            string? xml = constructor.GetDocumentationCommentXml();
            if (string.IsNullOrWhiteSpace(xml))
                xml = DocumentationFromTrivia(constructor);
            if (string.IsNullOrWhiteSpace(xml))
                return docs;
            try {
                foreach (XElement param in XElement.Parse(xml).Elements("param")) {
                    string? name = param.Attribute("name")?.Value;
                    if (name is null)
                        continue;
                    // ToList: the loop replaces the elements it walks.
                    foreach (XElement reference in param.Descendants("paramref").ToList()) {
                        string target = reference.Attribute("name")?.Value ?? "";
                        reference.ReplaceWith(properties.Contains(target)
                            ? new XElement("see", new XAttribute("cref", PropertyName(target)))
                            : new XElement("c", target));
                    }

                    foreach (XElement reference in param.Descendants("typeparamref").ToList()) {
                        string target = reference.Attribute("name")?.Value ?? "";
                        if (!typeParameters.Contains(target))
                            reference.ReplaceWith(new XElement("c", target));
                    }

                    // The inner XML, so <c> and <see> survive, collapsed to one line for the generated comment.
                    string inner = string.Concat(param.Nodes().Select(node => node.ToString()));
                    docs[name] = string.Join(" ", inner.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries).Select(line => line.Trim()));
                }
            } catch (System.Xml.XmlException) {
                // Malformed documentation: the generic text stands in.
            }

            return docs;
        }

        /// <summary>
        ///     A declaration's <c>///</c> comment as one XML document, from its leading trivia: the lines without their
        ///     <c>///</c>, wrapped in a root element, as the compiler would have read them.
        /// </summary>
        /// <param name="symbol">The documented symbol.</param>
        /// <returns>The XML, or <see langword="null"/> when the declaration has no <c>///</c> lines.</returns>
        private static string? DocumentationFromTrivia(ISymbol symbol) {
            SyntaxReference? reference = symbol.DeclaringSyntaxReferences.FirstOrDefault();
            if (reference is null)
                return null;
            var lines = new List<string>();
            foreach (SyntaxTrivia trivia in reference.GetSyntax().GetLeadingTrivia()) {
                // Structured trivia when documentation is on, plain single-line comments when it is off: both read as text.
                foreach (string line in trivia.ToFullString().Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries)) {
                    string trimmed = line.TrimStart();
                    if (trimmed.StartsWith("///", StringComparison.Ordinal))
                        lines.Add(trimmed.Substring(3));
                }
            }

            return lines.Count == 0 ? null : "<doc>" + string.Join("\n", lines) + "</doc>";
        }

        /// <summary>
        ///     Whether a parameter type is Gym.NET's <c>Gym.Envs.RenderMode</c> enum, or its nullable form: the mark of an env's
        ///     hand-written twin constructor (DR-84, DR-93), which the options record does not follow.
        /// </summary>
        /// <param name="type">The parameter's type.</param>
        /// <returns><see langword="true"/> for the enum.</returns>
        private static bool IsRenderModeEnum(ITypeSymbol type) {
            // RenderMode? is Nullable<RenderMode>: look through it to the enum it wraps.
            ITypeSymbol underlying = type is INamedTypeSymbol { OriginalDefinition.SpecialType: SpecialType.System_Nullable_T } nullable ? nullable.TypeArguments[0] : type;
            return underlying.TypeKind == TypeKind.Enum && underlying.ToDisplayString() == "Gym.Envs.RenderMode";
        }

        /// <summary>Whether a type mentions a type parameter anywhere (as itself, an array element, or a type argument).</summary>
        /// <param name="type">The type.</param>
        /// <param name="parameter">The type parameter.</param>
        /// <returns><see langword="true"/> when it does.</returns>
        private static bool Mentions(ITypeSymbol type, ITypeParameterSymbol parameter) => type switch {
            ITypeParameterSymbol candidate => SymbolEqualityComparer.Default.Equals(candidate, parameter),
            IArrayTypeSymbol array => Mentions(array.ElementType, parameter),
            INamedTypeSymbol named => named.TypeArguments.Any(argument => Mentions(argument, parameter)),
            _ => false,
        };

        /// <summary>
        ///     The operand of a C# <c>typeof</c> naming a class's unbound definition, fully qualified:
        ///     <c>global::Gym.Wrappers.TimeLimit&lt;,&gt;</c>, a non-generic class by its plain name, and each containing type with
        ///     its own arity (<c>Outer&lt;&gt;.Inner&lt;,&gt;</c>), since C# names a nested generic class only through unbound
        ///     containers.
        /// </summary>
        /// <param name="type">The class.</param>
        /// <returns>The operand, without the <c>typeof</c>.</returns>
        private static string UnboundTypeName(INamedTypeSymbol type) {
            var segments = new List<string>();
            for (INamedTypeSymbol? level = type; level is not null; level = level.ContainingType)
                segments.Insert(0, level.Name + (level.Arity == 0 ? "" : "<" + new string(',', level.Arity - 1) + ">"));
            string ns = type.ContainingNamespace.IsGlobalNamespace ? "" : type.ContainingNamespace.ToDisplayString() + ".";
            return "global::" + ns + string.Join(".", segments);
        }

        /// <summary>The <c>cref</c> of a type in generated documentation: its name, with <c>{T}</c> for type parameters.</summary>
        /// <param name="type">The type.</param>
        /// <returns>The cref text.</returns>
        private static string DocCref(INamedTypeSymbol type) =>
            type.TypeParameters.Length == 0 ? type.Name : type.Name + "{" + string.Join(", ", type.TypeParameters.Select(t => t.Name)) + "}";

        /// <summary>A unique, file-system-safe prefix for a type's generated files: its full metadata name.</summary>
        /// <param name="type">The type.</param>
        /// <returns>The prefix.</returns>
        private static string HintPrefix(INamedTypeSymbol type) =>
            (type.ContainingNamespace.IsGlobalNamespace ? "" : type.ContainingNamespace.ToDisplayString() + ".") + type.MetadataName.Replace('`', '_');

        /// <summary>One generated file, compared by value so the incremental pipeline can cache it.</summary>
        private sealed class GeneratedFile : IEquatable<GeneratedFile> {
            /// <summary>Holds the file.</summary>
            /// <param name="hintName">The file's name in the compilation.</param>
            /// <param name="source">The C# text.</param>
            public GeneratedFile(string hintName, string source) {
                HintName = hintName;
                Source = source;
            }

            /// <summary>The file's name in the compilation.</summary>
            public string HintName { get; }

            /// <summary>The C# text.</summary>
            public string Source { get; }

            /// <summary>Equal when both the name and the text are.</summary>
            /// <param name="other">The other file.</param>
            /// <returns><see langword="true"/> when equal.</returns>
            public bool Equals(GeneratedFile? other) => other is not null && HintName == other.HintName && Source == other.Source;

            /// <summary>Equal when <paramref name="obj"/> is an equal file.</summary>
            /// <param name="obj">The other object.</param>
            /// <returns><see langword="true"/> when equal.</returns>
            public override bool Equals(object? obj) => Equals(obj as GeneratedFile);

            /// <summary>A hash of the name and the text.</summary>
            /// <returns>The hash.</returns>
            public override int GetHashCode() => (HintName.GetHashCode() * 397) ^ Source.GetHashCode();
        }
    }
}
