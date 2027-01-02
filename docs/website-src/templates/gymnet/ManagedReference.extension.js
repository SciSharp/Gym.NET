// DocFX builds the reference from the compiled projects, including partial declarations
// in obj/. Only the hand-written declarations have a source file on GitHub.
exports.preTransform = function (model) {
  var overloads = Object.create(null)
  var members = model.children || []
  fixTupleNames(model)
  members.forEach(function (member) {
    if (generated(member)) member.source = null
    fixTupleNames(member)

    // A group of overloads shares one bookmark in addition to each signature's own id.
    if (member.overload && member.overload.uid) {
      var uid = member.overload.uid
      if (overloads[uid]) member.overload = null
      overloads[uid] = true
    }
  })
  if (generated(model)) {
    // For a partial class, link to its constructor. Entirely generated types such as
    // option records have no checked-in declaration.
    var ctor = members.find(function (m) { return m.type.toLowerCase() === 'constructor' && m.source })
    model.source = ctor ? ctor.source : null
  }

  // Only the full namespace contains public types. DocFX otherwise constructs a
  // breadcrumb linking to an intermediate Gym.Experimental.html that never exists.
  if (model.namespace && model.namespace.uid === 'Gym.Experimental.Functional') {
    model.namespace.specName[0].value = '<a class="xref" href="Gym.Experimental.Functional.html">Gym.Experimental.Functional</a>'
  }
  return model
}

function generated(item) {
  return item.source && item.source.remote && /\/obj\//.test(item.source.remote.path)
}

// Tuple labels are local to each C# signature. DocFX reuses the first labels for
// every tuple with the same element types and invents Learn URLs for them. Keep
// names in the declarations and just the linked element types in the summaries.
function fixTupleNames(item) {
  var syntax = item.syntax || {}
  var slots = (syntax.parameters || []).concat(syntax.return || [], item.seealso || [])
  var types = slots.map(function (slot) { return slot.type }).concat(item.inheritance || [])
  types.forEach(function (type) {
    var names = type && type.specName
    if (!names) return
    names.forEach(function (name) {
      name.value = name.value.replace(/ <a [^>]*href="https:\/\/learn\.microsoft\.com\/dotnet\/api\/system\.valuetuple-[^"]+-\.[^"]+"[^>]*>[^<]+<\/a>/gi, '')
    })
  })
}
