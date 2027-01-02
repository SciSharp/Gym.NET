/**
 * Give every sidebar group an open initial state in DocFX's HTML and JSON navigation.
 * Run after DocFX groups the API entries so generated namespaces and nested manuals
 * get the same defaults. Leaves keep their original links and have no toggle.
 *
 * Only the build model changes. Readers can still collapse a group, and the existing
 * sidebar persistence restores their choices after the first render.
 *
 * @param {object} model A DocFX table of contents or one of its child nodes.
 * @returns {object} The same model with every nonempty group marked expanded.
 * @throws {TypeError} If DocFX supplies a null node or a non-iterable child list.
 */
exports.postTransform = function expandSections(model) {
  for (const item of model.items || []) {
    if (item.items && item.items.length) {
      item.expanded = true
      expandSections(item)
    }
  }
  return model
}
