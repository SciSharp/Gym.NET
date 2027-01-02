// Run with Node 22 or later: node --test tools/docs/code-wrap.test.mjs
// These fixtures model the text runs supplied by DocFX's highlight.js hook.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { displayLines, formatForCopy, planBreaks } from '../../docs/website-src/templates/gymnet/public/code-wrap.js'

/**
 * Project the CSS-only breaks into a string for exact layout comparisons.
 * Apply cuts backwards so earlier positions still refer to the source text.
 *
 * @param {object[]} runs Highlighted text runs in DOM order.
 * @param {string} language DocFX language name or "signature".
 * @param {number} width Available monospace columns.
 * @returns {string} Visible rows joined with newlines.
 */
function layout(runs, language, width) {
  return displayLines(runs, language).map(line => {
    let text = line.text
    for (const cut of planBreaks(line, width, language).reverse()) {
      text = text.slice(0, cut.end) + '\n' + ' '.repeat(cut.indent) + text.slice(cut.start)
    }
    return text
  }).join('\n')
}

test('a fitting Step deconstruction stays together and the first break precedes =', () => {
  const tuple = '    (observation, double reward, bool terminated, bool truncated, info)'
  const call = '= env.Step(action);'
  const original = tuple + '\n        ' + call
  const wide = tuple + ' ' + call
  const runs = [{ text: original }]
  assert.equal(layout(runs, 'csharp', wide.length), wide)
  assert.equal(layout(runs, 'csharp', wide.length - 1), original)
  assert.equal(layout(runs, 'csharp', tuple.length), original)
  assert.equal(runs[0].text, original)
})

test('the constructor opener ends its line even at desktop width', () => {
  const head = 'using var env = new RecordEpisodeStatistics<NDArray, NDArray>('
  const factory = 'Gymnasium.Make<NDArray, NDArray>("CartPole-v1"));'
  const split = head + '\n    ' + factory
  for (const text of [head + factory, split]) {
    for (const width of [head.length, 84, 112, 160]) {
      assert.equal(layout([{ text }], 'csharp', width), split)
    }
  }
  assert.equal(layout([{ text: head }], 'csharp', 42),
    'using var env\n    = new RecordEpisodeStatistics<\n        NDArray, NDArray>(')
})

test('comments move above a continued assignment with its original indentation', () => {
  const runs = [
    { text: '    using VectorStepResult<NDArray> step\n        = envs.Step(actions);   ' },
    { text: '// finished carts reset themselves', kind: 'comment' },
    { text: '\n' }
  ]
  assert.equal(layout(runs, 'csharp', 84),
    '    // finished carts reset themselves\n    using VectorStepResult<NDArray> step = envs.Step(actions);')
  assert.equal(layout([{ text: '#pragma warning disable CS0618 // legacy API' }], 'csharp', 84),
    '// legacy API\n#pragma warning disable CS0618')
})

test('literal markers stay inside strings and individual array comments stay with their items', () => {
  const runs = [
    { text: 'actions = [\n    ' },
    { text: '"# not a comment"', kind: 'string' },
    { text: ',  ' }, { text: '# steer', kind: 'comment' },
    { text: '\n    0.5,  ' }, { text: '# gas', kind: 'comment' },
    { text: '\n]' }
  ]
  assert.equal(layout(runs, 'python', 100),
    'actions = [\n    # steer\n    "# not a comment",\n    # gas\n    0.5,\n]')
  const url = [{ text: 'var address = ' }, { text: '"https://example.org"', kind: 'string' }, { text: ';' }]
  assert.equal(layout(url, 'csharp', 80), 'var address = "https://example.org";')
})

test('ordinary calls can rejoin while separate items, comments and blank lines remain separate', () => {
  const code = 'env = gym.make("CartPole-v1",\n               render_mode="rgb_array")\n\nitems = [\n    a,\n    b,\n]'
  assert.equal(layout([{ text: code }], 'python', 100), code.replace(',\n               ', ', '))
  const comment = { text: '# leave this alone,', kind: 'comment' }
  assert.equal(layout([comment, { text: '\n    step()' }], 'python', 80), comment.text + '\n    step()')
})

test('signature defaults, shell flags and XML attributes remain grouped', () => {
  const api = 'public void Run(int steps = 50, double scale = 1)'
  assert.equal(layout([{ text: api }], 'signature', 34),
    'public void Run(int steps = 50,\n    double scale = 1)')
  const command = 'dotnet add package Gym.NET.Environments --version 1.0.1'
  assert.equal(layout([{ text: command }], 'sh', 42),
    'dotnet add package Gym.NET.Environments\n    --version 1.0.1')
  const xml = '<PackageReference Include="NumSharp.Build" Version="0.81.0" />'
  assert.equal(layout([{ text: xml }], 'xml', 44),
    '<PackageReference Include="NumSharp.Build"\n    Version="0.81.0" />')
})

test('Copy keeps the wide layout after narrow reflows, without a trailing blank line', () => {
  const head = 'using var env = new RecordEpisodeStatistics<NDArray, NDArray>('
  const factory = '    Gymnasium.Make<NDArray, NDArray>("CartPole-v1"));'
  const tuple = '    (observation, double reward, bool terminated, bool truncated, info)'
  const runs = [
    { text: head + '\n' + factory + '\n\n' + tuple + '\n        = env.Step(action);  ' },
    { text: '// advance', kind: 'comment' },
    { text: '\n\n' }
  ]
  const lines = displayLines(runs, 'csharp')
  const expected = [head, factory, '', '    // advance', tuple + ' = env.Step(action);'].join('\n')
  for (const width of [34, 84, 112, 160]) {
    for (const line of lines) planBreaks(line, width, 'csharp')
    assert.equal(formatForCopy(lines, 'csharp'), expected)
  }
})

test('Copy wraps long calls at real argument boundaries and keeps Python assignments together', () => {
  const start = 'env = gym.make("HumanoidStandup-v5", include_cinert_in_observation=False,'
  const end = 'include_qfrc_actuator_in_observation=False, include_cfrc_ext_in_observation=False)'
  const python = displayLines([{ text: start + ' ' + end }], 'python')
  assert.equal(formatForCopy(python, 'python'), start + '\n    ' + end)
  const declaration = 'using Env<NDArray, NDArray> env'
  const call = '= Gymnasium.Make<NDArray, NDArray>("FrozenLake-v1", new { render_mode = "ansi" });'
  const cs = displayLines([{ text: declaration + ' ' + call }], 'csharp')
  assert.equal(formatForCopy(cs, 'csharp'), declaration + '\n    ' + call)
})

test('Copy leaves long literals, comments, and single shell commands intact', () => {
  const literal = '"' + 'a, b, c, '.repeat(20) + '"'
  const runs = [{ text: 'print(' }, { text: literal, kind: 'string' }, { text: ')' }]
  assert.equal(formatForCopy(displayLines(runs, 'python'), 'python'), 'print(' + literal + ')')
  const comment = { text: '// ' + 'some words, '.repeat(10) + 'end', kind: 'comment' }
  assert.equal(formatForCopy(displayLines([comment], 'csharp'), 'csharp'), comment.text)
  const command = 'dotnet test --filter "' + 'TestCategory!=OpenBugs&'.repeat(5) + 'Name=Reset"'
  const shell = displayLines([{ text: command + '\n' }], 'sh')
  assert.equal(formatForCopy(shell, 'sh'), command)
})

test('joining a declaration keeps the initializer aligned without moving its next statement', () => {
  const runs = [{ text: [
    '    using IEnv env',
    '        = Gymnasium.Make("HumanoidStandup-v5", new HumanoidStandupEnvV5Options {',
    '            IncludeCinertInObservation = false,',
    '        });',
    '    env.Reset();'
  ].join('\n') }]
  const expected = [
    '    using IEnv env = Gymnasium.Make("HumanoidStandup-v5", new HumanoidStandupEnvV5Options {',
    '        IncludeCinertInObservation = false,',
    '    });',
    '    env.Reset();'
  ].join('\n')
  assert.equal(formatForCopy(displayLines(runs, 'csharp'), 'csharp'), expected)
})
