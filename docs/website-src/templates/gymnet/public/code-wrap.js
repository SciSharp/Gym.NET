// Presentation only. DocFX keeps the original source for its Copy
// button. The visible sample can move comments and reflow with the article.

/**
 * A run from highlight.js. The innermost style paints the text, while an
 * enclosing comment or literal protects punctuation inside nested spans.
 * @typedef {{text: string, css?: string, kind?: 'comment'|'string'}} Run
 */

/**
 * One display line before measuring the available width. A style reference
 * per source character lets us slice at arbitrary token boundaries without
 * parsing highlighted HTML or interpreting a sample as markup.
 * @typedef {{text: string, styles: Run[]}} Line
 */

/**
 * A visual newline replaces text in [end, start), normally a separating
 * space. It never removes characters from the underlying code.
 * @typedef {{end: number, start: number, indent: number}} Cut
 */

/**
 * Recover statements from the hanging indents used in the manuals. Only
 * join an assignment or an argument list, never neighboring list items,
 * blank lines, blocks, multiline strings or lines after a comment. Keep
 * authored breaks after constructor openers, even on a wide desktop.
 *
 * @param {Run[]} runs Highlighted text in document order, including newlines.
 * @param {string} language DocFX language or "signature" for API declarations.
 * @returns {Line[]} Display lines with comments directly above the lines
 *   they describe. Other languages retain their original physical lines.
 */
export function displayLines(runs, language) {
  const lines = [{ text: '', styles: [] }]
  for (const run of runs) {
    const parts = run.text.split('\n')
    for (const [index, text] of parts.entries()) {
      if (index) lines.push({ text: '', styles: [] })
      const line = lines.at(-1)
      line.text += text
      for (let i = 0; i < text.length; i++) line.styles.push(run)
    }
  }

  const marker = language === 'csharp' ? '//' : language === 'python' ? '#' : ''
  if (!marker) return lines
  const statements = []
  for (const line of lines) {
    const previous = statements.at(-1)
    const first = line.text.search(/\S/)
    const prefix = previous?.text ?? ''
    const hanging = first > 0 && prefix.trim() && first > prefix.search(/\S/)
    const openCall = prefix.endsWith('(') && !/\bnew [\w.]+(?:<[^()]+>)?\($/.test(prefix)
    if (hanging && !previous.styles.at(-1)?.kind && line.styles[first]?.kind !== 'comment' &&
        (line.text.startsWith('= ', first) || openCall || prefix.endsWith(','))) {
      if (!openCall) {
        previous.text += ' '
        previous.styles.push({ text: ' ' })
      }
      previous.text += line.text.slice(first)
      previous.styles.push(...line.styles.slice(first))
    } else {
      statements.push(line)
    }
  }

  // A comment on a continued "= env.Step(...)" belongs above the whole
  // assignment. Use the highlighter's comment tokens so "//" and "#" inside
  // a URL, an interpolated string or a Python docstring remain literal.
  const result = []
  for (const statement of statements) {
    const { text, styles } = statement
    const first = text.search(/\S/)
    let comment = styles.findIndex(style => style.kind === 'comment')
    // The C# grammar highlights the whole pragma as metadata. Restrict
    // this exception to warning codes, which cannot contain string literals.
    if (comment < 0 && language === 'csharp' && /^\s*#pragma\s+warning\s+(disable|restore)\b[\w, ]*\/\//.test(text)) {
      comment = text.indexOf('//')
      styles.fill({ text: text.slice(comment), kind: 'comment', css: 'hljs-comment' }, comment)
    }
    if (comment > first && text.startsWith(marker, comment)) {
      result.push({
        text: text.slice(0, first) + text.slice(comment),
        styles: styles.slice(0, first).concat(styles.slice(comment))
      })
      statement.text = text.slice(0, comment).trimEnd()
      statement.styles.length = statement.text.length
    }

    // Also separate a wrapper from its nested factory when both were
    // written on one line. The opening parenthesis stays with its type.
    const head = language === 'csharp' && statement.text.match(
      /^ *(?:[\w. ,<>?]+ = )?new [\w.]+(?:<[^()]+>)?\((?=(?:new )?[\w.]+(?:<[^()]+>)?\()/
    )
    if (head && !styles[first].kind) {
      const at = head[0].length
      const pad = ' '.repeat(first + 4)
      result.push({ text: text.slice(0, at), styles: styles.slice(0, at) })
      result.push({
        text: pad + statement.text.slice(at),
        styles: Array(pad.length).fill({ text: pad }).concat(styles.slice(at))
      })
    } else {
      result.push(statement)
    }
  }
  return result
}

/**
 * Rank safe places to wrap the code examples. Lower costs favor a whole
 * tuple before '=', then argument boundaries over splitting generic types.
 * Treat a signature's default parameter values as part of the parameter.
 * In long strings and prose, allow a visual break at a word boundary as
 * a last resort. No source character or escape sequence is rewritten.
 *
 * @param {Line} line One display line with highlight metadata.
 * @param {string} language DocFX language or "signature".
 * @returns {Array<{end: number, start: number, cost: number}>} Ordered gaps
 *   with penalties for breaking there, excluding the start and end of line.
 */
function breakpoints({ text, styles }, language) {
  const points = []
  const shell = language === 'sh' || language === 'bash'
  let depth = 0
  let generic = 0
  for (let start = 0; start < text.length; start++) {
    const ch = text[start]
    if (ch === ' ') continue
    let end = start
    while (end && text[end - 1] === ' ') end--
    const prev = text[end - 1]
    const space = end < start
    const kind = styles[start].kind
    if (!kind && !shell && language !== 'xml') {
      if ('([{'.includes(ch)) depth++
      if (')]}'.includes(ch)) depth = Math.max(0, depth - 1)
      if (ch === '<' && !space && language !== 'python') generic++
      if (ch === '>') generic = Math.max(0, generic - 1)
    }
    if (!end) continue

    let cost
    if (kind === 'comment') {
      if (space) cost = 6
      else if (ch === '<' || ch === '.' || prev === '(') cost = 32
    } else if (kind === 'string' && styles[start - 1]?.kind === 'string') {
      if (space || prev === '/' || ch === '&' || ch === '~' || ch === '.') cost = 70
    } else if (shell || language === 'xml') {
      if (space) cost = ch === '-' || language === 'xml' ? 4 : 20
      else if (prev === '/' || prev === ';' || ch === '<') cost = 38
    } else if (space && ch === '=' && text[start + 1] === ' ') {
      cost = depth || language === 'signature' ? 35 : 0
    } else if (prev === ',') {
      // A comma inside generic type arguments is a last resort. Moving
      // the whole type list after '<' keeps pairs like NDArray, NDArray together.
      cost = generic ? 64 : 6 + depth
    } else if (prev === '(' || prev === '[' || prev === '{') {
      cost = 10 + depth
    } else if (space && /^(?:&&|\|\||=>|[?:+*/-] |and |or )/.test(text.slice(start))) {
      cost = 12
    } else if (ch === '.' && !/\d/.test(prev) && !/\d/.test(text[start + 1])) {
      cost = 26
    } else if (prev === '<' && generic) {
      cost = 32
    } else if (prev === '=' && !space && ch !== '=' && ch !== '>') {
      cost = 34
    } else if (prev === '_' && language === 'python') {
      cost = 85
    } else if (space && !';),]}'.includes(ch)) {
      cost = 44
    }
    if (cost !== undefined) points.push({ start, end, cost })
  }
  return points
}

/**
 * Plan the whole line from right to left so a cheap early split cannot
 * strand a trailing operator. A fitting line needs no changes. Prefer an
 * intact token with the CSS overflow fallback to editing its contents.
 *
 * @param {Line} line A single statement or comment with its indentation.
 * @param {number} columns Positive number of usable monospace cells.
 * @param {string} language DocFX language or "signature".
 * @returns {Cut[]} Ordered soft breaks, independent of the clipboard source.
 */
export function planBreaks(line, columns, language) {
  const { text } = line
  const first = text.search(/\S/)
  if (first < 0 || text.length <= columns) return []
  const marker = text.slice(first).match(/^(?:\/{2,3}|#) /)
  const indent = first + (marker ? marker[0].length : 4)
  // If even the constructor head is too wide, nest the generic arguments
  // beneath the assignment. Keep both type arguments on the same line.
  const assignment = text.indexOf(' = new ')
  if (language === 'csharp' && text.endsWith('(') && assignment > 0 && assignment <= columns) {
    const equals = { end: assignment, start: assignment + 1, indent }
    if (indent + text.length - equals.start <= columns) return [equals]
    const types = text.indexOf('<', assignment) + 1
    if (types && indent + types - equals.start <= columns && indent + 4 + text.length - types <= columns) {
      return [equals, { end: types, start: types, indent: indent + 4 }]
    }
  }

  const points = [{ start: 0 }, ...breakpoints(line, language), { end: text.length, cost: 0 }]
  const last = points.length - 1
  const score = new Array(points.length).fill(Infinity)
  const next = []
  score[last] = 0
  for (let i = last - 1; i >= 0; i--) {
    for (let j = i + 1; j <= last; j++) {
      const width = points[j].end - points[i].start + (i ? indent : 0)
      const overflow = Math.max(0, width - columns)
      const slack = Math.max(0, columns - width) / columns
      const cost = score[j] + overflow * 1000 + (j === last ? 0 : 15 + points[j].cost + 5 * slack ** 2)
      if (cost < score[i]) {
        score[i] = cost
        next[i] = j
      }
      // Later candidates cannot fit either. Keep the first overlong token
      // as a possible fallback without searching a whole generated signature.
      if (overflow) break
    }
  }
  const cuts = []
  for (let i = next[0]; i < last; i = next[i]) {
    const { start, end } = points[i]
    cuts.push({ start, end, indent })
  }
  return cuts
}

/**
 * Capture highlight.js spans once. The highlighter nests XML documentation
 * and interpolations, so use the ancestor to recognize comments and strings.
 *
 * @param {HTMLElement} code A highlighted DocFX code element.
 * @returns {Run[]} Styled text, without the surrounding pre or Copy button.
 */
function highlightedRuns(code) {
  const runs = []
  const walker = document.createTreeWalker(code, NodeFilter.SHOW_TEXT)
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const span = node.parentElement
    const kind = span.closest('.hljs-comment') ? 'comment' : span.closest('.hljs-string') ? 'string' : undefined
    runs.push({ text: node.data, css: span === code ? '' : span.className, kind })
  }
  return runs
}

/**
 * Paint a visible sample. CSS draws soft newlines and hanging indents so
 * selecting text does not introduce invalid statement breaks in Python or
 * shell commands. Always insert sample content as text, including '<' and '&'.
 *
 * @param {HTMLElement} code Visible copy of the highlighted code element.
 * @param {Line[]} lines Cached display lines, never mutated on resize.
 * @param {string} language DocFX language or "signature".
 * @param {number} columns Available content width in monospace cells.
 * @returns {void}
 */
function renderLines(code, lines, language, columns) {
  const content = document.createDocumentFragment()
  let continuation = 0
  for (const [index, line] of lines.entries()) {
    if (index) content.append('\n')
    // A factory already has one source indent. When its constructor moved
    // down to an '= new' line, add one more level visually, even after a resize.
    const extra = continuation
    if (extra) {
      const pad = document.createElement('span')
      pad.style.marginInlineStart = extra + 'ch'
      content.append(pad)
    }
    const cuts = planBreaks(line, Math.max(1, columns - extra), language)
    continuation = line.text.endsWith('(') && cuts.some(cut => line.text.startsWith('= new ', cut.start)) ? 4 : 0
    let pos = 0
    for (const cut of [...cuts, { end: line.text.length }]) {
      while (pos < cut.end) {
        const start = pos
        const css = line.styles[pos++].css
        while (pos < cut.end && line.styles[pos].css === css) pos++
        const text = line.text.slice(start, pos)
        if (css) {
          const token = document.createElement('span')
          token.className = css
          token.textContent = text
          content.append(token)
        } else {
          content.append(text)
        }
      }
      if (cut.indent !== undefined) {
        const gap = document.createElement('span')
        gap.className = 'gn-code-break'
        gap.dataset.indent = ' '.repeat(cut.indent + extra)
        gap.textContent = line.text.slice(cut.end, cut.start)
        content.append(gap)
        pos = cut.start
      }
    }
  }
  code.replaceChildren(content)
}

/**
 * Measure in the actual code font. A long sample averages fractional glyph
 * widths at non-integer browser zoom. The absolute probe never affects layout.
 *
 * @param {HTMLElement} code Visible sample whose font is being measured.
 * @returns {number} CSS pixels per column.
 */
function cellWidth(code) {
  const probe = document.createElement('span')
  probe.style.cssText = 'position:absolute;visibility:hidden;white-space:pre;width:max-content'
  probe.textContent = '0'.repeat(100)
  code.append(probe)
  const width = probe.getBoundingClientRect().width / 100
  probe.remove()
  return width
}

/**
 * Install through DocFX's configureHljs hook. DocFX 2.78 attaches Copy before
 * highlighting and reads innerText from that exact element. When comments or
 * line joins change text, keep the original hidden in the same pre. DocFX
 * uses its parent again to redraw the button after a successful copy. The page
 * owns one observer for all samples, including initially hidden language tabs.
 * Leave diagrams, explicit line highlights and unknown formats to DocFX.
 *
 * @param {object} hljs The highlight.js instance supplied by the modern template.
 * @returns {void}
 */
export function configureCodeWrapping(hljs) {
  if (!window.ResizeObserver) return
  const samples = new WeakMap()
  const observer = new ResizeObserver(entries => {
    // Batch reads before writes. Height changes caused by wrapping report
    // the same width and must not trigger another layout pass.
    const cells = new Map()
    const changes = []
    for (const { target, contentRect } of entries) {
      const sample = samples.get(target)
      if (!contentRect.width || contentRect.width === sample.width) continue
      const style = getComputedStyle(target)
      const font = style.fontSize + ' ' + style.fontFamily
      if (!cells.has(font)) cells.set(font, cellWidth(target))
      const size = cells.get(font)
      if (!size) continue
      sample.width = contentRect.width
      const columns = Math.max(1, Math.floor((sample.width + 0.02) / size))
      if (columns === sample.columns) continue
      sample.columns = columns
      changes.push({ target, sample, fontSize: style.fontSize })
    }
    for (const { target, sample, fontSize } of changes) {
      target.style.setProperty('--gn-code-size', fontSize)
      renderLines(target, sample.lines, sample.language, sample.columns)
    }
  })

  hljs.addPlugin({
    'after:highlightElement': ({ el }) => {
      if (!el.matches('article pre > code:not([highlight-lines])')) return
      const tag = el.className.match(/\blang-([\w-]+)/)?.[1]
      // Some release notes put dotnet commands in an unlabelled fence.
      const language = el.closest('.codewrapper') ? 'signature' :
        tag ?? (el.textContent.startsWith('dotnet ') ? 'sh' : '')
      if (!['csharp', 'python', 'bash', 'sh', 'xml', 'signature'].includes(language)) return
      const lines = displayLines(highlightedRuns(el), language)
      let view = el
      const original = el.textContent
      if (lines.map(line => line.text).join('\n') !== original) {
        view = el.cloneNode(true)
        el.before(view)
        // Hidden innerText returns the unmodified source. Drop redundant
        // highlighting and any copied id from the now-inert original.
        el.hidden = true
        el.removeAttribute('id')
        el.removeAttribute('class')
        el.textContent = original
      }
      view.classList.add('gn-wrapped-code')
      samples.set(view, { lines, language })
      observer.observe(view)
    }
  })
}
