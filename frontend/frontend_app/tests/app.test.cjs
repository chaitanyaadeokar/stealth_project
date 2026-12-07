const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const ts = require('typescript');

// Render the real TSX screens without a server or microphone permission prompt.
const source = fs.readFileSync(path.join(__dirname, '../src/App.tsx'), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: {
  module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX,
} }).outputText;
function render(pathname, search = '') {
  const module = { exports: {} };
  vm.runInNewContext(compiled, {
    module, exports: module.exports,
    window: { location: { pathname, search } },
    URLSearchParams,
    require(name) {
      if (name.endsWith('.css') || name.includes('/controllers/')) return {};
      return require(name);
    },
  });
  return renderToStaticMarkup(React.createElement(module.exports.default));
}

test('selection preserves styling hooks and the two microphone links', () => {
  const html = render('/');
  assert.match(html, /class="shell"/);
  assert.match(html, /class="hero"/);
  assert.match(html, /class="mic-grid"/);
  assert.match(html, /href="\/mic\/1"/);
  assert.match(html, /href="\/mic\/2"/);
  assert.match(html, /Choose your microphone/);
});

for (const id of [1, 2]) {
  test(`microphone ${id} keeps controls, transcript, comments and new-tab live link`, () => {
    const html = render(`/mic/${id}`);
    assert.match(html, new RegExp(`<h1>Microphone ${id}</h1>`));
    for (const control of ['connection', 'start', 'stop', 'mute', 'mode', 'ptt', 'device', 'level', 'error', 'transcript', 'reasoning']) {
      assert.ok(html.includes(`id="${control}"`), control);
    }
    assert.match(html, /href="\/live" target="_blank" rel="noopener"/);
    assert.match(html, /class="panels"/);
    assert.match(html, /AI Comments/);
  });
}

test('combined live page links to system memory in a new browser tab', () => {
  const html = render('/live');
  assert.match(html, /id="conversation"/);
  assert.match(html, /earliest first/);
  assert.match(html, /href="\/live\?view=memory" target="_blank" rel="noopener"/);
  assert.doesNotMatch(html, /id="memory-refresh"/);
});

test('system memory page renders both memory inspectors', () => {
  const html = render('/live', '?view=memory');
  for (const id of ['memory-refresh', 'memory-turns', 'memory-state', 'memory-long-records']) {
    assert.ok(html.includes(`id="${id}"`), id);
  }
  assert.doesNotMatch(html, /id="conversation"/);
  assert.match(html, /Short-term memory/);
  assert.match(html, /Long-term memory/);
});

test('unknown frontend paths show a recovery link', () => {
  assert.match(render('/missing'), /Page not found/);
});
