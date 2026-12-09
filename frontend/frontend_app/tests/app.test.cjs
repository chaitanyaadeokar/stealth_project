const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const ts = require('typescript');

// Render the real TSX screens without a server or microphone permission prompt.
function render(pathname, search = '') {
  const sandbox = { window: { location: { pathname, search } }, URLSearchParams };
  function load(file) {
    const module = { exports: {} };
    const code = ts.transpileModule(fs.readFileSync(file, 'utf8'), { compilerOptions: {
      module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX,
    } }).outputText;
    vm.runInNewContext(code, {
      ...sandbox, module, exports: module.exports,
      require(name) {
        if (name.endsWith('.css') || name.includes('/controllers/')) return {};
        if (name.startsWith('.')) {
          const resolved = path.resolve(path.dirname(file), name);
          return load(fs.existsSync(resolved) ? resolved : ['.tsx', '.ts', '.js'].map(extension => resolved + extension).find(file => fs.existsSync(file)));
        }
        return require(name);
      },
    });
    return module.exports;
  }
  return renderToStaticMarkup(React.createElement(load(path.join(__dirname, '../src/App.tsx')).default));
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


test('studio guide is optional and collapsed on every screen', () => {
  for (const [pathname, search] of [['/', ''], ['/mic/1', ''], ['/mic/2', ''], ['/live', ''], ['/live', '?view=memory']]) {
    const html = render(pathname, search);
    assert.match(html, /aria-label="Open studio guide"/);
    assert.match(html, /aria-expanded="false"/);
    assert.match(html, /studio-guide-avatar/);
    assert.equal(html.includes('id="studio-guide-panel"'), false);
  }
});


test('AI panelist has its own cinematic view without the mascot or microphone controls', () => {
  const html = render('/live', '?view=panelist');
  assert.match(html, /panelist-layout/);
  assert.match(html, /Virtual AI panelist/);
  assert.match(html, /Previous perspectives/);
  assert.match(html, /Listening/);
  assert.equal(html.includes('studio-mascot'), false);
  assert.equal(html.includes('id="start"'), false);
});


test('dashboard introduces the shared host before speaker choices and keeps every destination accessible', () => {
  const html = render('/');
  assert.ok(html.indexOf('welcome-host') < html.indexOf('id="speaker-choices"'));
  assert.match(html, /Join as Speaker 1/);
  assert.match(html, /Join as Speaker 2/);
  assert.match(html, /href="\/live\?view=panelist"/);
  assert.match(html, /href="\/live\?view=memory"/);
  assert.match(html, /Meet Ari/);
  assert.equal(html.includes('Pip'), false);
});

test('navigation from a microphone opens companion views without replacing the recording page', () => {
  const html = render('/mic/1');
  for (const route of ['/live', '/live?view=panelist', '/live?view=memory']) {
    assert.ok(html.includes(`href="${route}" target="_blank" rel="noopener"`), route);
  }
});


test('dashboard uses the two-speaker scene while the AI panelist retains its existing avatar', () => {
  const dashboard = render('/');
  assert.match(dashboard, /dashboard-scene/);
  assert.match(dashboard, /podcast-welcome-poses.png/);
  assert.doesNotMatch(dashboard, /Pause illustration|Resume illustration|Two voices\.|A shared perspective\./);
  const panelist = render('/live', '?view=panelist');
  assert.match(panelist, /reference-host-poses.png/);
  assert.equal(panelist.includes('dashboard-scene'), false);
});
