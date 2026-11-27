// Runs web/app.js against a stub page with a job saved from before a reload, and a scripted
// server: argv[3] is a JSON list of replies to the status poll, each "drop" (network error),
// a number (that HTTP status with a non-JSON body), or a job state object.
// Prints what the progress line showed, the waits between polls and what was left stored.
const fs = require('fs'), path = require('path'), vm = require('vm');
const [root, script] = [process.argv[2], JSON.parse(process.argv[3])];

const noop = new Proxy(function () {}, {get: () => noop, apply: () => noop});
const elements = {}, shown = [], waits = [], listeners = {};
function element(selector) {
  const classes = new Set(selector === '#retry' ? ['hidden'] : []);
  let text = '';
  return elements[selector] ??= {
    value: '', style: {}, dataset: {}, files: [], checked: false,
    classList: {add: c => classes.add(c), remove: c => classes.delete(c), contains: c => classes.has(c),
                toggle: (c, on) => (on ? classes.add(c) : classes.delete(c))},
    get textContent() { return text; },
    set textContent(value) { text = value; if (selector === '#progressText') shown.push(value); },
    getContext: () => noop, addEventListener() {}, querySelectorAll: () => [], getBoundingClientRect: () => ({}),
  };
}
const stored = {'ballform-job:local': 'reloadedjob1'};
const sandbox = {
  document: {querySelector: element, addEventListener: (name, fn) => { listeners[name] = fn; }, hidden: false,
             createElement: () => element('created')},
  location: {search: '', origin: 'http://mac', reload() {}},
  localStorage: {getItem: k => stored[k] ?? null, setItem: (k, v) => { stored[k] = v; }, removeItem: k => { delete stored[k]; }},
  devicePixelRatio: 1, URL, URLSearchParams, console,
  addEventListener: (name, fn) => { listeners[name] = fn; },
  clearTimeout() {},
  setTimeout: (fn, ms) => { waits.push(ms); if (script.length) setImmediate(fn); return waits.length; },
  fetch: async url => {
    const reply = script.shift();
    if (reply === 'drop') throw new TypeError('Load failed');
    if (typeof reply === 'number') return {status: reply, ok: false, json: async () => { throw new SyntaxError('not JSON'); }};
    return {status: reply.http || 200, ok: !reply.http, json: async () => reply};
  },
};
sandbox.window = sandbox;
vm.runInNewContext(fs.readFileSync(path.join(root, 'web', 'app.js'), 'utf8'), sandbox);
process.once('beforeExit', () => console.log(JSON.stringify({  // once the scripted replies are used up
  shown, waits, stored, retryHidden: elements['#retry'].classList.contains('hidden'),
  error: elements['#progressText'].classList.contains('error'),
  listeners: Object.keys(listeners).sort(),
})));
