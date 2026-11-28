const fs = require('node:fs');
const path = require('node:path');
module.exports = function source(name) {
  return fs.readFileSync(path.join(__dirname, '../frontend/frontend_app/src/controllers', name + '.js'), 'utf8')
    .replace(/^import .*;\r?\n/gm, '')
    .replace(/^export \{.*\};?\r?$/gm, '')
    .replace(/^export function /gm, 'function ');
};
