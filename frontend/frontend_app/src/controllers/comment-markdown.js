function appendCommentInline(element, text, links = true) {
  const tokens = /\*\*([^*\n]+)\*\*|\[([^\]\n]+)\]\((?:<(https?:\/\/[^\s<>]+)>|(https?:\/\/[^\s<>()]+))\)/gi;
  let offset = 0;
  for (const match of text.matchAll(tokens)) {
    if (!links && !match[1]) continue;
    element.append(text.slice(offset, match.index));
    const inline = document.createElement(match[1] ? 'strong' : 'a');
    inline.textContent = match[1] || match[2];
    const url = match[3] || match[4];
    if (url) {
      inline.href = url;
      inline.target = '_blank';
      inline.rel = 'noopener noreferrer';
    }
    element.append(inline);
    offset = match.index + match[0].length;
  }
  if (offset) element.append(text.slice(offset));
  else element.textContent = text;
}

function renderCommentMarkdown(text, links = true) {
  const body = document.createElement('div');
  body.className = 'ai-comment-body';
  let paragraph = [];
  let list;
  let listType;
  function flushParagraph() {
    if (!paragraph.length) return;
    const block = document.createElement('p');
    appendCommentInline(block, paragraph.join(' '), links);
    body.append(block);
    paragraph = [];
  }
  const lines = text.split(/\r?\n/);
  const cells = line => line.trim().replace(/^\||(?<!\\)\|$/g, '')
    .split(/(?<!\\)\|/).map(cell => cell.trim().replaceAll('\\|', '|'));
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index];
    const separator = lines[index + 1];
    if (line.includes('|') && separator?.includes('|')) {
      const headings = cells(line);
      const rules = cells(separator);
      if (headings.length === rules.length && rules.every(rule => /^:?-{3,}:?$/.test(rule))) {
        flushParagraph();
        list = undefined;
        const table = document.createElement('table');
        const header = document.createElement('thead');
        const rows = document.createElement('tbody');
        const appendRow = (section, values, tag) => {
          const row = document.createElement('tr');
          headings.forEach((_, column) => {
            const cell = document.createElement(tag);
            if (tag === 'th') cell.scope = 'col';
            appendCommentInline(cell, values[column] || '', links);
            row.append(cell);
          });
          section.append(row);
        };
        appendRow(header, headings, 'th');
        index++;
        while (lines[index + 1]?.includes('|') && cells(lines[index + 1]).length === headings.length) {
          appendRow(rows, cells(lines[++index]), 'td');
        }
        table.append(header, rows);
        const wrapper = document.createElement('div');
        wrapper.className = 'comment-table';
        wrapper.append(table);
        body.append(wrapper);
        continue;
      }
    }
    const heading = /^(#{1,6})\s+(.+)$/.exec(line.trim());
    const item = /^([-*+]|\d+[.)])\s+(.+)$/.exec(line.trim());
    if (item) {
      flushParagraph();
      const type = /^\d/.test(item[1]) ? 'ol' : 'ul';
      if (!list || type !== listType) {
        list = document.createElement(type);
        listType = type;
        body.append(list);
      }
      const child = document.createElement('li');
      appendCommentInline(child, item[2], links);
      list.append(child);
      continue;
    }
    list = undefined;
    if (heading || !line.trim()) {
      flushParagraph();
      if (heading) {
        const block = document.createElement(`h${Math.min(heading[1].length + 3, 6)}`);
        appendCommentInline(block, heading[2], links);
        body.append(block);
      }
    } else {
      paragraph.push(line.trim());
    }
  }
  flushParagraph();
  return body;
}

export { renderCommentMarkdown };
