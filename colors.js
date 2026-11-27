(function () {
  var table = document.getElementById('colorsTable');
  if (!table) return;

  var tbody = table.tBodies[0];
  var rows = Array.prototype.slice.call(tbody.rows);
  var headers = Array.prototype.slice.call(table.querySelectorAll('th.sortable'));
  var searchInput = document.getElementById('searchInput');
  var rarityFilter = document.getElementById('rarityFilter');
  var resultCount = document.getElementById('resultCount');

  // Explicit roles keep the table readable by screen readers when rows switch to a grid layout.
  table.setAttribute('role', 'table');
  Array.prototype.forEach.call(table.querySelectorAll('thead, tbody'), function (el) { el.setAttribute('role', 'rowgroup'); });
  Array.prototype.forEach.call(table.rows, function (el) { el.setAttribute('role', 'row'); });
  Array.prototype.forEach.call(table.querySelectorAll('th'), function (el) { el.setAttribute('role', 'columnheader'); });
  Array.prototype.forEach.call(table.querySelectorAll('td'), function (el) { el.setAttribute('role', 'cell'); });

  // Each row's data-photo attribute names the cropped image stem in ballimages/cropped/.
  rows.forEach(function (row) {
    var stem = row.getAttribute('data-photo');
    if (!stem) return;
    var name = row.cells[2].textContent.trim();
    var link = document.createElement('a');
    link.href = 'ballimages/cropped/' + stem + '.webp';
    link.className = 'ball-photo-link';
    var img = document.createElement('img');
    img.src = 'ballimages/cropped/' + stem + '-thumb.webp';
    img.alt = name + ' Ping golf ball';
    img.width = 40;
    img.height = 40;
    img.loading = 'lazy';
    img.className = 'ball-thumb';
    link.appendChild(img);
    link.addEventListener('click', function (e) {
      if (!window.PingLightbox) return;
      e.preventDefault();
      window.PingLightbox.show(link.href, img.alt, link);
    });
    row.cells[1].appendChild(link);
  });

  function updateCount(visible) {
    resultCount.textContent = 'Showing ' + visible + ' of ' + rows.length + ' color combinations';
  }

  // Every search word must appear in the description or start the catalog number.
  function filterTable() {
    var term = searchInput.value.toLowerCase().replace(/#/g, ' ').trim();
    var tokens = term ? term.split(/\s+/) : [];
    var rarity = rarityFilter.value;
    var visible = 0;

    rows.forEach(function (row) {
      var show = !rarity || row.getAttribute('data-rarity') === rarity;
      if (show && tokens.length) {
        var catalog = row.cells[0].textContent.trim().toLowerCase();
        var desc = row.cells[2].textContent.toLowerCase();
        show = tokens.every(function (t) {
          return desc.indexOf(t) !== -1 || catalog.indexOf(t) === 0;
        });
      }
      row.style.display = show ? '' : 'none';
      if (show) visible++;
    });

    updateCount(visible);
  }

  var currentSort = { col: -1, asc: true };

  function parseCatalog(text) {
    var match = text.match(/^(\d+)([A-Za-z]*)$/);
    if (!match) return [9999, text];
    return [parseInt(match[1], 10), match[2]];
  }

  function parseValue(text) {
    var cleaned = text.replace(/[$,+]/g, '');
    var match = cleaned.match(/(\d+)/);
    return match ? parseInt(match[1], 10) : 0;
  }

  function getSortValue(row, col, type) {
    if (type === 'rarity') return parseInt(row.getAttribute('data-rarity'), 10) || 0;
    var text = row.cells[col].textContent.trim();
    if (type === 'catalog') return parseCatalog(text);
    if (type === 'value') return parseValue(text);
    return text.toLowerCase();
  }

  function sortTable(col, type) {
    if (currentSort.col === col) {
      currentSort.asc = !currentSort.asc;
    } else {
      currentSort.col = col;
      currentSort.asc = true;
    }

    headers.forEach(function (th) {
      var arrow = th.querySelector('.sort-arrow');
      if (parseInt(th.getAttribute('data-col'), 10) === col) {
        arrow.textContent = currentSort.asc ? '▲' : '▼';
        th.setAttribute('aria-sort', currentSort.asc ? 'ascending' : 'descending');
      } else {
        arrow.textContent = '';
        th.removeAttribute('aria-sort');
      }
    });

    var dir = currentSort.asc ? 1 : -1;
    var sorted = rows.slice().sort(function (a, b) {
      var va = getSortValue(a, col, type);
      var vb = getSortValue(b, col, type);
      if (type === 'catalog') {
        if (va[0] !== vb[0]) return (va[0] - vb[0]) * dir;
        return va[1] < vb[1] ? -dir : va[1] > vb[1] ? dir : 0;
      }
      if (type === 'text') {
        return va < vb ? -dir : va > vb ? dir : 0;
      }
      return (va - vb) * dir;
    });

    sorted.forEach(function (row) { tbody.appendChild(row); });
    filterTable();
  }

  headers.forEach(function (th) {
    th.querySelector('.sort-btn').addEventListener('click', function () {
      sortTable(parseInt(th.getAttribute('data-col'), 10), th.getAttribute('data-type'));
    });
  });

  searchInput.addEventListener('input', filterTable);
  rarityFilter.addEventListener('change', filterTable);
  updateCount(rows.length);
})();
