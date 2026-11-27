"""
Set data-photo attributes in colors.html from the cropped ball images.

Scans ballimages/cropped/ for thumbnails named like:
    aqua-red-49E-thumb.webp      ->  catalog '49E',  stem 'aqua-red-49E'
    black-green-57-thumb.webp    ->  catalog '57',   stem 'black-green-57'

The catalog number is the last hyphen-separated segment of the stem
(digits plus an optional letter). The matching table row gets
data-photo="<stem>" on its <tr>. Stems with no trailing catalog number
(white-transparent) are listed as skipped; set those rows by hand.

Usage:
    python update_photomap.py          # dry run (show what would change)
    python update_photomap.py --apply  # write colors.html
"""

import re
import sys
from pathlib import Path

CROPPED = Path("ballimages/cropped")
COLORS_HTML = Path("colors.html")
THUMB_SUFFIX = "-thumb.webp"
ROW_RE = re.compile(r'(<tr data-rarity="\d+")((?: data-photo="[^"]*")?)(><td>)([^<]+)(</td>)')


def extract_catalog(stem):
    parts = stem.split("-")
    if len(parts) < 2:
        return None
    m = re.match(r'^(\d+[a-zA-Z]?)$', parts[-1])
    return m.group(1).upper() if m else None


def main():
    apply_changes = "--apply" in sys.argv

    with open(COLORS_HTML, encoding="utf-8", newline="") as fh:
        html = fh.read()

    found = {}
    skipped = []
    for f in sorted(CROPPED.glob("*" + THUMB_SUFFIX)):
        stem = f.name[:-len(THUMB_SUFFIX)]
        cat = extract_catalog(stem)
        if cat is None:
            skipped.append(stem)
            continue
        found[cat] = stem

    rows = {m.group(4): m for m in ROW_RE.finditer(html)}
    added, updated, no_row = [], [], []
    for cat, stem in found.items():
        m = rows.get(cat)
        if m is None:
            no_row.append((cat, stem))
            continue
        existing = re.search(r'data-photo="([^"]*)"', m.group(2))
        if existing is None:
            added.append((cat, stem))
        elif existing.group(1) != stem:
            updated.append((cat, existing.group(1), stem))

    def replace(m):
        stem = found.get(m.group(4))
        if stem is None:
            return m.group(0)
        return '%s data-photo="%s"%s%s%s' % (m.group(1), stem, m.group(3), m.group(4), m.group(5))

    if added:
        print("Rows to get a photo:")
        for cat, stem in added:
            print("  %s -> %s" % (cat, stem))
    if updated:
        print("\nRows to change photo:")
        for cat, old, new in updated:
            print("  %s: %s -> %s" % (cat, old, new))
    if no_row:
        print("\nImages with no matching table row:")
        for cat, stem in no_row:
            print("  %s (%s)" % (cat, stem))
    if skipped:
        print("\nStems without a catalog number (set by hand):")
        for s in skipped:
            print("  " + s)
    if not added and not updated:
        print("\nNo changes needed.")
        return

    if not apply_changes:
        print("\nDry run. Use --apply to write changes.")
        return

    new_html = ROW_RE.sub(replace, html)
    with open(COLORS_HTML, "w", encoding="utf-8", newline="") as fh:
        fh.write(new_html)
    print("\nUpdated colors.html: %d added, %d changed." % (len(added), len(updated)))


if __name__ == "__main__":
    main()
