# Real receipt fixtures

Drop actual receipt files here — `.jpg`, `.jpeg`, `.png`, `.heic`, `.pdf`.

**Everything in this directory except this file is gitignored.** These are real
purchase records; they stay on your machine.

Synthetic receipts hide the things that make extraction hard, so the extraction
test harness (Phase 2) runs against whatever is in here. A useful set covers:

- a long grocery receipt (many line items, several pages or photos)
- a weighed item (`1.47 lb @ $2.99/lb`)
- a line-level discount or coupon
- a restaurant bill with tax and tip
- abbreviated item names (`ORG HASS AVO`, `WHL MLK 1G`)
- a multi-item single line (`2 @ 3.49`)
- a faded or angled photo of a printed receipt

For each fixture you can optionally add `<filename>.expected.json` with the
fields you know are correct; the harness scores extraction against those and
ignores files without one.
