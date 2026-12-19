# Controlling Symmetry Drift

A standalone ICLR 2027 project page. Open `index.html` directly, or serve this folder from any static host. There is no build step or runtime dependency.

## Before publishing

- Set `data-paper-url=""` on the `<body>` in `index.html` to the public paper URL. The paper links appear automatically when the value is a valid HTTP(S) URL. The double-blind PDF is not bundled.
- Add the confirmed author list and affiliations when available. The visible credit currently identifies the project contact and the affiliation on [saura.bh](https://saura.bh/).
- Once the final URL and authors are confirmed, add the canonical URL, public social preview, and complete citation metadata. Do not use the project contact as a substitute for the author list.
- Publish the full folder so the stylesheet, script, and illustration resolve via relative paths. No public deployment has been configured.

The results at a glance and evidence section use Tables 1, 2, and 5 and Section 6.2 from the supplied paper. The checkpoint plot uses the estimates and 95% confidence intervals reported in Table 1, not intervals inferred from the rounded accuracies. The interactive figure is a single-unit ReLU example, not experimental data; its reset returns to the starting weights, rather than simulating a training run. The original footer illustration uses the ivory-and-blue engraving direction of [Aboard's footer, shared by Yasir](https://x.com/yasirahmadnoori/status/2129821071452917964/photo/16).
