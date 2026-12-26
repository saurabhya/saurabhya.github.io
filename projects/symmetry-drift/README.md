# Controlling Symmetry Drift

A standalone ICLR 2027 project page. Open `index.html` directly, or serve this folder from any static host. There is no build step or runtime dependency.

## Before publishing

- Set `data-paper-url=""` on the `<body>` in `index.html` to the public paper URL. The paper links appear automatically when the value is a valid HTTP(S) URL. The double-blind PDF is not bundled.
- Confirm the full author list and affiliations before publishing. The author shown links to [saura.bh](https://saura.bh/).
- Once the final URL and authors are confirmed, add the canonical URL, public social preview, and complete citation metadata.
- Publish the full folder so the stylesheet, script, and illustration resolve via relative paths. No public deployment has been configured.

The network sketches are illustrative, not experimental data. The first uses a small fixed positive perturbation, the second sweeps function-preserving ReLU rescalings, and the third compares one unclipped half-step toward the initial charge and its effect on the response to a perturbation. None simulates training. Reduced-motion mode leaves the step controls, manual orbit slider, and static damping comparison available without animated playback.

The results at a glance and evidence section use Tables 1, 2, and 5 and Section 6.2 from the supplied paper. The checkpoint plot uses the estimates and 95% confidence intervals reported in Table 1, not intervals inferred from the rounded accuracies. The original footer illustration uses the ivory-and-blue engraving direction of [Aboard's footer, shared by Yasir](https://x.com/yasirahmadnoori/status/2129821071452917964/photo/16). The title area reuses a faint crop of that illustration.
