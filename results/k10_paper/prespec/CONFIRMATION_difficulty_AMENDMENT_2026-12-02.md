# Amendment to CONFIRMATION_difficulty_2026-12-02.md (written 2026-12-02, before any difficulty data was read)

Owner decision (2026-12-02): every attention analysis is dropped from the project. For the difficulty confirmation:

- The predictor set is B1, B2, H1, H2 and B1+H / B2+H. The attention probe A2 and the attention blocks are not reported.
- Comparisons in scope: #1 B1 → H1 and #2 B2 → H2 (primary), #5 B1 → B1+H and #6 B2 → B2+H (secondary). #3 B2 → A2,
  #4 H2 → A2, #7 B2 → B2+A and #8 B2+H → B2+H+A are removed.
- Secondary check S4 (attention probe beyond the hidden-state probe) is removed. No primary claim (P1–P12) used A2, so the
  primary family and its Holm correction are unchanged.

The original spec stays byte-identical (sha256 d3e12631…); this amendment is hashed separately.
