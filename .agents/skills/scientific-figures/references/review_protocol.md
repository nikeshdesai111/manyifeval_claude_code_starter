# Review protocol: automated checks, then a cold reader

A figure is done only after both. Automated checks catch mechanical faults; only looking catches meaning faults.

## A. Automated (scripts/check_figure.py and the figure script's own asserts)
- Exported width equals the target (5.5 / 2.65 / 4.1 in ± 0.02); height within the page limit.
- Fonts embedded as TrueType; no Type 3 fonts in the PDF.
- No text smaller than 5.5 pt at print size; no overlapping text boxes; no text outside the figure.
- Palette audit passes for every set of colours the reader must distinguish.
- Data asserts: point inside interval; expected models, types and steps present; takeaway asserted.
- Numbers on the figure and in the caption draft come from the script's printed values.

## B. Visual inspection at print size
Open the PNG at its printed width (pixel width / 300 = inches; in a viewer at 100% on a ~110 dpi screen it appears
about 2.7× larger than print, so zoom out accordingly or print it). Check:
- Nothing overlaps or is clipped (labels, legends, reference lines through text, box borders).
- The eye lands first on the element the caption's takeaway names.
- Every mark's meaning is decodable without the text (legend or direct labels present and adjacent).
- Grayscale: convert or print in black and white; distinctions still visible.

## C. Cold-reader critique (write it down)
Adopt a reader who has read only the abstract and the caption.
1. **Describe** the figure in two sentences as they would.
2. **Conclude**: what would they claim from it? Does that match the intended finding, in direction and magnitude?
3. **Hesitate**: where would they pause (unclear encoding, unexplained reference, unit, legend lookup)?
4. **Misread**: what could they wrongly infer (e.g. overlapping CIs read as no difference, a sorted axis read as
   natural order, train mistaken for test, a pointwise mark read as corrected)?
5. **Missing**: what context would they need to trust it (n, resampling unit, what is held fixed, the reference)?
6. **Excess**: what could be removed without loss?
Each answer that does not match the intent becomes a revision item. Repeat after revising.

## D. Statistical review (FIGURE_STATISTICS.md)
- The plotted object is the inferential object of the claim (difference, coefficient, size).
- Interval type, resampling unit, n pools, B and multiplicity are in the caption.
- Exploratory panels labelled; train replication shown where the claim depends on it.
- Compared quantities computed on the same contexts, weights and noise correction.
