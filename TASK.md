# Task 5: finish the paper for submission

**No runs. The paper and supplement are kept outside this repository; the current versions are `main_v117` and
`supplement_v53`.**

Page 7 of the paper has no spare lines. After any change, rebuild and check that the Conclusion still ends on page 7,
that there are no overfull boxes, and that the abstract is at most 200 words (it is 199).

## Must do before submission

1. **Use of AI statement.** The section was removed from the paper so the author can write it. IJCAI allows it after
   the references, outside the 7-page limit. A removed draft is kept with the paper source as
   `use_of_ai_removed_draft.tex`.
2. **Anonymity.**
   - The paper says "We will release the code and the stability checker upon acceptance" and links nothing. Keep it so.
   - This repository is public. A reviewer who searches for the title or a distinctive phrase could find it. Make it
     private until the reviews are in, or accept that risk knowingly.
   - Check the PDF metadata (author and title fields) of both files before upload.
3. **References written from memory.** Check authors, title, venue and year of these four against the published
   versions: MaxViT, Food-101, MoCo v3, and Malladi et al. on the scaling of adaptive optimisers.
4. **Supplement upload.** Check the limits of the submission system for supplementary material (size and format).

## Small fixes a reviewer flagged (optional, each costs a few words)

1. **A clashing symbol.** Table 1 marks five rows with the section sign, and the text also uses the section sign for
   section references. Use a different mark in the table (a dagger or a double dagger).
2. **"Ten backbones".** One reviewer counted 9 or 11 from the main text. Check the count against the supplement's
   list of settings and say once how it is counted (for example, whether ViT-S/12 and ViT-S/8 count as two).
3. **"A few epochs" against "about a dozen"** for the same recovery, in the introduction and in section 7. Use one.
4. **Terminology.** "Our rule", "the fix" and "ours" are used for the same thing, and "standard rule" and "standard
   EMA scaling rule". Pick one of each after the first definition.
5. **Figure 3** is crowded near `x / x* = 1`. Smaller markers or a zoomed inset would help. The script is
   `figs/make_figs.py` in the paper source.
6. **A sentence that was cut for space.** The Discussion used to say why the standard rule recovers on CIFAR-10 at 16
   times (DINO's schedule raises the teacher momentum and with it `x`). The supplement still says it. Restore it in
   the main text if room appears.

## What reviewers will still object to

These cannot be fixed by wording. The paper states each of them in its Scope paragraph or its Conclusion, and
`HANDOVER.md` section 5 lists what answers each one.

- One real large-batch run, short and at 64 pixels (Task 2 adds seeds).
- Low accuracies on the ImageNet rows.
- A fixed centre momentum of 0.5 and SK are close to our rule.
- Most failures end in partial collapse, which the linear analysis does not describe (named as future work).

## Rules the paper's prose follows

No colons, semicolons or long dashes in running text. Every term is defined at first use. British spelling. Italics
only for the six defined terms (dominant, uniform, centre momentum, excitation ratio, healthy, partial) and for
theorem statements. No citations inside captions. Table 1 shows means only; standard deviations are in the
supplement. Results that failed are in the supplement, not the main text. No account of the order in which
experiments were run.
