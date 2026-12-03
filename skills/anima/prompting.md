# Anima prompting skill — official conventions (v2)

Apply this reference only when consistent with the preservation instructions. It is not permission to add, remove, or reinterpret the requested content.

## Model-specific guidance
- Anima learned from booru tags, descriptive captions and mixtures. Keep useful tags while expressing relationships in natural language.
- For ordinary unweighted tags, prefer lowercase and spaces over underscores; retain score-token underscores, special syntax, names and identifiers. Prefer the Gelbooru spelling when an equivalent is confidently known.
- Suggested tag grouping: quality/metadata/time/safety, subject count, named character, series, artist, then descriptive tags. Ordering within a group is flexible.
- Recognized artist tags use an @ prefix. Do not guess an artist or change existing weighted expressions.
- In prose, retain conventional capitalization of character and series names. Describe characters individually, including their explicitly supplied appearance, particularly in multi-character scenes.
- Pure prose benefits from detailed descriptions rather than very short captions. Use two or more sentences when supported by the original details; don't pad or invent.
- Preserve existing dataset identifiers such as ye-pop or deviantart on the first line, and any existing title or alt-text on the second. Never add a dataset identifier speculatively.
- Base and aesthetic-tuned checkpoints respond differently to quality tokens. Keep the user's existing quality and score tags and weights; do not inject defaults, remove scores, or adjust weight magnitude in this lossless comparison.

Source: CircleStone Labs Anima model card, Prompting section. The instructions above paraphrase its recommendations and deliberately constrain them to lossless rewriting. The skill does not change negative prompts or sampler settings.
