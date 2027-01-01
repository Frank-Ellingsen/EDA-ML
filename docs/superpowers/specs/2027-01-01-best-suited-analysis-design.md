# Best suited for: which analysis fits the open file

**Status:** approved 2027-01-01

## Why
Someone who opens an unfamiliar file does not know which method to choose. The suggested path gives an order of work, but
does not name the type of analysis, does not rank it, never suggests forecasting without a budget, and never suggests A/B testing.

## What
A box, "Best suited for", above the suggested path on the start page.

- Up to three types, ranked, each rated strong, possible or weak, with a measured reason, a starting method and a button to the page.
- A line with the types that do not suit the file, each with the reason.
- Types: forecasting, budget against actual, regression, classification, clustering, unusual rows, text analysis, recommenders, A/B testing, group comparison.
- The app names the column it would predict. The user can pick another, and the type and starting model follow.
- Small files get a warning and no model.
- A/B testing is never more than "possible": values cannot prove that the groups were assigned at random.
- The suggested path stays below, with the data check first.

## Constraints
- Fixed rules on the values. Column and file names are never used. No language model, no training of every model on upload.
- Plain English, following the 2026-12-30 friendly English design.

## Approaches
1. **Rules measured from the values (chosen).** Fast, repeatable, explains itself. The thresholds are judgement.
2. Language model chooses. Slower, can differ from time to time, and needs Ollama.
3. Try every model and rank by score. Too heavy on a CPU, and scores of different kinds cannot be compared.

## Not included
Training from the box, new model types, changes to the pages it links to.

## Testing
Generated data with renamed columns for each type, noise and tiny files, then the sample files and the start page itself.
