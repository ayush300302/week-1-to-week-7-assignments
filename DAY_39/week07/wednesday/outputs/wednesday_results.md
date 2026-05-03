# Wednesday Assignment Results

## Q1: 5 hardest NLP patterns
### negation
- Example: `not bad at all`
- Feature engineering: Negation scope tagging: convert bad->NOT_bad when preceded by negation cues.
- Baseline failure mode: BOW treats bad as negative and misses negation flip.

### sarcasm
- Example: `Wow great! Broke on day 1`
- Feature engineering: Contrast signal features between positive phrase and failure phrase.
- Baseline failure mode: Lexicon baseline overweights great and misses sarcasm.

### code_mixing
- Example: `Product bahut accha hai lekin delivery late thi`
- Feature engineering: Normalize Hinglish tokens and map cross-lingual sentiment lexicon.
- Baseline failure mode: English-only tokenization drops Hindi sentiment words.

### implicit
- Example: `Returned it within 2 hours`
- Feature engineering: Return/refund action cues as implicit negative intent features.
- Baseline failure mode: No explicit sentiment terms so baseline predicts neutral.

### comparative
- Example: `Way better than my previous Samsung`
- Feature engineering: Comparative relation extraction with directionality (better-than).
- Baseline failure mode: Baseline misses target-relative polarity.

## Q2(a) Why aspect-level is harder
- Aspect-level tasks require detecting multiple targets in one review.
- Different aspects can carry opposite sentiment in the same sentence.
- Aspect boundary annotation is noisy and harder than review-level labels.

## Q2(b) Improvement plan (71% to 80%+)
- Use aspect extraction (BIO tagging) before sentiment classification.
- Fine-tune transformer with multi-task setup: aspect term + polarity.
- Augment hard cases: negation, sarcasm, code-mixing, implicit sentiment.
- Add dependency parsing features and targeted error-analysis relabeling.

## Q2(c) Aspect-sentiment pairs
- camera quality: **positive** (`Amazing camera quality`)
- battery: **negative** (`battery is atrocious`)
- customer support: **negative** (`customer support was unhelpful`)