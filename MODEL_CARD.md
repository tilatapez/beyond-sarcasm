# Model Card: Beyond Sarcasm stance classifier (WavLM + logistic regression)

## Model details
- **What it does:** takes about 10 seconds of Arabic or English speech and predicts the speaker's stance: Non-Sarcastic, Affiliative Sarcasm, Aggressive Sarcasm or Distancing Sarcasm, with a probability for each.
- **Architecture:** frozen [microsoft/wavlm-base-plus](https://huggingface.co/microsoft/wavlm-base-plus) encoder (95M parameters, pretrained by Microsoft and kept frozen; I only trained the small classifier on top) → hidden layer 4, averaged over time (768 numbers) → StandardScaler → logistic regression (C = 0.01, balanced class weights, lbfgs, max_iter 5000, random_state 510).
- **Files:** `head.joblib` (the scaler + logistic regression, 32 KB). The encoder is downloaded from Hugging Face when the app starts.
- **Author:** Aseel Salameh, ARI 510, UM-Flint, Fall 2026.
- **License:** CC BY 4.0 for the head. WavLM keeps its own license.

## How it was trained
- **Data:** my Beyond Sarcasm dataset ([DATASET_CARD.md](DATASET_CARD.md)), train + dev splits, 166 clips (Non-Sarcastic 66, Aggressive 46, Affiliative 48, Distancing 6). Split by source video so that clips from the same video never land in two splits.
- **Input processing:** 16 kHz mono, volume leveled to -20 dBFS RMS (peak at most -1 dBFS), same as the released clips.
- **Embeddings** were computed once with the frozen encoder and saved, then only the small head was trained on them.
- **Choosing settings:** I tried every WavLM layer (0 to 12) and C in {0.01, 0.1, 1}, trained on train only and scored on dev. Layer 4 with C = 0.01 had the best dev macro-F1 (0.431). Then I refit the head with those settings on train + dev. The test set was used once, at the end.
- **Reproduce:** `python train_head.py --project PATH` (needs my saved features and labels).

## Intended use
- A research and teaching demo of how well a small model can hear sarcastic stance from the voice alone.
- Short clips (about 10 s), one speaker, clear speech, English or Levantine/Egyptian Arabic.

**Not for:** judging or labeling real people (hiring, school, content moderation, relationships), clinical use, or any decision that affects someone.

## Performance (test set, 57 clips, never used for training)
Primary metric: **macro-F1** (every label counts the same).

| Metric | Value |
|---|---|
| Macro-F1 | **0.348** |
| Accuracy | 0.439 |
| Macro-F1, English | 0.417 |
| Macro-F1, Arabic | 0.276 |

| Label | F1 |
|---|---|
| Non-Sarcastic | 0.462 |
| Affiliative | 0.368 |
| Aggressive | 0.562 |
| Distancing | 0.000 (only 1 test clip) |

Confusion matrix: `figures/confusion_wavlm_lr.png`.

For comparison: always predicting Non-Sarcastic gets 0.148, random guessing 0.245, and my Gemini Flash zero-shot baseline 0.466 (see the README for why I still chose this model).

**Speed:** 0.1 to 0.2 seconds per clip on a laptop CPU, under 1 GB of RAM.

**Confidence:** the scores are logistic regression probabilities. They are not well calibrated on this little data. A top score under about 50% should be read as "unsure."

## Limitations
- Distancing is almost never predicted correctly (only 7 Distancing clips in the whole dataset).
- It often calls energetic Aggressive or Non-Sarcastic clips "Affiliative." It hears delivery, not the meaning of the words.
- Weaker on Arabic: the encoder was pretrained on English speech.
- Labels are noisy (annotator agreement was low, Krippendorff's alpha about 0.10), so test scores are noisy too.
- Small, narrow training data: 166 clips from a few YouTube channels. Not tested on phone audio, noisy rooms, overlapping speakers, children or other dialects.

## Ethics
Sarcastic speech can be rude or insulting. The model can be wrong in ways that make a speaker seem hostile when they were not, so its output should never be used against a person.
