# Dataset Card: Beyond Sarcasm (Arabic–English Sarcastic Stance Audio), v0.2

Aseel Salameh · ARI 510 Machine Learning, UM-Flint, Fall 2026 · aseels@umich.edu

**Access:** the full dataset (audio, labels, manifest, licenses) is shared with UM accounts only, on UM Google Drive and through my private Kaggle competition (https://www.kaggle.com/competitions/beyond-sarcasm-ari510). It is not public because 124 clips come from standard-license YouTube videos that are approved for course use only (see License). The instructor and GSI can request access at the email above.

## 1. Summary
223 short speech clips (about 10 s each) in **English** (110) and **Arabic** (113, Levantine and Egyptian dialects), each labeled with the speaker's perceived stance:

| Label | Meaning | Clips |
|---|---|---|
| Non-Sarcastic | no clear sarcastic meaning | 90 |
| Aggressive | sarcasm that is critical, mocking, irritated or hostile | 67 |
| Affiliative | sarcasm that connects people: playful teasing, joking, bonding | 59 |
| Distancing | sarcasm that is dismissive, resigned or indifferent | 7 |

**One instance** = one mono 16 kHz WAV clip (mostly 6–15 s) of one main speaker, plus its label.
**Task:** single-label, 4-class audio classification. Metric: macro-F1.

## 2. How the data was collected
- **Sources:** 34 YouTube channels (podcasts, vlogs, comedy and satire shows) with frequent sarcastic speech. 94 clips come from **CC BY** videos, 124 from **standard-license** videos (approved by Prof. Wilson on 2026-10-27 for course use, as 10 s audio-only excerpts, UM-only sharing, every channel credited, removal on request), and 5 from a small, separately marked subset of CC-tagged re-uploads.
- **Matched pairs:** for each sarcastic moment I also took calm clips from the **same speaker and video**. Why: so a model can't learn "this voice or this channel = sarcasm."
- **Picking moments:** I read each video's auto-caption transcript and placed windows on lines that are sarcastic by meaning, plus calm partner windows. Clip edges were snapped to sentence boundaries.
- **Cleaning:** background music removed with Demucs (htdemucs, vocals stem); every clip volume-leveled to -20 dBFS RMS. Clips with audience laughter (AudioSet laughter score ≥ 0.03) were dropped, because laughter would be a shortcut for "joke."
- **Content rules:** no sexual content and no racist or sexual-assault humor. Captions were keyword-checked in English and Arabic, and clips without captions were checked by ear. Whole channels were dropped when they had no sarcasm or the speech was not English or Arabic.
- **Dates:** collected 2026-10-01 to 2026-11-04 (v0.1 on 2026-10-06, v0.2 additions in early November to add more sarcastic and Distancing clips).
- **Sampling:** purposive, not random. Sarcasm is rare in random speech, so I searched for it on purpose.

## 3. Annotation
- **Guidelines:** each label defined with worked examples in both languages. Annotators who don't speak Arabic were told to judge Arabic clips by tone, pitch and delivery. A "can't judge" option was allowed.
- **Tool:** a web-based annotation page that plays one clip at a time and saves a CSV (one row per clip: label, confidence).
- **Annotators:** v0.1 (99 clips): 5 to 6 annotators labeled every clip (volunteers including Arabic speakers, plus classmates), and I also labeled them myself. v0.2 additions: 2 annotators per clip.
- **Time per item:** about 20 seconds (my own median was 18 s).

## 4. Agreement
On the v0.1 clips labeled by all annotators (94 clips):

| Measure | Value |
|---|---|
| Fleiss' kappa, 4 classes | 0.106 |
| Fleiss' kappa, Arabic / English | 0.070 / 0.126 |
| Fleiss' kappa, sarcastic vs not | 0.136 |
| Krippendorff's alpha (handles "can't judge") | about 0.10 |
| Pairwise Cohen's kappa | 0.12 to 0.24 |

Agreement is low. Hearing the *type* of sarcasm from 10 seconds without context is hard, and people really do disagree. This is a main finding of the project, and it limits how high any model can score.

## 5. Ground truth
- **Majority vote** (181 clips).
- **Ties** were broken by annotator confidence (23 clips) or by me as the internal annotator (13 clips).
- **Adjudicated** by me after listening again (6 clips).
- Clips that still had no clear label were left out of the release.

## 6. Splits
Split by **YouTube channel**: every channel (and so every speaker and video) is in exactly one split, so a model can't win by recognizing a voice. The split seed was chosen so each split's label mix per language is close to the whole dataset.

| Split | Clips | Non-Sarcastic | Aggressive | Affiliative | Distancing | Arabic / English |
|---|---|---|---|---|---|---|
| train | 106 | 36 | 33 | 31 | 6 | 55 / 51 |
| dev | 60 | 30 | 13 | 17 | 0 | 29 / 31 |
| test | 57 | 24 | 21 | 11 | 1 | 29 / 28 |

## 7. Competition leaderboard
The Kaggle competition, my baselines and the classmate runs are in the README's [Competition results](README.md#competition-results-step-0) table. Best result: Gemini Flash zero-shot 0.466 macro-F1 on the full test set; my WavLM + logistic regression baseline 0.348; top classmate (Adithi Sunke) 0.441 on Kaggle's private part.

## 8. Known gaps
- **Distancing is nearly empty** (7 clips), so models can't learn it well.
- Arabic is mostly Palestinian and Lebanese, with a small Egyptian set; other dialects and MSA are not covered.
- Few speakers per language, mostly podcast and comedy voices.
- Labels are noisy (see Agreement). Many v0.2 clips have only 2 votes.

## 9. License
- **Labels, manifest and documentation:** CC BY 4.0.
- **Audio:** each clip keeps its source's license. CC BY clips may be reused with credit to the creator listed in `CREDITS.csv`. Standard-license clips are for this course only and must not be redistributed.
- **Download method:** clips were downloaded with yt-dlp. YouTube's Terms of Service restrict download tools; I disclose this rather than hide it.

## 10. Ethics
Clips come from public videos. I store no personal information beyond the channel name and URL needed for credit, and speaker IDs are anonymous codes. Sarcastic speech can include insults. Any clip will be removed on request.
