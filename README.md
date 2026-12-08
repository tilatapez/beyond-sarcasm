# Beyond Sarcasm: Sarcastic Stance Detection from Speech (Arabic and English)

**Try it:** https://cb37bbbe02b4094590.gradio.live · **Project page:** https://tilatapez.github.io/beyond-sarcasm/
**Model card:** [MODEL_CARD.md](MODEL_CARD.md) · **Dataset card:** [DATASET_CARD.md](DATASET_CARD.md) · **Kaggle competition:** https://www.kaggle.com/competitions/beyond-sarcasm-ari510 (private, class only)

This is my final project for ARI 510 (Machine Learning, UM-Flint, Fall 2026). I did the whole pipeline on my own: task definition, data collection, annotation, a Kaggle benchmark, and this app.

## 1. Introduction

Sarcasm is not one thing. The same sentence can be a friendly tease, an insult, or a tired shrug, and what changes is how it is said. Most sarcasm detectors only answer "sarcastic or not," and almost all of them work on English text.

My system listens to a short speech clip in **Arabic or English** and predicts the speaker's **stance**:

| Label | What it means |
|---|---|
| **Non-Sarcastic** | No clear sarcastic meaning. |
| **Affiliative Sarcasm** | Sarcasm that connects people: playful teasing, joking, bonding. |
| **Aggressive Sarcasm** | Sarcasm that is critical, mocking, irritated or hostile. |
| **Distancing Sarcasm** | Sarcasm that is dismissive, resigned or indifferent. |

You give it about 10 seconds of one person speaking. It gives back each label with a confidence score. It only uses the sound of the voice (tone, rhythm, delivery). It does not transcribe or translate the words.

**Who it is for:** people studying sarcasm and tone of voice, and anyone curious how well a small model can hear sarcasm. It is a research demo, not a tool for judging real people (see Limitations).

## 2. Usage

### Use it in your browser
1. Open https://cb37bbbe02b4094590.gradio.live
2. Upload an audio file (.wav, .mp3, .m4a) or record with your microphone. About 10 seconds, one speaker.
3. Click **Predict stance**.

You can also click one of the 4 example clips under the input.

**How to read the output:** each label gets a probability, and they add up to 100%. The top label is the prediction. The model is right about 44% of the time on my test set (random guessing is about 25%), so a top score under about 50% means the model is unsure. Treat it as a guess.

Clips longer than 10 seconds are cut to the first 10 seconds (the app tells you when this happens). Empty, silent, very short (under 1 s), very long (over 10 min) or unreadable files get an error message instead of a prediction.

### Run it on your own computer
Needs Python 3.10 or newer (I tested with Python 3.14 on a Mac, CPU only).

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:7860. The first start downloads the WavLM encoder from Hugging Face (about 380 MB), so it takes a minute. After that it starts in a few seconds. To get a temporary public link, run `SHARE=1 python app.py`.

### Call it from code (API)
Gradio gives every app an API. The endpoint is `/predict`.

```python
from gradio_client import Client, handle_file

client = Client("https://cb37bbbe02b4094590.gradio.live")
scores, note = client.predict(handle_file("examples/EN0130.wav"), api_name="/predict")
print(scores["label"])   # top label, e.g. "Aggressive Sarcasm (mocking, hostile)"
print(scores["confidences"])   # every label with its probability
print(note)              # e.g. "Prediction took 0.1 s on CPU."
```

### Example inputs and outputs
The examples are test-set clips from CC BY videos (credits in section 6). The model never saw them during training.

| Clip | Language | True label | Model says | |
|---|---|---|---|---|
| `EN0130.wav` | English | Aggressive | Aggressive Sarcasm | correct |
| `EN0126.wav` | English | Affiliative | Affiliative Sarcasm | correct |
| `AR0092.wav` | Arabic | Non-Sarcastic | Non-Sarcastic | correct |
| `EN0128.wav` | English | Aggressive | Affiliative Sarcasm | **wrong** |

The last one is the most common mistake the model makes: it hears an energetic, joking delivery and calls it playful, even when the content is a put-down. Telling a mean joke from a friendly one often needs the words, and this model only hears the voice.

## 3. Documentation (how it works)

```
audio file ──> load as 16 kHz mono, keep first 10 s ──> level the volume (-20 dBFS)
          ──> WavLM-base-plus (frozen) ──> hidden layer 4, averaged over time = 768 numbers
          ──> standardize ──> logistic regression ──> 4 probabilities ──> labels + confidence
```

1. **Loading** (`app.py`): librosa reads the file and resamples it to 16 kHz mono, which is what WavLM expects.
2. **Volume leveling** (`levels.py`): the same rule I used on every clip in my dataset, so loudness can't act as a clue. RMS is scaled to -20 dBFS and the peak is kept under -1 dBFS.
3. **Encoder:** [microsoft/wavlm-base-plus](https://huggingface.co/microsoft/wavlm-base-plus), a speech model pretrained on 94,000 hours of English speech. It is **frozen**: I do not train it. I take hidden layer 4 and average it over time. Lower layers keep more of the sound itself (pitch, energy, rhythm), which is what stance is about. I picked layer 4 on my dev set out of all 13 layers.
4. **Classifier head** (`head.joblib`, trained by `train_head.py`): StandardScaler + logistic regression with C = 0.01 and balanced class weights, picked on the dev set. Balanced weights matter because Distancing is rare. The head is trained on my train + dev splits (166 clips) and was never trained on the test set.

**Frameworks:** PyTorch and Hugging Face Transformers (WavLM), scikit-learn (head), librosa (audio loading), Gradio (interface and API).

### Competition results (Step 0)
My Kaggle competition ran during Phase 2b. Two classmates entered with 5 runs. I scored every run on the **full test set** (57 clips; Kaggle's public and private parts together) with my `solution.csv`. Scores are **macro-F1**, which counts every label the same, so the rare Distancing class matters as much as Non-Sarcastic.

| Participant | Run | Approach | Macro-F1 (full test) | Accuracy | Arabic / English macro-F1 |
|---|---|---|---|---|---|
| Baseline (mine) | Gemini zero-shot | Gemini Flash listens to the audio, given only the label definitions | **0.466** | 0.632 | 0.379 / 0.558 |
| Baseline (mine) | WavLM + LR | Frozen WavLM layer 4 + logistic regression (**this app**) | 0.348 | 0.439 | 0.276 / 0.417 |
| Adithi Sunke | 58800133 | approach from her Phase 2b form | 0.335 | 0.491 | 0.379 / 0.239 |
| Adithi Sunke | 58798687, 58799024 | approach from her Phase 2b form (the two files are identical) | 0.306 | 0.456 | 0.322 / 0.257 |
| Baseline (mine) | Random | Random guess (mean of 100 runs) | 0.245 | 0.325 | |
| Elijah Zinsli | run2 | approach from his Phase 2b form | 0.212 | 0.316 | 0.176 / 0.230 |
| Baseline (mine) | Majority | Always "Non-Sarcastic" | 0.148 | 0.421 | 0.138 / 0.159 |
| Elijah Zinsli | run1 | approach from his Phase 2b form | 0.138 | 0.140 | 0.071 / 0.142 |

On Kaggle's private part alone (about 46% of the test set), Adithi's best run scored 0.441, higher than my WavLM baseline (0.352). On the full test set it is slightly lower (0.335 vs 0.348). With only 57 test clips, a difference this small is within noise.

### Why I chose this model (Step 1)

| Candidate | Macro-F1 (full test) | Time per prediction | Runs on a free CPU? | Cost | Privacy |
|---|---|---|---|---|---|
| Gemini Flash zero-shot | **0.466** | a network call to Google (not measured) | No (needs an API key) | pay per call | the user's voice is sent to a third party |
| **WavLM + logistic regression** | 0.348 | **0.1 to 0.2 s** on a laptop CPU | **Yes** (380 MB model, under 1 GB RAM) | free | audio stays on the server |
| Adithi Sunke, best run | 0.335 | not measured | | | |

I chose **WavLM + logistic regression**. Gemini scores best, but for a public app it needs a paid API key, every prediction depends on Google's service, and it sends people's voices to a third party. It also understands the words, so it is partly doing a different task than listening to tone. The Gemini model name even changed during my runs (3.5, 3.6 and 3.8 Flash), so its score is not stable over time. My model is free, fast, runs on a CPU anywhere, and gives the same answer every time. Among the trained models it has the best full-test macro-F1, and it clearly beats the dummy baselines (0.348 vs 0.148 and 0.245).

### Where the models fail
I counted, for each test clip, how many of the 7 runs (2 baselines of mine + 5 classmate runs) got it wrong. **19 of the 57 clips were missed by at least 6 of the 7 runs**, and 4 were missed by all 7 (AR0252, AR0255, EN0221, EN0224).
- **12 of the 19 are Arabic** (Arabic is about half of the test set). WavLM was pretrained on English speech.
- **8 of the 19 are Aggressive.** Overall, 20 of my model's 32 test mistakes are false "Affiliative" calls, mostly on clips with a lively, joking voice.
- **The one Distancing test clip (EN0224) was missed by every run.**
- **Annotator agreement:** 5 of the 19 hard clips were ties between annotators (26%, vs 21% of all test clips), and 12 of 19 had only 2 votes. So some of these "mistakes" are clips where people disagree too, but most hard clips had a clear majority. The bigger pattern is Arabic and Aggressive sarcasm.

## 4. Contributions

I worked alone on this project. I:
- defined the task and the 4-way stance labels,
- found the clips (CC BY YouTube videos, plus standard-license clips approved for course use), cut them to about 10 seconds, removed background music, and checked every license,
- wrote the annotation guidelines and set up the annotation tool,
- computed agreement and decided the final labels,
- built the Kaggle competition and the baselines (dummy, WavLM + logistic regression, Gemini zero-shot),
- built and deployed this app, and wrote the documentation.

**From others:**
- Classmates and volunteers annotated the clips (thank you!): Chaima Zaghouani, Aymen Masmoudi, Belhassen Khefacha, Jerad Dunne, Mohammad Hassan, Hina Kramer, plus the ARI 510 students assigned to my task.
- Adithi Sunke and Elijah Zinsli entered my competition. I did not reuse their code; their runs are in the comparison above.
- Existing tools: WavLM (Microsoft), Hugging Face Transformers, scikit-learn, Gradio, librosa, Demucs (music removal), yt-dlp (downloads), Kaggle (competition hosting).

## 5. Limitations

- **It is often wrong.** Test accuracy is 44% and macro-F1 is 0.35. It is better than guessing, but not reliable for any single clip.
- **It almost never predicts Distancing correctly** (F1 = 0 on test). My dataset has only 7 Distancing clips in total, so the model barely learned it.
- **It mixes up mean jokes and friendly jokes.** It hears delivery, not meaning, so an energetic put-down often comes out as Affiliative (see EN0128 above).
- **Worse on Arabic** (macro-F1 0.28 vs 0.42 for English). The encoder was pretrained on English speech. My Arabic clips are Levantine and Egyptian dialects only; other dialects and Modern Standard Arabic were not tested.
- **The labels themselves are uncertain.** My annotators agreed only a little (Krippendorff's alpha about 0.10), so the test labels are noisy, and some "mistakes" are clips where people disagree too.
- **Small and narrow data:** 223 clips from a few YouTube channels (comedy, podcasts, vlogs). Phone calls, noisy rooms, several people talking at once, children's voices and other languages were not tested.
- **Do not use it to judge real people** (for example in hiring, school, moderation or arguments). It is a class research demo.
- **Content note:** sarcastic speech can include insults and rude language, so the example clips and your own uploads may contain some.

## 6. Licenses and credits

- **Code:** MIT License (see `LICENSE`).
- **Model head** (`head.joblib`): CC BY 4.0. The WavLM encoder keeps its own license (see its Hugging Face page).
- **Example clips** are 10-second excerpts from CC BY YouTube videos:
  - `AR0092.wav`: Bernadette | برناديت, https://www.youtube.com/watch?v=KKIfl1_OFyU (from 04:08)
  - `EN0126.wav`, `EN0128.wav`, `EN0130.wav`: Steven Walters, https://www.youtube.com/watch?v=MQbkNTNGkkQ (from 00:53, 02:57 and 01:47)
- **Dataset:** see [DATASET_CARD.md](DATASET_CARD.md). The full audio is not in this repo, because some clips are only approved for course use.

## Files

| File | What it is |
|---|---|
| `app.py` | The Gradio app (interface + API) |
| `levels.py` | Volume leveling, the same as for the dataset |
| `head.joblib` | The trained classifier head (small, 32 KB) |
| `train_head.py` | Retrains the head from my saved WavLM features |
| `examples/` | 4 CC BY example clips |
| `MODEL_CARD.md`, `DATASET_CARD.md` | Model and dataset documentation |
| `requirements.txt` | Pinned package versions |
