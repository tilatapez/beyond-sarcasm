"""Beyond Sarcasm: web app (Gradio).

Upload or record a short Arabic or English speech clip. The app predicts the speaker's
stance: Non-Sarcastic, Affiliative Sarcasm, Aggressive Sarcasm or Distancing Sarcasm.

How it works:
1. The audio is loaded as 16 kHz mono and cut to the first 10 seconds (the clips in my dataset are 10 s).
2. The volume is leveled the same way as my dataset (levels.py).
3. The frozen WavLM-base-plus encoder turns the audio into one 768-number vector (layer 4, averaged over time).
4. A small logistic regression head (head.joblib, trained by train_head.py) gives a probability for each label.

Run: python app.py   (opens at http://127.0.0.1:7860)
"""
import os, pathlib, time
import gradio as gr
import joblib, librosa, numpy as np, torch
from transformers import AutoFeatureExtractor, WavLMModel
from levels import level

HERE = pathlib.Path(__file__).resolve().parent
SR, MAX_SEC, MIN_SEC, MAX_FILE_SEC = 16000, 10, 1.0, 600

bundle = joblib.load(HERE / "head.joblib")
HEAD, LAYER = bundle["head"], bundle["layer"]
fe = AutoFeatureExtractor.from_pretrained(bundle["encoder"])
enc = WavLMModel.from_pretrained(bundle["encoder"]).eval()

NAMES = {"Non-Sarcastic": "Non-Sarcastic", "Affiliative": "Affiliative Sarcasm (playful, bonding)",
         "Aggressive": "Aggressive Sarcasm (mocking, hostile)", "Distancing": "Distancing Sarcasm (dismissive, resigned)"}


def predict(path):
    if path is None:
        raise gr.Error("Please upload or record an audio clip first.")
    try:
        total = librosa.get_duration(path=path)
    except Exception:
        raise gr.Error("I could not read this file. Please use an audio file such as .wav, .mp3 or .m4a.")
    if total > MAX_FILE_SEC:
        raise gr.Error(f"This file is {total/60:.0f} minutes long. Please cut out a short clip (about 10 seconds) first.")
    wav, _ = librosa.load(path, sr=SR, mono=True, duration=MAX_SEC)
    if len(wav) < MIN_SEC * SR:
        raise gr.Error("This clip is too short. Please use at least 1 second of speech (about 10 seconds works best).")
    if np.sqrt((wav ** 2).mean()) < 1e-4:
        raise gr.Error("This clip seems to be silent. Please use a clip where someone is speaking.")

    t0 = time.time()
    x = fe(level(wav.astype("float32")), sampling_rate=SR, return_tensors="pt")
    with torch.no_grad():  # no training here, so no gradients (also faster)
        vec = enc(**x, output_hidden_states=True).hidden_states[LAYER][0].mean(0).numpy()
    probs = HEAD.predict_proba(vec[None])[0]
    secs = time.time() - t0

    note = f"Prediction took {secs:.1f} s on CPU."
    if total > MAX_SEC:
        note += f" Your clip is {total:.0f} s long, so only the first {MAX_SEC} s were used."
    return {NAMES[c]: float(p) for c, p in zip(HEAD.classes_, probs)}, note


examples = [[str(HERE / "examples" / f)] for f in ("EN0130.wav", "EN0126.wav", "AR0092.wav", "EN0128.wav")]

with gr.Blocks(title="Beyond Sarcasm") as demo:
    gr.Markdown(
        "# Beyond Sarcasm\n"
        "Upload or record a short **Arabic or English** speech clip (about 10 seconds, one speaker). "
        "The model listens to *how* it is said and predicts the speaker's stance.\n\n"
        "**Labels:** Non-Sarcastic · Affiliative Sarcasm (playful teasing, bonding) · "
        "Aggressive Sarcasm (mocking, hostile) · Distancing Sarcasm (dismissive, resigned).\n\n"
        "**How to read the scores:** each number is the model's probability for that label, and they add up to 100%. "
        "This is a small research model (test accuracy about 44%), so treat a low top score (under about 50%) as a guess, not an answer.")
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Speech clip (Arabic or English, about 10 s)")
            btn = gr.Button("Predict stance", variant="primary")
        with gr.Column():
            out = gr.Label(num_top_classes=4, label="Predicted stance and confidence")
            info = gr.Markdown()
    gr.Examples(examples, inputs=audio, label="Example clips (CC BY, credits in the README): "
                "1) English aggressive, 2) English affiliative, 3) Arabic non-sarcastic, 4) English aggressive that the model gets wrong")
    btn.click(predict, inputs=audio, outputs=[out, info], api_name="predict")

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", 7860)),
                share=os.environ.get("SHARE") == "1")
