"""Week 2: Zero-shot voice cloning using SpeechT5, SpeechBrain x-vectors, and HiFi-GAN."""

import librosa
import soundfile as sf
import torch
from speechbrain.inference.speaker import EncoderClassifier
from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor

# Load pretrained SpeechT5 TTS model and HiFi-GAN vocoder
processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts")
vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")
classifier = EncoderClassifier.from_hparams(source="speechbrain/spkrec-xvect-voxceleb")

def clone_voice(text, ref_audio_path):
    inputs = processor(text=text, return_tensors="pt")

    signal, _ = librosa.load(ref_audio_path, sr=16000, mono=True)
    speaker_embeddings = classifier.encode_batch(torch.tensor(signal).unsqueeze(0))
    speaker_embeddings = torch.nn.functional.normalize(speaker_embeddings, dim=2).squeeze(1)

    # Generate speech conditioned on text + speaker embedding and save to outputs/
    speech = model.generate_speech(inputs["input_ids"], speaker_embeddings, vocoder=vocoder)
    return (16000,speech.numpy())

if __name__ == "__main__":
    text = "Hey! How are you?"
    ref_audio_path = "data/male_voices/my_voice.wav"

    sr, speech = clone_voice(text, ref_audio_path)
    sf.write("outputs/speecht5_sample.wav", speech, samplerate=sr)
