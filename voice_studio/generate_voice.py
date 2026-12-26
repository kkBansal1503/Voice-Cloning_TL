
import sys
import os
import torch
import librosa
import soundfile as sf
import noisereduce as nr
from melo.api import TTS
from openvoice import se_extractor
from openvoice.api import ToneColorConverter


def generate_voice(reference_path, text, output_path):

    if not os.path.isfile(reference_path):
        raise FileNotFoundError("Reference audio file not found.")

    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    device = "cuda:0"

    openvoice_dir = "/content/OpenVoice"
    checkpoint_dir = os.path.join(openvoice_dir, "checkpoints_v2")

    converter_config = os.path.join(
        checkpoint_dir, "converter", "config.json"
    )

    converter_checkpoint = os.path.join(
        checkpoint_dir, "converter", "checkpoint.pth"
    )

    source_embedding = os.path.join(
        checkpoint_dir, "base_speakers", "ses", "en-india.pth"
    )

    for path in [converter_config, converter_checkpoint, source_embedding]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Required model file not found: {path}")

    print("Loading reference audio...")

    audio, _ = librosa.load(
        reference_path,
        sr=16000,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Reference audio is empty.")

    print("Reducing background noise...")

    clean_audio = nr.reduce_noise(
        y=audio,
        sr=16000
    )

    reference_clean = os.path.splitext(output_path)[0] + "_reference.wav"
    base_voice = os.path.splitext(output_path)[0] + "_base.wav"

    sf.write(reference_clean, clean_audio, 16000)

    print("Loading OpenVoice converter...")

    converter = ToneColorConverter(
        converter_config,
        device=device
    )

    converter.load_ckpt(converter_checkpoint)

    print("Extracting speaker embedding...")

    target_se, _ = se_extractor.get_se(
        reference_clean,
        converter,
        vad=True
    )

    print("Loading MeloTTS...")

    model = TTS(
        language="EN",
        device=device
    )

    speaker_id = model.hps.data.spk2id["EN_INDIA"]

    source_se = torch.load(
        source_embedding,
        map_location=device
    )

    print("Generating base speech...")

    model.tts_to_file(
        text.strip(),
        speaker_id,
        base_voice
    )

    print("Converting voice...")

    converter.convert(
        audio_src_path=base_voice,
        src_se=source_se,
        tgt_se=target_se,
        output_path=output_path,
        message="@MyShell"
    )

    if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError("Voice generation failed.")

    print("Generation completed successfully:", output_path)


if __name__ == "__main__":

    if len(sys.argv) != 4:
        print(
            "Usage: python generate_voice.py "
            "<reference_audio> <text> <output_audio>"
        )
        sys.exit(1)

    try:
        generate_voice(
            sys.argv[1],
            sys.argv[2],
            sys.argv[3]
        )

    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}")
        sys.exit(1)
