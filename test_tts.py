from src.tts_engine import generate_voice

reference_audio = "data/ref/reference_voice.wav"   # a path string, not a tensor
text = "Hello, I am learning artificial intelligence."
output_path = "data/ref/generated.wav"

generate_voice(
    text,
    reference_audio,
    output_path
)

print("Voice generated!")