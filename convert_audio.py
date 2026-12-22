
import subprocess
import imageio_ffmpeg

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

subprocess.run([
    ffmpeg,
    "-y",
    "-i", "Sample.wav.m4a",
    "-ac", "1",
    "-ar", "22050",
    "sample.wav"
], check=True)

print("Audio successfully converted to WAV!")
