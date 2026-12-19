import sys, glob
import numpy as np
import librosa
import soundfile as sf

# Usage: python scripts/05_make_arctic_ref.py slt
spk = sys.argv[1]
files = sorted(glob.glob(f"samples/arctic/cmu_us_{spk}_arctic/wav/*.wav"))[:5]
parts = [librosa.load(f, sr=22050, mono=True)[0] for f in files]
gap = np.zeros(int(0.2 * 22050), dtype=np.float32)
audio = np.concatenate([p for x in parts for p in (x, gap)])
sf.write(f"samples/ref_{spk}.wav", audio, 22050)
print(f"samples/ref_{spk}.wav: {len(audio)/22050:.1f}s")