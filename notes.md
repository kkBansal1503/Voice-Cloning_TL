## Preprocessing experiments (reference clip 27.5 s)
- Raw clip: good quality
- Resample + noise reduction + trim to 15 s + normalize: worse, voice sounded thinner
- Resample + trim to 15 s + normalize (no noise reduction): good
Conclusion: noisereduce distorted the voice, so the final pipeline skips it.