## Preprocessing experiments (reference clip 27.5 s)
- Raw clip: good quality
- Resample + noise reduction + trim to 15 s + normalize: worse, voice sounded thinner
- Resample + trim to 15 s + normalize (no noise reduction): good
Conclusion: noisereduce distorted the voice, so the final pipeline skips it.
## Multi-speaker test (CMU ARCTIC)
- Dataset: CMU ARCTIC speakers slt (female) and bdl (male), 5 joined clips each (about 15 s)
- Same sentence cloned for slt, bdl and my own voice
- Result: [write what you heard, e.g. gender and tone matched / drifted slightly]
- Closest match: [slt / bdl / me]