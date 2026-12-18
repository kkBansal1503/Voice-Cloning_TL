"""Settings shared by the scripts, the app and the tests."""
SPEAKERS = ["clb", "slt", "bdl", "rms"]   # CMU ARCTIC: two female, two male
REF_LENGTHS = [3, 6, 10]                  # target reference lengths in seconds
ANALYSIS_SR = 16000                       # analysis, ECAPA and AudioSeal all work at 16 kHz

# Speaker-similarity scale measured on CMU ARCTIC (ECAPA cosine, held-out recordings):
# a speaker's own recordings of other sentences vs real recordings of other speakers.
# Source: data/reports/scores_v3/real.csv and different_speakers.csv (30 sentences, 4 speakers).
SAME_SPEAKER_SIM = 0.684
DIFFERENT_SPEAKER_SIM = 0.089

# XTTS-v2 languages (coqui-tts 0.28); evaluation in this project is English only.
XTTS_LANGUAGES = {
    "English": "en", "Spanish": "es", "French": "fr", "German": "de", "Italian": "it", "Portuguese": "pt",
    "Polish": "pl", "Turkish": "tr", "Russian": "ru", "Dutch": "nl", "Czech": "cs", "Arabic": "ar",
    "Chinese": "zh-cn", "Japanese": "ja", "Hungarian": "hu", "Korean": "ko", "Hindi": "hi",
}

# The studio compares a clone with the reference it was made from, so it uses the matching
# scale: a real recording vs its own speaker's 10 s reference, and real recordings of two
# different speakers (same sentence). Source: data/reports/scores/real.csv (sim_ref) and
# different_speakers.csv from the first scoring run (10 sentences).
REF_SCALE_SAME = 0.679
REF_SCALE_DIFFERENT = 0.092
