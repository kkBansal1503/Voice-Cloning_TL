"""Unified CLI entrypoint for Voice-Cloning_TL (Weeks 1-4)."""

from pathlib import Path
import subprocess
import sys

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

COMMANDS = {
    "week1": ("week1_audio_demo.py", "Week 1: WAV preprocessing, FFT, STFT, and 80-band Log-Mel analysis"),
    "week2": ("week2_clone_demo.py", "Week 2: End-to-end voice cloning MVP (XTTS-v2 + local transfer)"),
    "week3": ("week3_studio_demo.py", "Week 3: Denoising (+8.1 dB SNR), multi-speaker matrix & tuned cloning"),
    "eval": ("eval_suite.py", "Week 4: Cross-voice & multi-input evaluation suite + scorecard"),
    "record-demo": ("record_voice_demo.py", "Week 4: Record 720p showcase demo video (MP4 + preview)"),
    "ui": ("app_streamlit.py", "Week 3/4: Launch interactive Streamlit Voice Cloning Studio"),
}


def _print_help() -> None:
    print("Voice-Cloning_TL — Unified CLI")
    print("Usage: python3 src/main.py <command> [args...]\n")
    print("Available commands:")
    for name, (_, desc) in COMMANDS.items():
        print(f"  {name:<14} {desc}")
    print("\nExamples:")
    print("  python3 src/main.py week3 --speaker data/speaker_noisy.wav --denoise --text \"Hello world\"")
    print("  python3 src/main.py eval --save-output outputs/week4")
    print("  python3 src/main.py record-demo --save-output outputs/week4")
    print("  python3 src/main.py ui")


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        _print_help()
        return 0

    cmd = args[0]
    rest = args[1:]
    if cmd not in COMMANDS:
        print(f"Unknown command: {cmd}\n", file=sys.stderr)
        _print_help()
        return 2

    script_name, _ = COMMANDS[cmd]
    script_path = SRC_DIR / script_name
    if cmd == "ui":
        return subprocess.call(["streamlit", "run", str(script_path), *rest])
    return subprocess.call([sys.executable, str(script_path), *rest])


if __name__ == "__main__":
    raise SystemExit(main())
