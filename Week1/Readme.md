Starting Week 1 work here . 


# Week 1 – Audio Signal Processing and Speaker Analysis

## Objective

Understand the fundamentals of digital audio processing and implement a modular audio analysis pipeline as the foundation for the Voice Cloning & Speech Synthesis Studio.

## Features Implemented

- Audio loading and conversion to mono
- Resampling to 16 kHz
- Leading and trailing silence removal
- Waveform visualization
- Fast Fourier Transform (FFT) using NumPy
- Hann windowing and FFT magnitude normalization
- Mel-spectrogram generation
- Fundamental frequency (F0) estimation using pYIN
- RMS amplitude and spectral centroid calculation
- Side-by-side comparison of two speakers
- Audio validation and error handling

## Dataset

The project uses the [CMU ARCTIC Speech Database](https://festvox.org/cmu_arctic/), developed at Carnegie Mellon University for speech synthesis research.

Two speaker collections are used for the initial comparison:

| Speaker ID | Gender | Accent |
|------------|--------|--------|
| bdl | Male | American English |
| slt | Female | American English |

Recordings of the same sentence from both speakers are used to compare their acoustic characteristics while keeping the spoken content consistent.

The dataset is not included in this repository. It can be downloaded separately from the official website.

## Technologies Used

- Python
- NumPy
- Librosa
- Matplotlib

## Project Structure

```text
Week1/
├── audio_analyzer.py
├── preprocessing.py
├── features.py
├── visualization.py
├── samples/
├── outputs/
└── Readme.md
```

## Module Responsibilities

| Module | Responsibility |
|--------|----------------|
| preprocessing.py | Audio loading, resampling, validation and silence removal |
| features.py | FFT, Mel-spectrogram, pitch estimation and acoustic statistics |
| visualization.py | Audio visualization and speaker comparison |
| audio_analyzer.py | Command-line interface and pipeline execution |

## Installation

Install the required dependencies from the repository root:

```bash
pip install -r requirements.txt
```

## Usage

### Analyze a single recording

```bash
python Week1/audio_analyzer.py Week1/samples/gayatri_mantra_test.wav --show
```

### Compare two speakers

Download and extract the BDL and SLT collections into the `data/` directory.

```bash
python Week1/audio_analyzer.py data/cmu_us_bdl_arctic/wav/arctic_a0001.wav data/cmu_us_slt_arctic/wav/arctic_a0001.wav --show
```

Generated plots are automatically saved in `Week1/outputs/`.

## Results

### Single Audio Analysis

![Single Audio Analysis](outputs/samples_gayatri_mantra_test_analysis.png)

### CMU ARCTIC Speaker Comparison

![Speaker Comparison](outputs/cmu_us_bdl_arctic_arctic_a0001_vs_cmu_us_slt_arctic_arctic_a0001_analysis.png)

The comparison includes:

- Time-domain waveforms
- Frequency-domain FFT spectra
- Mel-spectrograms
- Fundamental frequency contours

The program also reports duration, RMS amplitude, mean voiced fundamental frequency and spectral centroid for each recording.

## Conclusion

Week 1 establishes the audio preprocessing and feature extraction pipeline required for subsequent voice cloning experiments.

The modular implementation allows individual components to be reused in future stages of the project, including model inference, audio comparison and web application development.
