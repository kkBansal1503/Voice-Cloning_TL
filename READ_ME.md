# Audio Signal Processing Starter

Repository skeleton for exploring voice recordings and audio feature extraction.

## Background: audio basics
Digital audio captures continuous sound waves by measuring air pressure variations at fixed intervals, known as the sampling rate (measured in Hz). At each sample, the wave's height represents its amplitude, which corresponds to perceived loudness, while the rate at which the wave oscillates determines its frequency, or pitch. Because raw waveforms only show how amplitude changes over time, we use spectrograms to reveal the hidden frequency content. A spectrogram acts as a visual heatmap that plots time on the x-axis, frequency on the y-axis, and uses color intensity to show the amplitude (loudness) of each frequency at any given moment.

## Project Structure
- `data/ref/`: Local directory for reference voice recordings (excluded from version control).
- `notebooks/`: Exploration and signal visualization notebooks.
