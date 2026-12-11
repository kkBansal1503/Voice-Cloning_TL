# Voice-Cloning_TL
Firstly, how does voice cloning and speech synthesis work?
Voice cloning uses AI to extract a speaker's vocal 
characteristics from audio samples and then generate 
entirely new speech that sounds like that person.

How to build it:
I will use google colab as a virtual machine to run chatterbox AI, so i don't need to buy a API key plan or put pressure on my own computer's CPU. Using Chatterbox, I'll input voice samples, clone them, store them in google drive and write a registry function that checks stored voices before creating a new one.

Build order I'll follow:
1.Get generation working with one reference clip.
2.Add Drive storage and the hash-based registry.
3.Replace the hash check with embedding similarity.
4.Benchmark Hinglish quality and generation speed.
5.Add the UI last.
