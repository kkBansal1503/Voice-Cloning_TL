---
title: Voice Cloning Studio
emoji: 🎙️
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Model server for the Voice Cloning Studio web app
---

# Voice Cloning Studio: model server

This Space runs the cloning model (Chatterbox by Resemble AI, MIT licence) behind the Voice Cloning Studio web page, which is hosted separately on Vercel. Opening this Space directly also shows the full page.

Public safeguards switched on here:
- an uploaded or recorded voice is cloned only after the speaker reads a random phrase aloud and the studio matches the words and the voice; the example voices are published research recordings (CMU ARCTIC);
- each visitor may make 5 clones per hour, and at most 2 requests wait for the model;
- every clone carries an AudioSeal watermark and is tagged as AI-generated; recordings are deleted after the clone is made and clones after an hour.

Free CPU hardware: a clone of one or two sentences takes about one to three minutes, and the Space sleeps when unused, so the first visit after a pause waits for it to wake up and load the model.

Source: https://github.com/gautamhardik/Voice-Cloning_TL
