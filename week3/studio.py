"""Start the Voice Cloning Studio.

    pip install -e .                  # once, from the repo root
    python week3/studio.py            # the web app: open http://127.0.0.1:8000
    python week3/studio.py --gradio   # the earlier Gradio studio: http://127.0.0.1:7860

The web app is the front end in voiceclone/webapp, served by the API in voiceclone/api.py.
"""
import os
import sys

if __name__ == "__main__":
    # STUDIO_HOST=0.0.0.0 inside a container; the default keeps the studio private to this computer.
    host = os.environ.get("STUDIO_HOST", "127.0.0.1")
    if "--gradio" in sys.argv:
        from voiceclone.app import MAX_UPLOAD, create_app
        create_app().launch(server_name=host, server_port=7860, max_file_size=MAX_UPLOAD)
    else:
        import uvicorn
        uvicorn.run("voiceclone.api:app", host=host, port=int(os.environ.get("STUDIO_PORT", "8000")), workers=1)
