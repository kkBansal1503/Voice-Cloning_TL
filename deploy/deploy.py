"""Assemble the two deployments from the repository.

    python deploy/deploy.py vercel showcase            -> deploy_out/vercel (static page, no model server: examples only)
    python deploy/deploy.py vercel <model-server-url>   -> deploy_out/vercel (static page; then: vercel deploy deploy_out/vercel --prod)
    python deploy/deploy.py space                      -> deploy_out/space  (then: hf upload <user>/<space> deploy_out/space . --repo-type space)

The page is voiceclone/webapp with its address meta tag pointing at the model server.
The Space is the package, the example clips, requirements and deploy/huggingface/*.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "deploy_out"


def vercel(api_url):
    out = BUILD / "vercel"
    for child in (out.iterdir() if out.exists() else []):       # keep .vercel (the link to the Vercel project)
        if child.name != ".vercel":
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    shutil.copytree(ROOT / "voiceclone" / "webapp", out / "static")
    html = (out / "static" / "index.html").read_text(encoding="utf-8")
    tag = '<meta name="voiceclone-api" content="">'
    assert tag in html
    (out / "index.html").write_text(html.replace(tag, f'<meta name="voiceclone-api" content="{api_url.rstrip("/")}">'), encoding="utf-8")
    (out / "static" / "index.html").unlink()
    if api_url == "showcase":                     # no server: ship the example clips and a fixed config
        sys.path.insert(0, str(ROOT))
        from voiceclone import web
        audio = ROOT / "site" / "assets" / "audio"
        (out / "static" / "samples").mkdir(parents=True)
        cfg = {"max_text_chars": 400, "require_spoken_consent": False, "samples": [], "pairs": [], "model": "Chatterbox",
               "license_url": "https://github.com/resemble-ai/chatterbox/blob/master/LICENSE", "scale": {"same": 0.679, "different": 0.092},
               "models_loaded": False}
        for s, label in web.SAMPLES.items():
            names = [f"{s}_reference.mp3", f"{s}_real.mp3", f"{s}_chatterbox.mp3"]
            if all((audio / n).exists() for n in names):
                for n in names:
                    shutil.copy(audio / n, out / "static" / "samples" / n)
                cfg["samples"].append({"id": s, "label": label, "url": f"/static/samples/{s}_reference.mp3"})
                cfg["pairs"].append({"id": s, "label": label, "real": f"/static/samples/{s}_real.mp3", "clone": f"/static/samples/{s}_chatterbox.mp3"})
        (out / "static" / "showcase.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    cache = [{"key": "Cache-Control", "value": "public, max-age=3600"}]
    settings = {"cleanUrls": True, "headers": [{"source": "/static/(.*)", "headers": cache}]}
    (out / "vercel.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return out


def space():
    out = BUILD / "space"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for name in ["requirements.txt", "pyproject.toml", "LICENSE"]:
        shutil.copy(ROOT / name, out / name)
    shutil.copy(ROOT / "deploy" / "huggingface" / "Dockerfile", out / "Dockerfile")
    shutil.copy(ROOT / "deploy" / "huggingface" / "README.md", out / "README.md")
    shutil.copytree(ROOT / "voiceclone", out / "voiceclone", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "site" / "assets" / "audio", out / "site" / "assets" / "audio")
    return out


if __name__ == "__main__":
    what = sys.argv[1]
    print(vercel(sys.argv[2]) if what == "vercel" else space())
