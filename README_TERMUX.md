# HER backend on Android (Termux)

Phase 1: FastAPI + SQLite + Groq, with a simulated emotion engine.
**Honesty note:** the emotions are numbers that decay over time and colour the tone of the replies. They are a simulation, not felt experience, and the prompt tells the model to say so if asked.

> Status: the code is tested on Linux (see the test results in the main README). **The steps below have not been run on a real Android device yet.** The riskiest step is installing `pydantic-core` (step 3). If something fails, send the error text.

## 1. Install Termux
Install Termux from **F-Droid** (the Play Store build is outdated).

## 2. System packages
```sh
pkg update && pkg upgrade
pkg install python git
termux-wake-lock          # keeps the phone from killing the server while the screen is off
```

## 3. Get the code and install dependencies
```sh
git clone <your-private-repo-url> her && cd her/backend      # or copy the folder with your file manager
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt \
  --extra-index-url https://termux-user-repository.github.io/pypi/
```
The extra index provides prebuilt Android wheels for packages that otherwise need Rust (`pydantic-core`, used by FastAPI).
If `pip` still tries to compile something, try `pkg install rust binutils` first, then repeat (the build can take 10+ minutes).
`numpy` may also want prebuilt help: `pkg install python-numpy` and create the venv with `--system-site-packages`.
(That package name and flag are from memory and unverified.)

Nothing here needs `chromadb`, `onnxruntime` or the `openai` SDK; those are the packages that fail on Termux.

## 4. Configure secrets (never in the code, never in git)
```sh
cp .env.example .env
chmod 600 .env
nano .env     # set LLM_API_KEY (free key from console.groq.com), APP_TOKEN (any long random string), HER_DB_PATH
mkdir -p ~/her-data      # and set HER_DB_PATH=/data/data/com.termux/files/home/her-data/her.db
```
`.env` is listed in `.gitignore`. Check before every push: `git status` must not list `.env` or `her.db`.
If a key ever ends up in git, revoke it in the Groq console and make a new one.

## 5. Run
```sh
uvicorn main:app --env-file .env --host 127.0.0.1 --port 8000
```
`127.0.0.1` means only apps on this phone can reach it. Do not use `0.0.0.0` unless you want other devices on your Wi-Fi to reach it, and then keep `APP_TOKEN` set.

## 6. Talk to it (second Termux session: swipe from the left edge, "New session")
```sh
cd her/backend && source .venv/bin/activate
export APP_TOKEN=<the same token>
python cli.py --user asa
```
Inside the chat: `/state` shows the simulated emotions, `/history` shows the last changes, `/quit` exits.

Or with curl:
```sh
curl -s localhost:8000/chat -H "X-App-Token: $APP_TOKEN" -H "Content-Type: application/json" \
  -d '{"message":"hi, my name is Asa","user_id":"asa"}'
curl -s localhost:8000/state/asa -H "X-App-Token: $APP_TOKEN"
curl -s localhost:8000/state/asa/history -H "X-App-Token: $APP_TOKEN"
```

## 7. Tests
```sh
python -m pytest -q
```

## Things to know
- **Battery optimisation:** Android may still stop Termux in the background. Set Termux to "Unrestricted" in Settings > Apps > Termux > Battery.
- **Backup:** everything lives in one SQLite file. Copy it while the server is stopped: `cp ~/her-data/her.db ~/storage/shared/her-backup.db` (run `termux-setup-storage` once first).
- **Groq free tier** is limited (about 30 requests/min and a daily token cap). Each chat turn now makes 2 LLM calls (emotion appraisal + reply), plus occasional background calls for facts and summaries.
- **Embedder:** the default `hash` embedder matches spelling and word overlap, not meaning. It catches repeated questions well but cannot tell a paraphrase from a different question on the same topic.
