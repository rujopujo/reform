# ReForm web app

The phone-first frontend for ReForm, built with Next.js. Both classifiers run in the browser with
TensorFlow.js, so identifying an item works offline and the photo is never uploaded. The recycler
finder searches the CPCB list on the device, so the user's location stays on the phone too.

## Run locally

```bash
npm install
npm run dev
```

Open http://localhost:3000.

## Data and models

`public/models/` and `public/data/` are generated from the main project. After retraining,
exporting to TF.js or recalibrating, refresh them from the repository root:

```bash
python scripts/build_web_bundle.py
```

## Connecting the Python API (optional)

Resin-code reading (EasyOCR) and the shared impact dashboard need the FastAPI server in `src/server.py`.
Set its origin at build time:

```bash
NEXT_PUBLIC_API_URL=https://your-space.hf.space npm run build
```

Without it, the app still identifies items, gives handling advice, finds recyclers and keeps a
personal impact log on the device.

## Deploying

Deployed on Vercel with `web` as the project's root directory. No server-side code runs on Vercel:
every page is static.
