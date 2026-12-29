# Putting the demo online

These steps put the app on Vercel's free plan. Visitors only need the link, not an API key.

1. **Make the project.** On [vercel.com/new](https://vercel.com/new), sign in with GitHub and import this repository. Before
   you press Deploy, add two environment variables:
   - `GEMINI_API_KEY`: your key. Use one from a Google project without billing, so it can't cost anything.
   - `VERCEL_SUPPORT_LARGE_FUNCTIONS`: `1`. The app with its model is about 700 MB, and the normal limit is 500 MB.

   The first deployment fails with "No model yet". That is expected, because the storage can only be added afterwards.
2. **Add the model.** In the project's Storage tab, create a **Blob** store with **private** access and connect it to the
   project. Upload `models/risk.onnx` to it, and keep the name `risk.onnx`.
3. **Add the database.** In the same tab, create an **Upstash Redis** database on the free plan and connect it to the project.
4. **Deploy again.** In the Deployments tab, open the menu of the failed deployment and choose Redeploy.

After that, every change merged into `main` goes online by itself. Other branches don't, because each build downloads the
model and the free plan allows 10 GB of that a month, which is about 20 builds.

## What is different online

- **Every visitor gets a private demo.** A cookie holds a random id, and the orders, chats and store page belong to that id.
  It is deleted a day after the last visit.
- **Messages are limited** to 40 a day per internet address and 400 a day in total. See [app/limits.py](app/limits.py).
- **The chat is off for visitors in the EU, Iceland, Liechtenstein, Norway, Switzerland and the UK.** [Google's
  terms](https://ai.google.dev/gemini-api/terms) require a paid Gemini key for them. With a paid key, set `GEMINI_PAID` to `on`.
- **The first visit after a quiet spell is slower,** because the model has to load.
