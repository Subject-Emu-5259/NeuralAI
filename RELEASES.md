# NeuralAI Releases

How NeuralAI versions its public, user-facing surfaces — and what is live.

## Tagging rule

- Public / user-facing NeuralAI surfaces get GitHub release tags: the
  Workspace desktop app, site and gateway milestones, and model releases.
- A tag points at code or docs that actually match the release it names.
  We do not tag a production version onto a stale tree.
- Internal infrastructure, unreleased research, and anything not yet
  public stay private and untagged. No secrets, keys, or private
  operational detail ever go in a tag or release note.
- Tag naming: `<surface>-<version>` (for example `nae1-v19`,
  `workspace-v1.0.78`, `www-v172`), with a dated milestone tag
  (`prod-2026-12-13`) when several surfaces ship together.
- Release notes state what shipped, what the honest limits are, and
  nothing we cannot prove. No invented traction numbers.

## Production baseline — December 30, 2026

Live in production as of Dec 30, 2026:

| Surface | Version |
| --- | --- |
| Nae 1 Flash | v20 (serving since 2026-12-29; identity/limits 16/16, Golden-80 72, call 77, grounded 67, held-out PPL 23.8769) |
| Nae 2 Vision | patch1 (live build; Pro and Scale plans) |
| Nae 3 Pro | live, internal eval 123/164 (Pro and Scale plans) |
| Nae 3 Lite | live, internal eval 77/164 |
| Nae 3 Mini | local only, internal eval 73/164 |
| Nano Vision / Nano Search | live in existing plans |
| Nano Speech / Nano Chat | coming soon — not live yet |
| Workspace desktop | 1.0.101 |
| NeuralCode | 0.4.41 |

The December 13, 2026 baseline below is kept as history and no longer
describes what is live.

## Production baseline — December 13, 2026 (historical)

Live in production as of Dec 13, 2026:

| Surface | Version |
| --- | --- |
| Website (www) | v172 |
| Chat | v15 |
| Settings | v13 |
| Admin | v14 |
| Twin | v9 |
| Workspace desktop | 1.0.78 via OTA (installer DMG still 1.0.77) |
| API gateway | Worker v59 |
| Nae 1 Flash | v19 |
| Nae 2 Vision | patch 1 |
| Nae 3 Pro | bracket-balance guard live |

Shipped and live in this milestone:

- **Voice** — text-to-speech co-hosted with Nae 1 serving.
- **Credits** — credit-based usage metering.
- **Responses API** — OpenAI-compatible Responses endpoint alongside
  chat completions.
- **Tool calling** and **real streaming** responses.
- **Gifting / referral** flows.
- **Admin analytics** for back-office operations.
- **Models:** Nae 1 is pretrained from scratch by NeuralAI — our own
  architecture, tokenizer, training data, and weights. Nae 2 and Nae 3
  are trained in-house by NeuralAI. Nae 3's serving stack includes a
  bracket-balance guard that recovers malformed code output at
  generation time.

Honest limits:

- Nae 1 is a small model by design (most capability per GB stored and
  per dollar served); it will not match frontier-scale models on hard
  reasoning, and deterministic layers handle things like time, date,
  and arithmetic so the model does not have to guess them.
- The desktop installer (DMG 1.0.77) lags the OTA channel (1.0.78);
  existing installs update over the air.
- This repository's model card still describes SFT v17 (the release
  current when the card was last refreshed, Nov 13, 2026). Production
  serving is Nae 1 v19; the card refresh to v19 is pending, and no
  v19 tag will be placed on this repo until its contents match.
  The serving code that matches production lives in the
  `nae1-inference` repository.

## Earlier releases

- **Nae 1 SFT v17** — serving from Nov 11, 2026; documented in this
  repo's model card (`README.md` / `MODEL_CARD.md`).
- **Nae 1 SFT v13.2** — previous assistant release, documented in the
  model card history.
