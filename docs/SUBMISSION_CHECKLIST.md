# Submission checklist against the pass/fail audit

The competition disqualifies on any single failed item, before any scoring. Each
line below is one of the five checks, what satisfies it, and where it lives.

| # | Requirement (their words) | What satisfies it | Status |
|---|---|---|---|
| 1 | Kaggle Writeup | `writeup/WRITEUP.md`, title, subtitle, team, track | ready, needs pasting into a Kaggle Writeup |
| 2 | YouTube video, 10 min or less, public, two parts | Part 1 assembled from slides + narration; Part 2 the Yankee AI screen recording | blocked on narration audio + the 4-minute recording |
| 3 | Public code repository, no login | this repo, MIT licence, README with the results table | ready, needs pushing to a public remote |
| 4 | Vector database and original data, public | `dist/vaultrag_dataset.zip` (data, chunks, queries, base vectors, all results) and `dist/vaultrag_chroma_bge_small.zip` (the raw ChromaDB archive) | ready, needs a public host (Hugging Face or Drive) |
| 5 | Cover image in the Media Gallery | `figures/cover.png`, 16:9, 1429x804 | ready |

Also required, and easy to forget:

- **Track selection** on the writeup: Healthcare & Life Sciences.
- **Team**: 1–3 members. Registered as "Ai player", solo, high school.
- **ISODS website registration** in addition to Kaggle: done 21 Dec 2026.
- Every link must open without a login. Check them in a private window before submitting.

## Order of operations

1. Narration audio → assemble Part 1 → check it visually and for length.
2. Screen recording arrives → cut into Part 2 → final video under 10 minutes → upload to YouTube as **public** (not unlisted).
3. Push the repo to a public remote; confirm it opens in a private window.
4. Upload the two zips to a public dataset host; confirm the links open without a login.
5. Paste the writeup into Kaggle, attach the video link, the repo link, the dataset link, the cover image and the figures to the Media Gallery, select the track.
6. Submit before 31 March 2027, 23:59 UTC. A saved draft does not count.

## Claims audit, before submitting

Every number in the writeup traces to a file in `results/`. Before submitting,
re-run `make all` once and confirm the tables still match the JSON. If a number
moved, the writeup changes, not the JSON.
