# Publishing and submitting

Nothing here has been done. These are the exact steps, for the account owner to
run. Nothing is pushed, uploaded or submitted by the build.

## 1. The repository

The repo is clean: 60 tracked files, 2.1 MB, no data blobs, no secrets, no
absolute paths, single commit. To publish it under the team's GitHub account:

```bash
cd vaultrag
git remote add origin https://github.com/<account>/vaultrag.git
git branch -M main
git push -u origin main
```

Then open `https://github.com/<account>/vaultrag` **in a private window** and
confirm it loads without a login. That is the pass/fail check.

## 2. The dataset and the vector database

Two artefacts, both already built:

| File | Size | What it is |
|---|---|---|
| `dist/vaultrag_dataset.zip` | 22.7 MB | original data, chunks, queries, base vectors, every result file |
| `dist/vaultrag_chroma_bge_small.zip` | 36.1 MB | the raw ChromaDB archive, ready for Yankee AI's Import |

Recommended host: a public Hugging Face dataset repo, because it needs no
account-specific link sharing and opens without a login. Either way:

1. Create the repository or folder.
2. Upload both zips **and** the README files from `dist/dataset/README.md` and
   `dist/chroma/README.md`.
3. Open every link in a private window and confirm no login is asked for.

If a Hugging Face account is not available, Google Drive works, but the sharing
must be set to "anyone with the link" and then verified in a private window,
because a Drive link that asks for permission fails the audit.

## 3. The video

Upload `video/vaultrag_final.mp4` to YouTube. It must be **public**, not
unlisted, and it must not be age-restricted or made for kids, because the judges
have to open it without a login.

## 4. The Kaggle writeup

Paste `writeup/KAGGLE_WRITEUP.md` into a new Kaggle Writeup. The form expects:

- **Title and subtitle**: the first two lines of the file.
- **Track**: Healthcare & Life Sciences.
- **Team**: Ai player, solo, high school category.
- **Project Links**: the repository URL.
- **Datasets**: the dataset URL.
- **Media Gallery**: the video link, the cover image, and the four figures.
- **Submit**: a saved draft does not count. The deadline is 31 March 2027,
  23:59 UTC.

## 5. Final check before submitting

Open all four links in a private window, one after the other. If any one of them
asks for a login, the submission fails the audit regardless of the content.
