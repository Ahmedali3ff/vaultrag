# Connecting VaultRAG to Yankee AI

Everything here is local. No account, no API key, no payment.

## What you need once

1. **Python 3.10 or newer.** Install from python.org and tick **Add Python to PATH** during setup. Check it worked: open PowerShell and run `python --version`.
2. **Yankee AI Desktop.** Download `YankeeAI_1.0.5_x64_en-US.msi` from the releases page of `github.com/isods/yankeeai` and install it. If Windows shows "Windows protected your PC", click **More info → Run anyway** (the installer is unsigned, which the official guide also says).
3. **A local model inside Yankee AI.** Open Yankee AI → **Tools → Model Browser** → pick a model marked compatible with your PC (for 8 GB of RAM, a 2B–4B model such as `gemma` at Q4_K_M) → **Pull**. Then set it in **Settings → Models & Retrieval → Chat model**.

## Build the vault (once, about 5 minutes)

1. Open the `vaultrag` folder.
2. Right-click `scripts/setup_windows.ps1` → **Run with PowerShell**. If PowerShell refuses to run scripts, open PowerShell in that folder and run:
   `powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1`
3. Wait. It prints five numbered steps and ends with "Done. The vault is built."

## Run the demo

1. Right-click `scripts/start_vault.ps1` → **Run with PowerShell**. Leave the window open. A browser tab opens showing `{"status": "ok", "vectors": 12753, ...}`.
2. Open Yankee AI.
3. Click the **bookshelf icon** at the top right of the chat.
4. Click **+ Add Library** and fill in:
   - **Name:** `VaultRAG`
   - **Endpoint URL:** `http://127.0.0.1:8765/search`
   - **Bearer API Key:** leave empty
5. Click **+ Add Library**, then close the dialog. The library chip appears above the message box.
6. Ask a question such as:
   - *"Does mitochondrial remodelling happen during programmed cell death in plants?"*
   - *"What predicts mortality in patients with sepsis?"*
   - *"Do statins reduce delirium after cardiac surgery?"*
   The answer comes back with citations drawn from the vault, and the local model writes it. Nothing was sent anywhere.

## The second integration path (no service needed)

`dist/vaultrag_chroma_bge_small.zip` is a raw ChromaDB archive.

1. Yankee AI → **My Files** (folder icon) → **Collections** → **Import**.
2. Choose the zip.
3. When it asks for the embedding model, pick **BGE Small (English)**. It must be that model, because the vectors were built with it.
4. Click **Chat with collection**.

## If something fails

- `python` not found → reinstall Python with **Add Python to PATH** ticked.
- `Activate.ps1 cannot be loaded` → run `powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1`.
- The library returns nothing → check the vault window is still open and shows `"status": "ok"`.
- Model download is slow → it is a one-time 67 MB download for the embedder plus your chosen chat model.
