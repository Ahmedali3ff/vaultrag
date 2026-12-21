# The four minutes of screen recording

You do not appear on camera and you do not need a microphone. The narration is
added afterwards. You are only capturing what happens on screen.

## Before you record (once)

1. Install **Yankee AI** (`YankeeAI_1.0.5_x64_en-US.msi` from the releases page of `github.com/isods/yankeeai`; on the SmartScreen warning click **More info → Run anyway**).
2. In Yankee AI: **Tools → Model Browser**, download a model your laptop can run (2B–4B at Q4_K_M is fine), then set it in **Settings → Models & Retrieval → Chat model**.
3. In the `vaultrag` folder: right-click `scripts/setup_windows.ps1` → **Run with PowerShell**. Wait for "Done. The vault is built."
4. Right-click `scripts/start_vault.ps1` → **Run with PowerShell**, and leave that window open. A browser tab should open showing `"status": "ok"`.
5. Do one practice run of the steps below without recording. If a question returns nothing, tell me before recording.

## Recording

1. Press **Win + Alt + R** (Windows built-in recorder). A small bar appears. It is recording.
2. Wait two seconds.
3. Switch to Yankee AI. Click the **bookshelf icon** at the top right of the chat.
4. Click **+ Add Library**. Type:
   - Name: `VaultRAG`
   - Endpoint URL: `http://127.0.0.1:8765/search`
   - Bearer API Key: leave empty
   Click **+ Add Library**, then close the dialog.
5. In the chat box, type this question slowly enough to read, and send it:
   `Does mitochondrial remodelling happen during programmed cell death in plants?`
   Wait for the whole answer.
6. Ask a second one:
   `What predicts mortality in patients with sepsis?`
   Wait for the whole answer.
7. Click the **vault window** (the PowerShell one) so the camera sees `"status": "ok"` and the vector count, then switch back.
8. Press **Win + Alt + R** again to stop.
9. The file is saved to `Videos\Captures`. Send that file back in the app chat.

Total: about four minutes. If the model is slow, that is fine, leave it running;
I can cut the wait out.

## If something goes wrong on camera

Stop, fix it, start again. Nothing is lost. I only need one clean take of steps
3 to 6.
