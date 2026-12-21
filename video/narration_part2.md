# Part 2 narration script (target: about 3 minutes)

Same voice as Part 1: English, male, mid-twenties, calm and precise, no hype.

Honesty rule for this part, stated once and then respected: this is the vault and
its two interfaces, recorded on the machine that built it. It is not a recording
of Yankee AI's window, and the narration says so.

### T1 - what this is
Part two. Yankee AI runs on Windows, and I am not going to show you an application
window I cannot run. So here is the exact interface it calls, exercised directly on
this machine. Same contract, same code path, same vault.

### T2 - the service
The vault is a local service. It opens the Chroma database, loads the embedding
model, and reports what it holds: twelve thousand seven hundred and fifty-three
vectors, three hundred and eighty-four dimensions, cosine distance. The address is
localhost. There is no cloud endpoint anywhere in this picture.

### T3 - three real questions
Three real questions. The first is the one from the paper: does mitochondrial
remodelling happen during programmed cell death in plants. Top passage scores zero
point seven nine, and it is the paragraph about mitochondrial dynamics and
MitoTracker staining. Second: what predicts mortality in patients with sepsis.
Zero point seven six, a passage about severe complications in high-risk patients.
Third: statins and delirium after cardiac surgery. Zero point eight. These are the
passages that would be handed to the model, and each query came back in under a
millisecond.

### T4 - the agent path
Yankee AI can also use the vault as an agent tool over MCP. This is a real tool
call: the model asks for sepsis mortality predictors, the vault returns one passage
with its score. That is the agent deciding to look something up, not a fixed
pipeline.

### T5 - the second path, and the honest caveat
And the second integration path, for when the service is not running at all: the
exported Chroma archive. Unzip it, point a fresh Chroma client at the folder, and
it opens as a collection with all twelve thousand seven hundred and fifty-three
vectors and their metadata intact. That is the file Yankee AI imports. To be
precise about what you have just watched: this is the vault and its two interfaces,
recorded on the machine that built it. It is not a recording of Yankee AI's window,
and I am not going to pretend that it is.
