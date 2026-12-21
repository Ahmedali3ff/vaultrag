# Video narration script (target: Part 1 about 6 minutes, Part 2 about 3)

Voice direction: English, male, mid-twenties, calm and precise, a little warm, no
hype. Technical audience. Slight lift on numbers, short pauses between sections.

## Part 1 - The vector database

### S1 - hook
Every privacy-first AI product makes the same promise: your documents never leave
your machine. Almost none of them measure it. This is a project that does. It
builds a local vector database for a local AI assistant, and then attacks its own
database to find out what it actually leaks.

### S2 - two claims
Two claims hide inside "your data stays local". The first is about the network:
that no document ever leaves the machine, not in a query, not in a log, not in an
anonymous statistic. The second is about the disk: that even if someone copies the
database file, they do not get the documents back. The first is easy to test and
almost never tested. The second is usually false, because an embedding is not
anonymous. It is a lossy copy of the text, and it can be inverted.

### S3 - architecture
Here is the system. A public medical corpus, chunked, embedded on the CPU, then
optionally protected with a per-vault rotation, and stored in ChromaDB. On the
right, Yankee AI runs in guest mode with a local model and reaches the vault
either through a search endpoint or by importing the database directly. Nothing
in this picture crosses a network boundary.

### S4 - corpus
The corpus is PubMedQA: one thousand expert-labelled medical questions, each
shipped with the abstract paragraphs that answer it. Those paragraphs are free
gold labels, three thousand three hundred and forty-eight of them. Then we add
real PubMed abstracts that answer nothing, as distractors, so recall measures
retrieval and not lookup. Four thousand five hundred documents, twelve thousand
seven hundred chunks, about fifty words each.

### S5 - embedding and index
Embeddings run through FastEmbed on the CPU with BGE Small, three hundred and
eighty-four dimensions. That model is not arbitrary: it is one of the three
embedding models Yankee AI itself supports, so an exported collection is
immediately queryable inside the app. The index is ChromaDB, cosine distance, and
the whole vault is fifty-nine megabytes on disk.

### S6 - retrieval
Retrieval on the thousand questions: Recall at ten, zero point seven nine. Mean
reciprocal rank, zero point nine eight. NDCG at ten, zero point eight one. Mean
query latency, zero point six six milliseconds. That is the baseline that every
privacy setting has to be compared against.

### S7 - attack
Now the part that matters. We take the database file, hand it to an attacker who
has the public embedding model and public text, but not our key and not our
documents. They train a linear inversion from vectors back to words, and we score
how much of a held-out document's text comes back. On a plain ChromaDB vault,
twenty-six point six percent of the content words come back. With the rotation
on, four point nine percent. And retrieval is unchanged, because a rotation
preserves every distance. That is the good news.

### S8 - breaking point
Here is the honest part. Rotation is obfuscation, not encryption. Give the
attacker aligned pairs, a document and its stored vector, and they can fit the
map and undo it. Five pairs gets them to six point seven percent. A hundred pairs,
twenty percent. Two hundred and fifty pairs, twenty-five percent, which is the
unprotected baseline. So the claim is narrow: rotation raises the cost of
inversion from anyone with the model to someone holding a few hundred documents.

### S9 - negative results
Two things did not work, and they are in the paper. Adding noise changed recovery
by less than a percentage point at every level retrieval could tolerate, and by
five percent noise it had cost fifteen points of recall. Quantization to int8
halved storage and changed nothing about leakage. The only lever that was free was
the rotation.

### S10 - egress
And the network claim. An audit hook records every socket connect, DNS lookup and
URL open during a full ingest and query cycle. Zero. The same hook catches three
events on a positive control, a real HTTPS request, so a clean run means the
instrument works. Nothing left the machine.

## Part 2 - Yankee AI integration
Recorded on the user's machine: install, one script, one library endpoint, three
questions. Narration to be written against the actual recording.
