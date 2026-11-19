# Talk to Your Document — Project and Interview Guide

## 1. Interview pitch

> I built a Streamlit app that lets users ask follow-up questions about a PDF, CSV, Excel workbook, text file, or webpage. The app extracts text, splits it into chunks, embeds them with Nomic through Ollama, and indexes them in FAISS. When a user asks a question, LangChain can rewrite it using the conversation history, retrieves up to six relevant-looking chunks, and gives those excerpts to Llama 3.1 8B to generate an answer. The models can run on the same machine as the app, and users can export their chat as JSON.

**Problem and scope.** Users want to find and understand facts inside a source without manually searching through it. This is a one-source-at-a-time document Q&A prototype. It suits tasks such as asking about a résumé, looking up a clause in a text-based policy PDF, or explaining a passage on a public webpage. Spreadsheet answers use extracted text. Operations such as exact totals, joins, and comparisons across all rows need a separate structured query path.

## 2. Architecture and source map

| File | Responsibility and code landmarks |
| --- | --- |
| `app.py` | Streamlit UI, single-source session state, temp files, ingestion, FAISS, prompt and chain construction, chat, and export. Ingestion is around lines 22–53, chain setup 55–90, and Q&A/export 93–117. |
| `Type_Detection.py` | `file_type_detector(input_text)` routes standard extensions and HTTP(S) prefixes with string checks. An LLM classifies inputs that fall through. |
| `Load_Document.py` | `load_documents(file_type, file_path_or_url)` selects a loader and returns `loader.load()`. Unknown labels raise `ValueError`. |
| `Model_File.py` | `create_model()` constructs the `OllamaLLM` used for rewriting and answering, and for classification on the fallback path. |
| `requirements.txt`, `README.md` | Dependencies and setup notes. Runtime truth comes from the Python files. The README uses a different Llama tag and omits the embedding model pull. |
| `.gitignore`, `3.19` | Ignore rules cover Python caches, `.env`, logs, `3.19`, and PDFs. The standalone `3.19` file contains a pip status line and has no app role. |

```mermaid
flowchart TD
    S["Upload or URL"] --> L["Detect type and extract text"]
    L --> C["Split text and embed chunks"]
    C --> I["In-memory FAISS index"]
    Q["New question"] --> H{"Previous turns?"}
    H -->|Yes| R["Rewrite as a standalone question"]
    H -->|No| F["Embed query and retrieve up to 6 chunks"]
    R --> F
    I --> F
    F --> A["Join excerpts and generate answer"]
    A --> U["Display answer and update chat"]
    U --> X["Optional JSON export"]
```

### Ingestion and session lifecycle

1. `st.file_uploader` accepts one `.pdf`, `.csv`, `.xlsx`, or `.txt`. A separate field accepts a link. If both are present, the upload wins. The active source key is the upload's original filename or the stripped URL.
2. A changed key resets `st.session_state.qa_chain` and `chat_history`. The app builds a chain only when it has a source and the chain is empty. Streamlit reruns the script on interactions, and same-source reruns reuse the existing index and chain.
3. For an upload, the app writes bytes to a unique OS temp file with the original suffix using `NamedTemporaryFile(delete=False)`, then gives the loader that path. Detection uses the **original filename**. The URL branch supplies the stripped URL directly to detection and loading.
4. Detection strips and lowercases the input for matching. The order is `.pdf`, `.csv`, `.xlsx/.xls`, `.txt`, then HTTP(S). A URL ending in `.pdf` takes the PDF loader path, while the same URL with a query string after the suffix generally takes the webpage path. Choosing a loader and successfully fetching or parsing its input are separate. `.xls` is a detector match outside the upload allowlist.
5. On the fallback path, a system prompt specifies the five allowed labels and a human prompt carries the raw input. LCEL composes `prompt | llm | StrOutputParser()`. The code strips, uppercases, removes periods and quotes, and returns the first allowed label found as a substring. If none matches, it returns the cleaned label and the loader rejects it. This is zero-shot text classification and has no tool-calling loop.

| Label | Loader | What it provides |
| --- | --- | --- |
| `PDF` | `PyPDFLoader` | Extracts PDF text, typically page by page. Scanned PDFs need OCR for image-only text. |
| `CSV` | `CSVLoader` | Typically produces one document per row with column names and values rendered as text. |
| `EXCEL` | `UnstructuredExcelLoader` | Extracts workbook content through the Unstructured integration. The code supplies no custom sheet, cell, or formula handling. |
| `TEXT` | `TextLoader` | Loads plain text. The app supplies no explicit encoding or encoding fallback. |
| `LINK` | `WebBaseLoader` | Fetches and extracts text from HTML. The app supplies no browser rendering, login, or dedicated article extraction. |

A LangChain `Document` contains `page_content` and loader-supplied `metadata`, which may include a source path, URL, page, or row. `split_documents` carries metadata into chunks. The UI displays only the generated answer. For uploads, the loader sees a temporary path, so source citations should retain the original filename explicitly.

### Chunking, embeddings, and vector search

- **RAG** means retrieving source content at question time and adding it to the model prompt. Changing a source means rebuilding or switching its index. The model weights stay the same. Fine-tuning changes model weights and can help with task behavior or style, while a source index makes changing facts easier to retrieve and trace.
- **Chunking** uses `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)`. With the default length function, the units are characters. It tries larger separators first, then smaller ones as needed. Chunks can be shorter than 800, and the realized overlap depends on separators and boundaries. Overlap can preserve nearby context, but increases the amount of text indexed and can yield repetitive matches.
- **Embedding** turns text into a numerical vector so related wording can rank close together. `OllamaEmbeddings(model="nomic-embed-text")` embeds the chunks at ingestion and the query at retrieval. The app never hard-codes the vector dimension. Model choice and vector dimension must be consistent when reusing an index.
- **FAISS** is a similarity search library. LangChain's `FAISS.from_documents` builds the local index, an in-memory document store, and an index-position-to-document-ID mapping. The default index is `IndexFlatL2`, an exact scan over the indexed vectors using squared Euclidean distance. Lower distance ranks first. For unit vectors, squared L2 is `2 × (1 − cosine similarity)`, so L2 and cosine produce the same ranking. The app supplies no explicit normalization or metric override.
- **Top-k** is `k=6` with ordinary similarity search. The retriever can return fewer if the source has fewer chunks. It can still return weak matches for an unrelated question because there is no minimum relevance cutoff, metadata filter, or reranker. On a flat index, reducing `k` shrinks the context sent forward, while the distance comparisons still scan the whole index. With `N` vectors of dimension `d`, that scan does roughly `O(Nd)` distance work per query and vector storage grows as `O(Nd)`, plus chunk text and metadata.

### Query execution and the two chat histories

1. `qa_chain.invoke({"question": user_query})` reads past turns from `ConversationBufferMemory(memory_key="chat_history", return_messages=True)`.
2. With an empty history, the chain uses the original question. Once history exists, `LLMChain` sends the history and current question to Llama to produce a standalone search query. The custom rewrite prompt tells the model to keep a new broad topic such as skills, education, or achievements broad. It can still rewrite incorrectly.
3. The retriever embeds the resulting query and returns the closest chunks. `load_qa_chain(..., chain_type="stuff")` joins their text in software and inserts that text into `{context}`. By default the chain passes the rewritten question as `{question}` when a rewrite occurred. The answer prompt consumes context and question. Prior turns influence it through the rewrite.
4. The answer prompt asks the local Llama model to stick to the supplied text, avoid connecting unrelated sections, and use matching sections for broad résumé questions. There is no explicit unsupported-answer instruction, application-level score gate, or evidence check. An answer can still be incomplete, inaccurate, or influenced by retrieved text.
5. The chain's memory records the original user turn and final answer. Separately, the app appends `(user_query, answer)` to `st.session_state.chat_history` for display and optional export. The export is `chat_conversation.json`, an array of objects with `user` and `assistant` keys. There is no JSON import, document citation output, or cross-session recovery.

**Call count.** A normal first question uses one query-embedding operation and one generation call. A normal later turn adds one generation call for rewriting. Ingestion separately embeds the chunks, and unusual inputs may invoke the classifier. The final answer stage uses one call because `stuff` joins excerpts before generation. A map-reduce alternative would summarize chunks separately and merge the results, trading more calls and possible loss of detail for smaller individual inputs.

**Example conversation.** A résumé's Projects section says that QuickStay uses Clerk for OTP login, and an Achievements section lists a contest rank. After “What is QuickStay?”, the question “How does it handle login?” can be rewritten as “How does QuickStay handle login?” and retrieve the relevant project chunk. “What are the achievements?” is a topic shift and should search the broader résumé. The answer should attribute the contest rank to the candidate only if the retrieved text supports that attribution. These are intended behaviors, so both scenarios belong in evaluation.

## 3. Running and demonstrating the app

From the project directory, use a Python environment with compatible packages. The README suggests Python 3.10. Start Ollama and pull **both** model tags used in the code.

```bash
python -m pip install -r requirements.txt
ollama pull llama3.1:8b
ollama pull nomic-embed-text
ollama list
python -m streamlit run app.py
```

- The manifest lists Streamlit, LangChain, `langchain-ollama`, `langchain-community`, `faiss-cpu`, `openpyxl`, `unstructured[all-docs]`, `tqdm`, `charset-normalizer==3.3.0`, and `protobuf>=3.19`. The code also imports `langchain_classic`, `langchain_core`, and `langchain_text_splitters`. Check that those modules resolve and that `pypdf` is present for PDF loading. Pin a tested compatible environment and declare direct dependencies explicitly for reproducible setup.
- Connection errors warrant checking whether Ollama is running and reachable by the Streamlit process. A model-not-found error warrants checking both exact tags in `ollama list`. A browser connected to a remotely hosted Streamlit instance uploads to that server, where the Python process and its model connection run.
- `create_model()` passes `temperature=0.7` plus `frequency_penalty=0.5`, `presence_penalty=0.3`, and `max_tokens=1000`. With the installed `langchain-ollama` 1.1.0, those last three are not model fields and `num_predict` and `repeat_penalty` remain unset on the wrapper. Its documented settings for output length and repetition are `num_predict` and `repeat_penalty`. A lower temperature is worth testing for consistent factual Q&A.
- Demo with a small, text-based file. Ask a direct fact question, a pronoun follow-up, a new-topic question, and an out-of-source question. Export the chat, switch to a differently named source, and show the reset. For local files, inference can run offline after package and model setup. Webpage loading needs network access. Local execution avoids a hosted model's per-call fee, and compute, storage, and operational costs still apply.

## 4. Limitations, improvements, and future scope

All changes below are proposals. Prioritize reliable ingestion and answer grounding, then add multi-document and production features as the use case requires.

| Priority | Current behavior and why it matters | Proposed improvement |
| --- | --- | --- |
| First | A same-name replacement can reuse stale chunks and history. Clearing the inputs hides the chat but retains session state, so reselecting the same key may bring it back. The source switch also discards the previous conversation before the new index finishes building. | Key uploads by source type and content hash, give URLs explicit refresh semantics, provide a reset control, and commit a source change after successful ingestion. |
| First | Uploads use unique paths, but temp files remain on disk after parsing. Bad files, empty extraction, network failures, and unavailable models can interrupt processing without targeted recovery. | Clean up temp files in `finally`, validate file format, enforce practical limits, detect empty extraction before indexing, and show actionable per-stage errors. |
| First | Routing is based on strings. A URL's suffix may disagree with its actual content. Remote support depends on the selected loader, and web fetches originate from the app host. | Use deterministic validation with URL parsing and verified content types. Restrict fetch destinations in hosted deployments, validate redirects and responses, and set time and size limits. |
| First | Closest chunks may still be irrelevant. Broad questions can miss facts beyond six chunks. Final answers have no cited page, row, sheet, or excerpt and can confuse nearby facts. | Preserve source locators and stable chunk IDs, show evidence beside each answer, calibrate a relevance gate on labeled queries, and add a clear insufficient-evidence outcome. For broad summaries, consider section-level retrieval or staged aggregation. |
| First | Extracted content is included in the prompt and may contain instructions. The project has no production access controls, retention policy, or tenant-level controls. | Treat documents as untrusted data, isolate instructions from evidence, verify the output against evidence, and add access controls, per-user source permissions, and retention policies for a hosted service. |
| Next | Character boundaries can split headings, tables, and logical sections. Loader limitations include scans, layouts, spreadsheet structure, and dynamic web pages. | Add OCR where needed, use section-aware chunking and page or sheet/row metadata, and use Pandas/SQL over structured rows for verifiable totals and filters. |
| Next | Dense-only search can miss exact IDs, acronyms, dates, and names. Overlap can return near-duplicate candidates. Long prompt inputs reduce useful context. | Evaluate dense + BM25 hybrid retrieval, e.g. rank fusion followed by reranking or deduplication, then cap the prompt by tokens. Tune chunk size, overlap, and `k` on the relevant source types. |
| Next | History grows without a bound, adds an inference step, and can anchor the rewrite to the wrong topic. The code uses classic LangChain chain and memory APIs. | Use a bounded history or short summary plus recent turns, evaluate skipping rewrites for standalone questions, and migrate to explicit history-aware retrieval and document-combination components. |
| Later | The active FAISS index is held in memory within the session's chain. Restarting the process loses it. Different sessions can repeatedly embed the same source and share model compute resources. | Cache or persist authorized indexes by content hash, embedding model version, and splitter configuration. Local FAISS persistence can suit one process, while a persistent store such as pgvector can suit shared access. Load serialized indexes only from trusted storage. |
| Later | One active source per session and synchronous ingestion/generation limit team and multi-user use. The app contains no worker queue, throughput controls, or deployment configuration. | Add multi-file collections, source filters, auth, isolated retrieval, background ingestion jobs, quotas, and a measured CPU/GPU model-serving capacity. Use an approximate index if corpus size makes flat scans too costly. |

**Evaluation plan.** Make a small labeled set with direct facts, follow-ups, topic switches, exact IDs, multi-chunk questions, unanswerable questions, and tricky formats. Save the expected evidence for each answerable query. Measure **Recall@6** as the fraction of known relevant chunks returned, check answer correctness and whether each important claim is supported, and track false answers on unanswerable questions. Measure ingestion time and p50/p95 query latency separately, including first and later turns. Change one setting at a time. The repository contains no benchmark results or automated evaluation suite.

## 5. Interview cross-questions

| Interviewer asks | Answer in your own words |
| --- | --- |
| Why do you need both Nomic and Llama? | Nomic converts the text and the search query into comparable vectors. Llama rewrites questions and generates answers from retrieved text. Ollama serves both models. |
| Why LangChain? What did you write? | LangChain supplies loaders, embedding and retriever adapters, prompts, and memory. The project code wires them together, implements routing and Streamlit lifecycle, and defines the rewrite and answer prompts. |
| Why FAISS for this project? | It gives the prototype an in-process vector index without a separate database service. I would choose a persistent, permission-aware store if the app needed durable shared collections. |
| Why 800/100 and six results? Are they optimal? | They are starting settings from the code. Smaller chunks give narrower excerpts, larger chunks preserve surrounding detail, and overlap can help boundary cases. Increasing the number retrieved can improve coverage and increase prompt size and distraction. I would tune these with labeled questions. |
| What does FAISS actually return? | The index ranks vector IDs by distance. LangChain maps those IDs back to original chunk text and metadata. Low distance is a retrieval signal, and the answer still needs evidence. |
| What happens if the evidence is absent or spread across many pages? | The nearest six chunks can omit key evidence or be irrelevant. The model may still answer. I would evaluate broader retrieval, add a relevance gate, and return an insufficient-evidence response when appropriate. |
| Is chat history part of the FAISS index? | The index contains document chunks. LangChain's buffer provides previous turns to the question rewriter, and Streamlit stores a separate copy for display and download. |
| Is the model called for normal file-type detection? | Standard suffixes and HTTP(S) links take a deterministic path. The zero-shot LLM classifier is a fallback for unmatched inputs. |
| Can users upload two files with the same name? | The uploader takes one file at a time. Replacing it with another file of the same name can leave the first file's chain in use. The filename-based source key should incorporate content identity. |
| Can it reliably sum sales from a 10,000-row workbook? | It reads extracted excerpts, so retrieval can omit rows. Use structured computation over validated rows for the exact total and use the LLM to explain it. |
| Why might a factually correct PDF answer still be wrong for the user's question? | The retriever may return a nearby but unrelated passage, or the rewrite may resolve a pronoun or topic incorrectly. Inspect the standalone question and retrieved text before debugging the generation. |
| How would you prevent identical files from being re-embedded? | Cache authorized indexes by file-content hash and index configuration. When the embedding model or chunking changes, build a new version. |
| Can multiple users use it? | Sessions can hold separate chains and histories, and uploads use unique temp paths. Shared compute, disk usage, and memory can still limit capacity. The code has no multi-tenant authorization or capacity tests. |
| How would you show the system improved? | Compare retrieval recall, claim support, and unanswerable-query behavior on fixed labeled examples, and report ingestion and per-turn latency separately. |
| Why would you ever use BM25 alongside vector search? | BM25 rewards exact terms such as invoice IDs, while semantic search can find paraphrases. I would use both when the test set includes both query types. |

**Claims you can defend from the code.** Local-model RAG, one active source, five loader paths, history-aware question rewriting, FAISS top-six retrieval, Streamlit chat, and JSON export. Claims about model accuracy, latency, scale, deployment, or security guarantees require separate evidence.

## 6. Prompt to paste when attaching this guide to ChatGPT

> Teach me this project for an SDE interview. Use this guide as the source of truth about the code. Start with the product problem and a 60-second explanation. Then teach one topic at a time in simple language, using the résumé example and mentioning the relevant files and functions. Trace the first question and a follow-up, including what the retriever and the final LLM actually receive. After each topic, ask me one interview cross-question and wait for my answer. Cover FAISS, LangChain, session state, failure cases, and how I would evaluate and improve the system. Label proposals as future work and ask me for code if a detail is missing. End with a mock interview after we finish the topics.

## References

- [FAISS distance metrics](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances) and [LangChain's FAISS wrapper](https://github.com/langchain-ai/langchain-community/blob/main/libs/community/langchain_community/vectorstores/faiss.py)
- [LangChain conversational retrieval](https://reference.langchain.com/python/langchain-classic/chains/conversational_retrieval/base/ConversationalRetrievalChain)
- [Ollama LLM wrapper settings](https://reference.langchain.com/python/langchain-ollama/llms/OllamaLLM)
- [Llama 3.1 8B](https://ollama.com/library/llama3.1:8b) and [Nomic text embeddings](https://ollama.com/library/nomic-embed-text)

