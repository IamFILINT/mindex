# Mindex: Long-Term Knowledge-Centric Cognitive Architecture

> **Document type:** Research-backed architecture and implementation roadmap  
> **Status:** Proposed target architecture; not a description of currently implemented capabilities  
> **Repository baseline reviewed:** 2026-12-30  
> **Baseline branch:** main  
> **Baseline commit:** 25eac69bb1a6f08ce7a6909f8d1e084c2c7a6db2  
> **Intended use:** Begin applying this roadmap after the currently active model-strengthening milestones have been completed, evaluated, and frozen as a reproducible baseline.

---

## 0. Executive Summary

Mindex should evolve into a **knowledge-centric cognitive decision system**: a compact, independently developed model that learns how to interpret state, reason over evidence, decide what information is missing, choose actions, and produce typed outputs, while a separately maintained and continuously extensible knowledge system supplies domain knowledge.

The central design principle is:

> **The model learns how to think. The knowledge system provides what to think about. The runtime determines what can safely be done.**

This is not a proposal to build another general-purpose conversational language model, nor is it simply a conventional Retrieval-Augmented Generation (RAG) chatbot. The intended system is action-oriented. It should be able to read and study external material, construct durable representations of that material, retrieve and compare evidence, make bounded decisions, plan multi-step work, invoke validated tools through a separate runtime, inspect outcomes, and improve from verified feedback.

The architecture deliberately separates three concerns:

1. **Parametric capability:** the model's learned ability to understand inputs, represent state, compare alternatives, infer, estimate uncertainty, plan, and select structured actions.
2. **External knowledge:** source documents, extracted claims, concepts, relationships, indexes, provenance, revisions, and evidence. This knowledge can grow without retraining the entire model.
3. **Execution authority:** a deterministic runtime that validates proposed actions, enforces permissions, executes tools, records observations, and prevents model output from becoming unrestricted system authority.

The current Mindex repository is a small, CPU-oriented Rust implementation with a Transformer-style encoder, typed decision heads, a tokenizer, an MLM training path, supervised decision training, file-based model pieces, a CLI, and GitHub Actions. It is a useful experimental foundation. It is not yet a general reasoning system, a document-reading system, a knowledge base, a general tool caller, a planner, or an autonomous agent runtime.

The first objective is therefore not to implement every target component immediately. It is to preserve the current working model, finish the active model-strengthening milestones, establish a reproducible capability baseline, and then introduce the architecture incrementally behind explicit evaluation gates.

### 0.1 The intended product identity

Mindex is best described as a **hybrid cognitive architecture with a living external knowledge system and a constrained action runtime**.

The model itself should remain a first-class, independently testable artifact. The knowledge platform and the action runtime should be separate components that can evolve without forcing changes to the model's internal representation every time a database, search engine, browser adapter, or tool changes.

### 0.2 What success looks like

A mature Mindex deployment should be able to receive a task such as:

- Investigate why a software service is failing.
- Read a collection of technical manuals and identify the applicable procedure.
- Compare several conflicting policy documents.
- Find the evidence needed to answer a question.
- Decide whether the available evidence is sufficient.
- Select an appropriate operation and construct its arguments.
- Ask for human approval when an operation is consequential.
- Execute the approved operation through a restricted tool.
- Inspect the result and decide whether the goal was achieved.
- Record the outcome and use verified feedback to improve future performance.

The system should not need to memorize every manual, API specification, or domain fact in its weights. It should learn robust procedures for understanding and using external knowledge.

---

## 1. Scope, Terminology, and Architectural Boundaries

### 1.1 Core terminology

| Term | Meaning in this document |
|---|---|
| Cognitive Core | The trained Mindex model and its learned inference components. |
| State | A structured representation of the current task, environment, observations, and relevant context. |
| Knowledge System | The external system that stores original sources, extracted information, indexes, relationships, and provenance. |
| Evidence | A source-grounded passage, record, claim, observation, or result relevant to a decision. |
| Memory | Persistent information about the current task, past episodes, stable facts, or reusable procedures. |
| Retrieval Policy | The model/runtime capability that decides what information should be retrieved and how. |
| Action | A typed request to perform one operation in an external environment. |
| Tool | A capability exposed by the runtime, such as reading a file or querying a database. |
| Agent Runtime | The orchestration layer that connects model inference, retrieval, validation, execution, and observations. |
| Model Harness | The standardized interface for loading, configuring, running, and inspecting the model. |
| Training Harness | The reproducible environment for datasets, training, checkpoints, evaluation, and regression testing. |
| Evidence Provenance | A record of where information came from, how it was transformed, and which versions were used. |

### 1.2 What Mindex is not intended to become

The architecture does not require Mindex to:

- Generate unrestricted natural-language responses as its primary capability.
- Store all world knowledge in model parameters.
- Re-train the Cognitive Core every time a book or document is added.
- Execute shell commands merely because a model emitted a string that resembles a command.
- Trust every retrieved document or every human contribution.
- Treat a confidence score as a guarantee of correctness.
- Replace a database, search engine, operating system, or authorization system.
- Depend on one particular vector database, graph database, model size, or agent framework.
- Reproduce the complete architecture of Laya, Vega, ReAct, Toolformer, or any other research project.

Natural-language generation may be added as an optional output capability where a product requires it. It must not be confused with the central cognitive and action capabilities.

### 1.3 Three independent release artifacts

The project should eventually publish and version three independently testable artifacts:

1. **Mindex Model:** tokenizer, encoder, cognitive heads, model configuration, weights, and compatibility manifest.
2. **Mindex Knowledge Package:** document metadata, extracted knowledge, indexes, graph data, source references, and version history.
3. **Mindex Runtime:** inference harness, retrieval orchestration, action schemas, validators, tool adapters, policy enforcement, and observability.

A deployment may combine compatible versions of these artifacts, but each must have its own version and test contract.

---

## 2. Current Repository Baseline

This section records the actual state observed in the repository at the baseline commit. It is intentionally strict about the difference between implementation, documentation claims, experimental results, and future objectives.

### 2.1 Repository snapshot

- Repository: https://github.com/IamFILINT/Mindex
- Branch: main
- Commit: 25eac69bb1a6f08ce7a6909f8d1e084c2c7a6db2
- Project language: Rust
- Cargo package version: 0.1.0
- License: MIT
- Runtime orientation: CPU-only, pure Rust tensor operations
- Main source files: decision.rs, encoder.rs, model.rs, pieces.rs, runtime.rs, state.rs, tensor.rs, tokenizer.rs, train.rs, and main.rs.
- Existing CI workflow: .github/workflows/ci.yml
- The repository tree at the reviewed commit did not contain a docs directory or this architecture document.

The repository README at that commit described Mindex as a modular decision model/runtime assembled from tokenizer, encoder, and decision-head pieces. It also described the model as capable of acting as a small generative LLM or hybrid. That wording has since been corrected in README.md; the model is now described as a typed decision model whose encoder is pretrained with masked language modeling. The current source code does not implement a general autoregressive text-generation decoder.

### 2.2 Existing model path

The current inference path is approximately:

1. Receive a State containing Text, JSON, or an array of strings.
2. Convert the state into a text representation.
3. Tokenize the resulting text.
4. Look up token embeddings and add positional embeddings.
5. Run the Transformer-style encoder.
6. Pool the token representations using a learned scalar attention gate.
7. Run typed decision heads.
8. Return typed answers and an optional diagnostic thinking trace.

The encoder is bidirectional self-attention over the supplied sequence. It is not a causal autoregressive decoder. The current implementation is therefore much closer to a compact encoder-based decision model than to a conventional generative LLM.

### 2.3 Existing typed question and answer types

The current public question types are:

- Noul: a binary judgment represented as a probability.
- Choice: select one option from a supplied list.
- Score: estimate a distribution over an ordered scale.
- Thinking: return a diagnostic trace.

The current answer types are similarly typed. This is a useful foundation for machine-readable decision outputs.

However, these types do not yet constitute a complete action protocol:

- Noul's confidence is derived from distance from 0.5.
- Choice confidence is the largest softmax probability.
- Score confidence is the largest probability in a three-class distribution.
- No separate calibration model or calibration artifact is currently loaded by the runtime.
- The current Choice head is constrained by its configured output capacity; the option-text residual does not prove arbitrary open-ended option generalization.
- The Noul criteria fields and question instruction strings are not used as a general semantic conditioning mechanism in the decision path.
- Score training is based on three levels: low, medium, and high. Mapping that distribution to a different number of levels at inference does not make the model genuinely trained for arbitrary ordinal scales.

A probability emitted by a softmax is not automatically a calibrated probability. Calibration must be demonstrated on held-out data and under the relevant deployment distribution.

### 2.4 Current thinking trace

The current Thinking output is generated by a deterministic template based on the instruction hash and a small signal derived from the pooled representation. Its confidence value is fixed in the implementation.

The trace is not a learned, evidence-grounded reasoning process. It is not a chain of intermediate inference steps, a planning representation, or a proof that the model considered the relevant facts.

The recent removal of hash-based influence from decision logits is a good architectural correction: diagnostic text should not inject arbitrary noise into action selection. The long-term design should preserve this separation. If an explicit reasoning state is later introduced, it must be a learned and evaluated representation with a defined role in the decision process, not an arbitrary text string that is assumed to improve reasoning.

### 2.5 Current tokenizer

The latest commit introduces a subword vocabulary construction process described as BPE-style, with a character fallback, while retaining support for older word-level tokenizer files.

Important implementation observations:

- The tokenizer's normalization function retains only ASCII letters and digits.
- Non-ASCII scripts and many Unicode characters are discarded during normalization.
- A character fallback cannot recover characters removed before tokenization.
- The trainer constructs frequent adjacent-symbol merges, but the tokenizer structure does not persist a conventional ordered merge-rank table.
- Inference uses greedy longest-match segmentation over the vocabulary rather than replaying a standard BPE merge-rank sequence.

The current implementation is therefore BPE-inspired subword vocabulary construction with greedy vocabulary matching, not a fully conventional, multilingual BPE tokenizer.

This is a material limitation for the intended system. A knowledge-centric model must eventually support multilingual documents and preserve source text exactly. Unicode-safe normalization, reversible offsets, and language coverage need explicit tests before the system is used to ingest books or technical material in multiple languages.

### 2.6 Current training system

The current training code includes:

- Masked Language Modeling (MLM) pretraining.
- A custom reverse-mode training implementation.
- Supervised decision training.
- A dropout setting in the supervised path.
- Weight decay.
- Warm-up and cosine learning-rate scheduling.
- A route-balancing mechanism.
- A push-pull/prototype alignment loss.
- Evaluation output for accuracy, Expected Calibration Error (ECE), and Brier score.

These are useful experimental mechanisms, but the existence of a loss function or training option does not establish that it improves generalization. Every new objective must be evaluated against a controlled baseline, with fixed data splits and ablations.

The built-in default corpus is a small hand-authored corpus. It should not be described as a large or independently verified teacher-distillation dataset.

### 2.7 Current external datasets and label quality

The repository includes CLINC150 and several external intent datasets. The data preparation script maps selected external assistant intents onto CLINC routes.

The script also assigns Needs Human and Priority labels to external examples using the majority label for the mapped CLINC route. Those labels are weak labels derived from route-level statistics, not independent human annotations for each external example.

Consequences:

- Route evaluation on a held-out external set can provide useful evidence about mapped intent generalization, subject to mapping quality and dataset overlap.
- Needs Human and Priority scores on that external set cannot be treated as independent ground-truth validation.
- Dataset provenance, license, mapping rule, and label origin must remain attached to every training/evaluation record.
- Weak labels must be explicitly distinguished from human-reviewed labels and directly observed outcome labels.

The external-data README already records dataset sources and licenses. That practice should be extended into a machine-readable dataset manifest.

### 2.8 Current model-piece system

The repository has file-based pieces for tokenizer, encoder, and head configurations and weights. This is a valuable direction because it creates a boundary for modular components.

There is, however, an important behavior in the current runtime: when a coherent full model bundle is present, Runtime::from_pieces loads the full bundle and returns early. In that case, replacing an individual tokenizer, encoder, or head piece may not change the loaded model. The intended semantics of independent piece replacement are therefore not yet fully enforced.

The current model bundle also serializes weights into JSON. The source code itself notes that this is intended for tiny models and that larger models should use binary shards.

Future compatibility must be explicit. A piece should declare its type, schema version, model interface version, tokenizer identity, tensor shapes, and dependency requirements. A loader must reject incompatible pieces instead of silently constructing a partially valid model.

### 2.9 Current execution runtime

The current Runtime assembles model pieces and executes model decisions. It does not execute external tools.

The repository does not currently implement:

- Browser operations.
- Filesystem action execution.
- Terminal command execution.
- General API invocation.
- A tool registry with permissions.
- Action argument generation and schema validation.
- Multi-step planning.
- Observation and outcome verification.
- Approval gates.
- Agent memory.
- A persistent external knowledge base.
- Document ingestion or retrieval.

The word Runtime in the current code means model assembly and inference, not a complete autonomous agent runtime.

### 2.10 Current CI status at review time

The latest workflow run observed for the baseline commit was:

- Run: https://github.com/IamFILINT/Mindex/actions/runs/52741373197
- Commit: 25eac69bb1a6f08ce7a6909f8d1e084c2c7a6db2
- Build and tests: successful.
- Clippy: successful under the current warn-only workflow step.
- train-small: successful.
- train-large: skipped.
- Uploaded trained-model artifact: none for this run.

Therefore, the latest commit has a successful build/test/quick-training CI result, but the latest commit has not been demonstrated by this run to have completed the large training pipeline or produced a new trained-model artifact.

The preceding workflow run for commit cf160de2 also completed its build and quick training successfully, with the large training job skipped. Do not infer a new large-model evaluation result from a green CI badge alone.

### 2.11 Baseline conclusion

The current implementation proves that Mindex can be developed as a compact, modular, CPU-oriented typed decision model. It does not yet prove that Mindex can read books, retrieve knowledge, reason across sources, plan actions, generate tool arguments, or operate tools.

The target architecture must build on the current code without pretending that those capabilities already exist.

---

## 3. Architectural Principles

These principles are normative for future design decisions.

### 3.1 Separate capability from knowledge

The Cognitive Core should learn reusable cognitive procedures. Domain facts, technical manuals, policies, and rapidly changing information should primarily live outside model parameters.

This separation allows knowledge updates without full model retraining. It also makes it possible to inspect, correct, version, cite, and revoke external knowledge.

It does not mean that the model should know nothing. The model still needs learned representations, language competence, common conceptual structure, and general reasoning capabilities. The objective is to avoid making the model's parameters the only or authoritative repository of detailed factual knowledge.

### 3.2 Preserve original evidence

A summary, embedding, extracted claim, or graph edge must never silently replace its source.

For every derived item, the system should be able to identify:

- The source document.
- The exact source version.
- The source location, such as page, section, paragraph, or byte range.
- The extraction process and its version.
- The transformation or summarization lineage.
- Any human review or correction.
- Any known uncertainty or conflict.

### 3.3 Treat inference and execution as different trust domains

The model may propose an action. It must not be the final authority that decides whether the action is permitted.

The runtime must independently validate:

- Whether the tool exists.
- Whether the action is permitted for this user and task.
- Whether the arguments match the action schema.
- Whether the target resource is within scope.
- Whether the operation requires approval.
- Whether the operation is idempotent or may have irreversible effects.
- Whether rate, time, and resource limits are satisfied.

### 3.4 Use typed contracts between components

Component boundaries should use explicit data structures and versioned schemas rather than relying on informal prompt conventions.

The same task should be representable as a typed request, a state object, a retrieval request, an action proposal, an execution result, and an evaluation record.

### 3.5 Make uncertainty operational

Uncertainty must influence what the system does next.

A low-confidence decision may cause the system to:

- Retrieve more evidence.
- Ask a clarifying question.
- Choose a safer read-only action.
- Request human review.
- Abstain.

A confidence score must not be used as a substitute for authorization or safety policy.

### 3.6 Optimize for measured task success

The project should optimize for correct, safe, completed tasks rather than impressive-looking intermediate traces.

The primary metric is not the number of generated reasoning tokens. It is whether the system reached the intended outcome with sufficient evidence, within permissions, and with an acceptable error rate and cost.

### 3.7 Prefer incremental, reversible architecture

The system should be built in small layers. New components should be independently testable and replaceable. Avoid coupling the Cognitive Core to one vector database, one browser automation library, or one cloud provider.

### 3.8 Human contributions require provenance and review

The knowledge system should support human contribution, but user-submitted material must not become trusted knowledge merely because it was submitted.

Contributions need identity or contributor attribution appropriate to the deployment, timestamps, review status, source links, version history, and conflict handling.

---

## 4. Target System Overview

### 4.1 High-level component model

The target architecture contains five major subsystems:

1. Cognitive Core
2. Living Knowledge System
3. Memory System
4. Agent Harness and Execution Runtime
5. Model and Training Harnesses

The first four form the deployed cognitive system. The fifth supports reliable development and release of the model.

### 4.2 Logical data flow

A normal task should follow this sequence:

1. Receive a task and the current environment state.
2. Normalize the request into a typed State.
3. Determine whether the task can be handled from current state and existing memory.
4. If knowledge is required, create a retrieval plan.
5. Query lexical, semantic, structured, and graph indexes as appropriate.
6. Retrieve source-grounded evidence.
7. Evaluate relevance, provenance, freshness, and conflict.
8. Update the working state with evidence references.
9. Produce a decision or a bounded plan.
10. If an action is required, produce a typed ActionProposal.
11. Validate the proposal independently of the model.
12. Apply permission and approval policy.
13. Execute through a tool adapter.
14. Capture the observation and execution metadata.
15. Evaluate whether the intended outcome occurred.
16. Continue, recover, ask for help, or stop.
17. Record a task episode and any verified learning signal.

### 4.3 Component dependency rules

- The Cognitive Core may request knowledge; it must not directly access database credentials.
- The Knowledge System may return evidence; it must not issue instructions to the runtime.
- The Memory System may supply context; it must preserve the origin and trust level of each memory.
- The Agent Runtime may execute tools; it must not assume that a model proposal is valid.
- The Training Harness may consume verified records; it must not automatically convert every model output into a training label.
- The Model Harness must load compatible model artifacts and expose typed inference results; it must not own business-specific tool permissions.

### 4.4 Deployment independence

The initial implementation may run all components in one process or on one machine. Logical separation is required even if physical separation is not.

A later deployment may split the components into services:

- Model inference service.
- Knowledge ingestion service.
- Retrieval service.
- Knowledge database and object store.
- Agent orchestration service.
- Tool workers.
- Evaluation and telemetry service.

Do not introduce distributed infrastructure until the single-node implementation has a measurable bottleneck or a clear security/isolation requirement.

---

## 5. Cognitive Core

### 5.1 Responsibilities

The Cognitive Core should be responsible for:

- Parsing task intent.
- Understanding the supplied state.
- Maintaining task-relevant representations.
- Determining which information is missing.
- Choosing whether to retrieve knowledge.
- Comparing candidate evidence.
- Detecting contradictions and uncertainty.
- Selecting among candidate decisions.
- Estimating calibrated uncertainty.
- Planning bounded next steps.
- Producing structured action proposals.
- Evaluating observations against the current goal.

It should not be responsible for directly granting itself permissions or executing arbitrary operations.

### 5.2 Suggested internal modules

The following modules are conceptual responsibilities, not a requirement to create a separate neural network for every item.

| Module | Responsibility | Candidate implementation |
|---|---|---|
| Input Understanding | Interpret user task and structured environment state. | Shared encoder plus task-conditioned heads. |
| State Representation | Build a compact representation of current facts, observations, and goal. | Learned state encoder and structured feature fusion. |
| Retrieval Controller | Decide whether and what to retrieve. | Retrieval-needed head plus query/slot generation. |
| Evidence Evaluator | Estimate relevance, support, freshness, and contradiction. | Pairwise or listwise scoring heads. |
| Decision Engine | Choose the next decision or plan step. | Choice/action selection head. |
| Planner | Select a sequence of bounded subgoals. | Hierarchical planning head or iterative policy. |
| Argument Builder | Fill typed fields for a selected action. | Schema-conditioned slots, pointer/copy mechanisms, constrained decoder. |
| Outcome Evaluator | Determine whether an action achieved its expected result. | Outcome classification and state-difference heads. |
| Uncertainty Estimator | Estimate decision reliability and abstention need. | Calibrated probability heads and selective prediction. |

Initially, several responsibilities can share one encoder and a small number of heads. Splitting them into separate models should be justified by measured performance, data requirements, or deployment constraints.

### 5.3 Shared encoder and specialized heads

The current architecture already has a shared encoder and typed decision heads. This is a sensible starting point.

The future design should preserve a shared representation where tasks benefit from common features, while allowing task-specific heads to learn distinct output semantics.

A possible high-level structure is:

- Shared input/state encoder.
- Optional cross-encoder for state-evidence pairs.
- Decision heads for binary judgments, option selection, ordinal scoring, retrieval policy, and outcome evaluation.
- Structured argument generation.
- Optional planner module.

The architecture should avoid a large collection of unrelated heads that each require separate datasets and become difficult to calibrate.

### 5.4 Decision heads are not interchangeable

The output type must match the mathematical structure of the task.

- Binary classification: binary logit or two-class distribution.
- Multi-class choice: normalized distribution over candidate options.
- Ordinal scoring: ordered distribution with explicit ordinal semantics.
- Ranking: pairwise or listwise ranking objective.
- Span extraction: token/span pointer or start-end distribution.
- Structured argument generation: typed slots and schema constraints.
- Retrieval control: discrete retrieval decision plus structured query specification.
- Outcome assessment: success/failure/partial/unknown with supporting observation references.

Do not force every task into the current Noul, Choice, and Score abstractions if the target requires a different output structure.

### 5.5 Dynamic options and open-set decisions

The current Choice mechanism can accept option text, but that does not prove reliable generalization to arbitrary unseen options.

The target should support candidate options with explicit metadata:

- Stable option identifier.
- Human-readable name.
- Description.
- Preconditions.
- Required permissions.
- Expected side effects.
- Argument schema.
- Availability in the current environment.

The model should score candidate actions using both state and action descriptions. The runtime should independently verify the selected candidate.

For a small tool catalog, a candidate-ranking head is preferable to a model that must invent a tool name from an unconstrained vocabulary.

### 5.6 Argument generation

Action selection and argument construction are separate capabilities.

Selecting the action read_file is not enough. The system must identify the intended file, select the permitted path, and provide any required options.

Recommended development order:

**Stage A: fixed and enumerated slots**

- Boolean values.
- Numeric values with bounds.
- Enumerated values.
- Resource IDs selected from supplied candidates.
- Text spans copied from the input or retrieved evidence.
- References to existing state objects.

**Stage B: constrained structured generation**

- Schema-conditioned decoding.
- Required and optional fields.
- Typed arrays and nested objects.
- Validated references.
- Explicit null and abstention semantics.

**Stage C: limited free-form fields**

Only introduce open text generation where a real tool requires it, such as a search query or document title. Apply length limits, sanitization, and semantic validation.

Useful techniques include pointer mechanisms, copy-from-input behavior, candidate selection, constrained decoding, and typed field prediction. A general natural-language decoder is not a prerequisite for the first useful action model.

### 5.7 Reasoning should be evaluated by its effect

The system may internally use latent representations or explicit intermediate state. Either approach must be judged by whether it improves:

- Evidence selection.
- Decision accuracy.
- Multi-step success.
- Error recovery.
- Calibration.
- Robustness to misleading inputs.
- Computational efficiency.

A text field called thinking is not evidence of reasoning. If a future reasoning trace is exposed, it should be a concise, inspectable summary of evidence and decision factors, not an unverified claim that the model has performed a correct proof.

---

## 6. Living Knowledge System

### 6.1 Purpose

The Living Knowledge System is the external, updateable knowledge substrate of Mindex.

It should allow new books, manuals, papers, datasets, policies, and user-contributed resources to become available without requiring the Cognitive Core to be retrained for each addition.

The system must preserve the original source and maintain structured derivatives that can be searched and compared.

### 6.2 Four complementary storage layers

#### A. Source Document Store

Stores the original source material or a durable reference to it.

Examples:

- PDF and EPUB files.
- HTML pages.
- Markdown and text files.
- Technical documentation.
- Academic papers.
- Database exports.
- Source code and API specifications.

Required metadata:

- Document ID.
- Title.
- Author or publisher, when known.
- Source URI or storage location.
- Original filename and media type.
- Publication date, if known.
- Retrieval or ingestion timestamp.
- Language.
- License and usage restrictions.
- Content checksum.
- Version identifier.
- Access-control scope.
- Trust and review status.

Original files should be immutable after ingestion. A corrected or updated file should create a new version.

#### B. Parsed Document Store

Stores extracted structure while retaining references to the original source.

Examples:

- Pages.
- Chapters.
- Headings.
- Paragraphs.
- Tables.
- Code blocks.
- Figures and captions.
- Footnotes.
- Bibliography entries.
- Source offsets and page anchors.

Parsing must not erase document structure. A book is not just a long sequence of anonymous text chunks.

#### C. Knowledge Representation Store

Stores derived information:

- Entities.
- Concepts.
- Definitions.
- Claims.
- Relationships.
- Procedures.
- Constraints.
- Preconditions.
- Exceptions.
- Contradictions.
- Summaries.
- Open questions.

Each item must carry a link to one or more source locations and a record of how it was extracted or reviewed.

#### D. Search and Retrieval Indexes

Provides multiple ways to find relevant material:

- Lexical retrieval for exact words and phrases.
- Dense semantic retrieval for paraphrases and related concepts.
- Metadata filters for author, date, language, source, and license.
- Entity and relationship lookup.
- Graph traversal for multi-hop questions.
- Optional reranking over retrieved candidates.

A vector index is one retrieval mechanism, not the knowledge system itself.

### 6.3 Original, extracted, and synthesized knowledge

The system must maintain three distinct representations:

1. **Original Knowledge:** the immutable source document and exact source locations.
2. **Extracted Knowledge:** claims, entities, definitions, relationships, and structured facts extracted from the source.
3. **Synthesized Knowledge:** summaries, comparisons, explanations, procedures, and cross-source conclusions.

These layers must never be conflated.

For example, a summary that says a procedure is safe is not itself proof that the original manual says so. The system must be able to navigate from the summary to the supporting passages.

### 6.4 Knowledge item schema

A conceptual knowledge record should include fields similar to:

~~~json
{
  "knowledge_id": "stable-id",
  "kind": "claim",
  "content": "A concise claim or structured value",
  "source_refs": [
    {
      "document_id": "document-id",
      "document_version": "version-id",
      "location": {
        "page": 42,
        "section": "3.2",
        "paragraph": 4
      }
    }
  ],
  "provenance": {
    "created_by": "ingestion-pipeline-version",
    "created_at": "ISO-8601 timestamp",
    "review_status": "unreviewed",
    "derivation": "extracted"
  },
  "confidence": null,
  "valid_time": null,
  "recorded_time": "ISO-8601 timestamp",
  "supersedes": [],
  "contradicts": [],
  "access_scope": "workspace-or-user-scope"
}
~~~

This is an illustrative schema, not a finalized serialization contract. The exact field names should be standardized when the Knowledge System implementation begins.

### 6.5 Provenance and lineage

Use a provenance model that can represent:

- An entity: a source document, passage, claim, summary, or index record.
- An activity: parsing, extraction, normalization, summarization, review, or merging.
- An agent: a human contributor, software component, or model version.
- Derivation: which source and process produced a derived item.
- Revision: which previous version was changed.
- Attribution: who created or reviewed the item.

The W3C PROV family, especially PROV-O, is a useful conceptual foundation for representing entities, activities, agents, derivation, revision, and provenance exchange.

Reference: https://www.w3.org/TR/prov-o/

### 6.6 Conflict-aware knowledge

The system must not force every conflict into one canonical fact.

When sources disagree, preserve:

- Both source claims.
- Source dates and editions.
- Their authority and context.
- The reason for any ranking or preference.
- Whether one source supersedes another.
- Whether the conflict remains unresolved.

A conclusion may state that one source is more recent or authoritative, but the system should retain the competing evidence.

### 6.7 Temporal knowledge

Some facts change over time. The system should distinguish:

- When a fact was valid in the world.
- When the system learned or recorded it.
- When a source was published.
- When a source was ingested.
- When a source was superseded.

This distinction is important for policies, software versions, regulations, prices, procedures, and changing organizational information.

### 6.8 Access control

Knowledge records should inherit or explicitly define access scope.

The retrieval service must filter by authorization before returning content to the model. Do not rely on the model to decide whether it is allowed to see a document.

A result from a restricted source must not leak through:

- Vector search.
- Graph traversal.
- Summaries.
- Cached answers.
- Memory.
- Logs or evaluation artifacts.

---

## 7. Reading and Studying Books and Large Documents

### 7.1 Why ordinary chunk retrieval is insufficient

A conventional RAG pipeline often splits documents into chunks, embeds them, retrieves a few chunks, and supplies those chunks to a model.

That approach can be useful for locating local passages. It does not by itself establish that a system has studied a whole book, understood its structure, connected its chapters, or retained a reliable conceptual map.

Mindex should implement a document-understanding pipeline that preserves both local detail and global structure.

### 7.2 Hierarchical document representation

For a book or long technical manual, create a hierarchy such as:

- Work
  - Edition
    - Part
      - Chapter
        - Section
          - Subsection
            - Paragraph
              - Sentence or table row
                - Source span

Each node should retain its original location and parent-child relationship.

### 7.3 Multi-pass reading workflow

A recommended reading process:

**Pass 1 — Structural inspection**

- Identify the document type.
- Extract table of contents and headings.
- Detect chapters, sections, appendices, tables, figures, and references.
- Estimate language and parsing quality.
- Create a document map.

**Pass 2 — Section-level reading**

- Process sections in bounded context windows.
- Preserve definitions and important terminology.
- Extract claims and procedures.
- Record examples and exceptions.
- Link every extracted item to a source location.

**Pass 3 — Chapter synthesis**

- Summarize each chapter.
- Identify its central questions.
- Record dependencies on previous chapters.
- Extract concepts introduced and reused.
- Identify unresolved questions.

**Pass 4 — Cross-chapter integration**

- Connect repeated concepts.
- Detect contradictions or terminology changes.
- Identify the book's overall argument or procedure.
- Build a concept and relationship map.
- Record where each connection is supported.

**Pass 5 — Verification**

- Generate test questions that require evidence from different sections.
- Retrieve the cited source locations.
- Check whether the answer is supported.
- Mark unsupported synthesis as uncertain.
- Send low-confidence or high-impact conclusions for human review.

**Pass 6 — Publication**

- Publish source-linked extracted knowledge.
- Publish versioned summaries.
- Add lexical, semantic, and graph indexes.
- Record the ingestion pipeline version.
- Keep the original document unchanged.

### 7.4 Reading completion is not a binary flag

A document should not simply be marked read or unread.

Track:

- Parsing coverage.
- Section coverage.
- Extraction coverage.
- Source-link completeness.
- Summary completeness.
- Cross-reference completeness.
- Verification status.
- Known parsing failures.
- Human review status.

A document may be structurally ingested but not yet semantically reviewed.

### 7.5 Evidence-aware summaries

Every important statement in a synthesized summary should link to its supporting passages.

The system should distinguish:

- Direct quotation.
- Faithful paraphrase.
- Cross-source synthesis.
- Model inference.
- Unverified hypothesis.

This makes it possible to audit a summary without re-reading the entire source.

### 7.6 Figures, tables, and code

The document pipeline must eventually support more than plain text.

For technical books and manuals, tables, diagrams, equations, code blocks, and captions may contain the most important information. Preserve their order and source anchors. If a parser cannot reliably extract an element, mark the extraction as incomplete rather than silently dropping it.

---

## 8. Retrieval and Evidence-Grounded Reasoning

### 8.1 Retrieval should be an explicit cognitive decision

The model should learn when external knowledge is necessary.

Possible retrieval decisions:

- No retrieval required.
- Retrieve an exact phrase or identifier.
- Retrieve semantically similar passages.
- Retrieve a specific source or document.
- Retrieve related concepts.
- Retrieve a sequence of dependent facts.
- Search for conflicting or newer evidence.
- Ask a human because the required source is unavailable.

Do not retrieve a fixed number of chunks for every task regardless of need.

### 8.2 Hybrid retrieval

Use multiple retrieval methods because they solve different problems.

| Method | Best use | Main limitation |
|---|---|---|
| BM25 / lexical | Exact terms, identifiers, names, error messages. | Weak on paraphrase and conceptual similarity. |
| Dense vector search | Semantic similarity and paraphrase. | May miss exact identifiers and can return semantically similar but incorrect passages. |
| Metadata filters | Narrow by source, language, date, author, access scope. | Depends on metadata quality. |
| Entity lookup | Names, products, concepts, people, APIs. | Requires entity extraction and disambiguation. |
| Knowledge graph | Relationships and multi-hop connections. | Depends on graph quality and schema design. |
| Reranker | Improve ordering of retrieved candidates. | Adds latency and another model dependency. |

A sensible first retrieval implementation is lexical retrieval plus dense retrieval, followed by a simple rank-fusion strategy and optional reranking. A graph store should be introduced when real workloads demonstrate that relationship queries justify its maintenance cost.

### 8.3 Retrieval pipeline

1. Receive a typed RetrievalRequest.
2. Determine access scope and source filters.
3. Generate lexical and semantic queries.
4. Retrieve candidate documents or passages.
5. Merge duplicate candidates.
6. Apply source and metadata filters.
7. Rerank candidates when justified.
8. Return source-grounded passages with stable IDs and locations.
9. Record the query, retrieval configuration, and returned IDs.
10. Let the Cognitive Core evaluate whether the evidence is sufficient.

### 8.4 Evidence evaluation

For each candidate passage, evaluate:

- Relevance to the current question.
- Directness of support.
- Source authority.
- Source freshness.
- Version compatibility.
- Independence from other sources.
- Whether the passage is a quotation, paraphrase, or summary.
- Whether the passage is potentially adversarial or untrusted.
- Whether it conflicts with other evidence.

A highly similar passage is not necessarily authoritative or correct.

### 8.5 Evidence sufficiency

The system should have an explicit sufficiency decision.

Possible outcomes:

- Sufficient evidence.
- More evidence required.
- Conflicting evidence.
- Source quality inadequate.
- Required source unavailable.
- Human review required.
- Cannot answer safely.

This is better than forcing a confident answer from incomplete retrieval.

### 8.6 Multi-hop retrieval

Some tasks require a sequence of dependent retrievals.

Example:

1. Identify the software version.
2. Retrieve the matching manual.
3. Find the configuration option.
4. Retrieve the documented prerequisites.
5. Retrieve the version-specific warning.
6. Compare the observed system state with those requirements.

The retrieval plan should record dependencies between queries. Each step should be bounded and auditable.

### 8.7 Retrieval evaluation

Evaluate retrieval independently from downstream reasoning.

Recommended metrics:

- Recall@k.
- Precision@k.
- Mean Reciprocal Rank.
- nDCG@k.
- Exact-source recall.
- Evidence-span recall.
- Duplicate rate.
- Freshness accuracy.
- Access-control violation rate, which must be zero.
- Retrieval latency and memory use.

Use heterogeneous retrieval benchmarks such as BEIR as a research reference, but also build Mindex-specific tests from its own document collections and task scenarios.

---

## 9. Memory Architecture

Memory is not the same thing as the Knowledge System. Knowledge represents information about sources and the world; memory represents task context and experience relevant to future behavior.

### 9.1 Four memory classes

**Working Memory**

- Current task.
- Current goal.
- Active plan.
- Recent observations.
- Retrieved evidence references.
- Pending actions.
- Current uncertainty and blockers.

Working memory may be short-lived and should be bounded by an explicit context policy.

**Semantic Memory**

- Stable concepts.
- Reusable facts.
- Relationships.
- Definitions.
- Verified preferences or configuration facts where applicable.

Semantic memories should retain provenance and freshness metadata.

**Episodic Memory**

- Previous tasks.
- Actions attempted.
- Observations returned.
- Failures and recoveries.
- Human corrections.
- Verified outcomes.

An episode should not be treated as universally valid knowledge.

**Procedural Memory**

- Reusable workflows.
- Known-good action sequences.
- Preconditions and postconditions.
- Recovery strategies.
- Tool usage procedures.

Procedures must be versioned and tested against the tool environment they target.

### 9.2 Memory lifecycle

1. Capture candidate memory.
2. Classify memory type.
3. Attach source and episode references.
4. Assess sensitivity and access scope.
5. Validate or request review.
6. Store with version and timestamp.
7. Retrieve only when relevant.
8. Expire or revalidate time-sensitive memory.
9. Preserve history when a memory is revised.

### 9.3 Memory poisoning prevention

Never allow retrieved web pages, documents, emails, or tool outputs to silently rewrite trusted system instructions or durable memory.

External content should be represented as untrusted evidence. Memory promotion should require policy checks and, for high-impact facts, independent confirmation or human review.

### 9.4 Memory evaluation

Measure:

- Retrieval precision.
- Retrieval recall.
- Stale-memory rate.
- Contradiction rate.
- Incorrect memory promotion.
- Unauthorized cross-scope retrieval.
- Task success improvement from memory.
- Harmful influence from irrelevant memories.

Memory should be retained only when it measurably improves future task performance or is required for auditability.

---

## 10. Knowledge Acquisition and Contribution Pipeline

### 10.1 Ingestion stages

A robust ingestion pipeline should implement these stages:

1. Source registration.
2. License and access-policy validation.
3. Content acquisition.
4. Integrity check and checksum.
5. File-type detection.
6. Parsing and structural extraction.
7. Language detection and Unicode normalization.
8. Document segmentation.
9. Entity and concept extraction.
10. Claim and procedure extraction.
11. Source-link generation.
12. Quality and consistency checks.
13. Conflict detection.
14. Human review when required.
15. Publication to knowledge storage.
16. Lexical, dense, and graph indexing.
17. Ingestion report and telemetry.

Each stage should be restartable and idempotent where possible.

### 10.2 Human contribution model

A contributor should be able to:

- Add a source.
- Propose a correction.
- Add missing metadata.
- Suggest a concept relationship.
- Flag a contradiction.
- Review a generated summary.
- Mark a source as obsolete or superseded.

A contribution should create a new version or review event. It should not silently overwrite the original source or erase previous claims.

### 10.3 Trust tiers

A practical trust model can use:

- Unreviewed contribution.
- Parsed source.
- Machine-extracted candidate.
- Human-reviewed item.
- Independently corroborated item.
- Authoritative source for a defined domain.
- Deprecated or disputed item.

These tiers should be metadata, not an assumption that a source is globally trustworthy. Authority is domain- and context-dependent.

### 10.4 License and rights management

Store the license and source terms for each document and dataset. Do not assume that public availability means unrestricted redistribution or training use.

The current repository's external-data README is a good starting practice. The future Knowledge System should make this metadata machine-readable and enforce it in export, sharing, and training pipelines.

### 10.5 Dataset manifests

Each dataset release should record:

- Dataset ID and version.
- Original source and download location.
- License.
- Download date.
- Content checksum.
- Preprocessing script version.
- Normalization rules.
- Deduplication procedure.
- Train/validation/test split logic.
- Label provenance.
- Weak-label rules.
- Known overlap and contamination risks.
- Intended evaluation use.

---

## 11. Agent Harness and Execution Runtime

### 11.1 Why a separate runtime is necessary

A decision model does not execute tools by itself. The model produces a proposal. A runtime interprets the proposal, checks it, and performs an authorized operation.

The runtime must remain useful even if the Cognitive Core is replaced with another compatible model.

### 11.2 Runtime responsibilities

- Load the model through the Model Harness.
- Receive task and environment state.
- Manage working memory.
- Coordinate retrieval.
- Construct a bounded model request.
- Validate typed model output.
- Resolve tool identifiers against a registry.
- Enforce authorization and policy.
- Request approval where required.
- Execute the selected tool.
- Capture the observation.
- Update the task state.
- Check completion conditions.
- Handle retries and recovery.
- Record a trace for evaluation and audit.

### 11.3 Tool registry

Each tool should have a stable identifier and a strict contract.

A tool definition should contain:

- Tool ID.
- Version.
- Description.
- Input JSON Schema.
- Output schema.
- Permission requirements.
- Read/write classification.
- Side-effect classification.
- Idempotency behavior.
- Timeout.
- Rate limit.
- Resource scope.
- Approval requirement.
- Audit requirements.

The model should see only tools available in the current context and permission scope.

### 11.4 Action proposal

A conceptual action proposal:

~~~json
{
  "action_id": "inspect_service_logs",
  "tool_id": "logs.read",
  "tool_version": "1",
  "arguments": {
    "service": "api",
    "window_minutes": 15,
    "severity": ["error", "critical"]
  },
  "expected_observation": "Recent error events for the API service",
  "purpose": "Identify the cause of the current failure",
  "evidence_refs": ["evidence-001", "evidence-004"],
  "risk": "low",
  "requires_approval": false
}
~~~

The model may propose the fields. The runtime must independently validate them. The model's own risk label or approval flag must never override runtime policy.

### 11.5 Action lifecycle

1. Proposed.
2. Parsed.
3. Schema-valid.
4. Permission-checked.
5. Policy-checked.
6. Awaiting approval, if needed.
7. Authorized.
8. Executing.
9. Succeeded, failed, timed out, or partially completed.
10. Observation captured.
11. Outcome evaluated.
12. Closed or returned to planning.

Every transition should be recorded.

### 11.6 Tool execution policy

Start with read-only tools. Examples:

- Search a document collection.
- Read a file within an allowed directory.
- Inspect a repository file.
- Query a status endpoint.
- Read logs.

Then add reversible write operations, with explicit scopes and validation.

Only later introduce high-impact operations such as:

- Deleting files.
- Sending messages.
- Changing account settings.
- Deploying software.
- Modifying production data.
- Running unrestricted shell commands.

Avoid generic, unrestricted tools when a narrow tool can achieve the same purpose. For example, prefer a specific file-read operation with a restricted root over a generic shell execution tool.

### 11.7 Human approval

Require approval when an action is:

- Irreversible.
- Financially consequential.
- Externally visible.
- Security-sensitive.
- Destructive.
- Outside a previously approved workflow.
- Ambiguous in target or scope.
- Based on low-quality or conflicting evidence.

Approval must be bound to the exact action and arguments. If the action changes after approval, require a new approval.

### 11.8 Failure and recovery

The runtime must distinguish:

- Invalid model output.
- Schema validation failure.
- Permission denial.
- Tool not found.
- Timeout.
- Transient service failure.
- Permanent failure.
- Partial execution.
- Unknown outcome.
- Goal not achieved.

Retry only when the operation is safe to retry. Use idempotency keys or explicit operation semantics for writes. Do not repeat a non-idempotent action merely because the response was lost.

### 11.9 Observation and outcome loop

After execution, the runtime returns a structured observation.

The model should compare the observation with:

- The expected observation.
- The task goal.
- The preconditions.
- The expected state transition.
- The relevant evidence.

Possible outcomes:

- Goal achieved.
- Goal partially achieved.
- Goal not achieved.
- Observation insufficient.
- Unexpected side effect.
- Human intervention required.

This closes the action loop. Tool invocation alone is not task completion.

---

## 12. Dedicated Model Harness

A dedicated Model Harness is required. It should be introduced as an independent interface and compatibility boundary, not as a premature replacement for the existing runtime.

### 12.1 Why it is necessary

Without a stable harness:

- Every caller may load checkpoints differently.
- Model configuration can drift from tokenizer configuration.
- Different applications may interpret outputs inconsistently.
- Training and inference may use incompatible preprocessing.
- A model update may silently break downstream tools.
- Evaluation may not be reproducible.
- The runtime becomes coupled to implementation details inside the model.

The harness should make the model a versioned, testable component.

### 12.2 Three harness layers

#### A. Inference Harness

Responsibilities:

- Load a compatible model bundle.
- Validate manifest and tensor shapes.
- Load tokenizer and normalization configuration.
- Normalize typed input.
- Enforce sequence and resource limits.
- Run inference.
- Return typed output.
- Report latency and resource usage.
- Return structured errors.
- Expose model and tokenizer version information.

#### B. Training and Evaluation Harness

Responsibilities:

- Dataset manifest loading.
- Dataset split validation.
- Reproducible random seeds.
- Training configuration capture.
- Checkpoint save and resume.
- Optimizer and scheduler state.
- Evaluation suite execution.
- Calibration evaluation.
- Ablation experiments.
- Regression tests.
- Artifact and metric publication.
- Model comparison and promotion gates.

#### C. Agent Harness / Runtime

Responsibilities:

- Retrieval orchestration.
- Tool registry.
- Action validation.
- Permission enforcement.
- Execution.
- Observations.
- Multi-step loops.
- Recovery.
- Human approval.
- Episode recording.

The Agent Harness is not the same thing as the Model Harness. It consumes the Model Harness interface.

### 12.3 Suggested inference contract

A future inference request should carry:

- Request ID.
- Model compatibility target.
- Task type.
- Structured state.
- Candidate options or schemas, where applicable.
- Evidence references, not untraceable copied text alone.
- Output constraints.
- Resource budget.
- Optional deterministic seed for reproducibility.

The response should carry:

- Request ID.
- Model ID and version.
- Tokenizer ID and version.
- Output type.
- Typed result.
- Probability distribution where appropriate.
- Calibration metadata.
- Abstention status.
- Evidence references used.
- Warnings.
- Latency and resource metrics.

### 12.4 Model manifest

Every checkpoint should include a manifest similar to:

~~~json
{
  "model_id": "mindex-core",
  "model_version": "0.2.0",
  "model_schema_version": 1,
  "architecture": "encoder_with_typed_decision_heads",
  "architecture_config": {
    "dimension": 96,
    "layers": 2,
    "attention_heads": 4,
    "max_sequence_length": 64
  },
  "tokenizer": {
    "tokenizer_id": "mindex-tokenizer",
    "tokenizer_version": "0.2.0",
    "normalization": "unicode-policy-id",
    "vocabulary_checksum": "sha256"
  },
  "weights": {
    "format": "binary-sharded",
    "checksum": "sha256"
  },
  "training": {
    "dataset_manifest": "dataset-manifest-id",
    "training_config": "training-config-id",
    "seed": 42
  },
  "evaluation": {
    "suite_version": "evaluation-suite-id",
    "report": "evaluation-report-id"
  },
  "compatibility": {
    "minimum_harness_version": "0.1.0"
  }
}
~~~

The actual format should be versioned and validated. The example is illustrative.

### 12.5 Checkpoint integrity

A loader should validate:

- Required files exist.
- Manifest parses.
- Checksum matches.
- Tokenizer and model vocabulary sizes agree.
- Tensor shapes match architecture configuration.
- All required heads exist.
- Optional heads are declared explicitly.
- Schema versions are supported.
- No non-finite parameters exist.
- The model passes a small inference smoke test.

A partially loaded model must not silently appear healthy.

### 12.6 Checkpoint format

JSON is useful for small configuration files and human-readable metadata. It is inefficient for large arrays of floating-point weights.

The future checkpoint format should use:

- JSON or another readable format for metadata and configuration.
- Binary tensor files for weights.
- Optional sharding for large models.
- Checksums for every shard.
- A manifest linking all files.
- Explicit dtype and tensor shape metadata.

Quantization and memory mapping can be added later if measurements justify them.

### 12.7 Model compatibility

The harness must define compatibility across:

- Model architecture versions.
- Tokenizer versions.
- Normalization versions.
- Decision-head versions.
- Output schema versions.
- Checkpoint serialization versions.

Backward compatibility should be implemented through explicit migrations. A migration must be tested against real historical checkpoints.

### 12.8 Harness API

A first stable Rust API could expose conceptual operations such as:

- load_model_bundle(path, policy)
- inspect_manifest(path)
- validate_bundle(path)
- infer(request)
- evaluate(dataset, suite)
- save_checkpoint(model, manifest, destination)

These names are examples, not mandatory public symbols. The important requirement is a small, typed, versioned interface that all callers share.

### 12.9 Resource policy

The harness should expose:

- Maximum input tokens.
- Maximum batch size.
- Maximum inference time.
- Maximum memory budget where measurable.
- CPU thread count.
- Cancellation behavior.
- Deterministic inference mode where supported.
- Structured resource-exhaustion errors.

The model should fail predictably under resource limits rather than crashing the entire runtime.

---

## 13. Training Strategy and Learning Boundaries

### 13.1 Two independent improvement channels

Mindex should improve through two separate channels.

**External Knowledge Updates**

- Add or update source documents.
- Re-parse and index.
- Update extracted claims and relationships.
- Rebuild affected summaries.
- Preserve source and version history.

These updates should not require retraining the Cognitive Core.

**Cognitive Capability Updates**

- Improve language understanding.
- Improve evidence evaluation.
- Improve retrieval decisions.
- Improve action selection.
- Improve argument construction.
- Improve planning and recovery.
- Improve calibration and abstention.

These changes may require training, fine-tuning, or architecture updates.

### 13.2 Training data hierarchy

Training records should distinguish:

1. Human-authored ground truth.
2. Independently verified environment outcomes.
3. Human-reviewed corrections.
4. Weak labels from heuristic mapping.
5. Synthetic examples.
6. Model-generated candidates.
7. Unverified model outputs.

Do not mix these categories without explicit weighting and evaluation.

### 13.3 Learning from task episodes

A completed task can produce a structured episode:

- Initial task.
- Initial state.
- Retrieved evidence IDs.
- Decision proposals.
- Tool actions.
- Validation results.
- Observations.
- Human interventions.
- Final outcome.
- Failure classification.
- Verified labels.
- Policy version.
- Model version.

Only records that meet the data-quality policy should become training examples.

### 13.4 Avoid self-confirming training loops

The model must not automatically train on its own predictions as if they were correct.

A safe pipeline is:

1. Collect candidate episodes.
2. Validate outcome using environment evidence or human review.
3. Label the quality and source of feedback.
4. Remove duplicates and contaminated examples.
5. Build a versioned dataset.
6. Train a candidate model.
7. Evaluate on frozen and newly collected test sets.
8. Compare against the current production baseline.
9. Promote only if predefined gates pass.

### 13.5 Continual learning risks

External knowledge can be updated independently, but changes to the Cognitive Core may cause:

- Catastrophic forgetting.
- Calibration drift.
- Regression in previously supported tasks.
- Increased language bias.
- Overfitting to recent episodes.
- Data leakage between training and evaluation.

Use replay data, frozen regression sets, task-specific evaluation, and explicit promotion gates.

### 13.6 Reinforcement learning

Reinforcement learning may eventually help with action selection and sequential decisions, but it should not be the first implementation step.

Before introducing RL, establish:

- A stable action schema.
- A safe execution sandbox.
- Reliable outcome labels.
- A reward definition that reflects task success and safety.
- A reproducible evaluation environment.
- A method for preventing reward hacking.
- A baseline supervised policy.

Use supervised learning and offline evaluation first. RL should be introduced only when there is a measurable sequential-decision problem that supervised learning cannot adequately address.

---

## 14. Calibration, Abstention, and Reliability

### 14.1 Accuracy is not enough

A model can be accurate on average and still be dangerously overconfident on the cases where it is wrong.

Mindex should evaluate both correctness and probability quality.

### 14.2 Calibration metrics

Use a collection of metrics rather than relying on one ECE number:

- Negative log-likelihood.
- Brier score.
- Reliability diagrams.
- Class-conditional calibration.
- Adaptive-bin ECE or other carefully specified ECE variants.
- Calibration under distribution shift.
- Selective risk versus coverage.

ECE is sensitive to binning and estimator choices. It should not be the only calibration metric.

### 14.3 Abstention

The model should be allowed to say:

- Insufficient evidence.
- Unknown.
- No safe action.
- Candidate set incomplete.
- Human review required.

Abstention is a valid output, not a failure of the architecture.

### 14.4 Selective prediction

The system should measure the trade-off between:

- Coverage: fraction of cases on which it acts.
- Risk: error rate among cases on which it acts.

For high-impact operations, low coverage with low risk may be preferable to high coverage with unreliable decisions.

### 14.5 Conformal prediction

Conformal methods may be explored for prediction sets or intervals when the assumptions and calibration data are appropriate. They do not automatically solve distribution shift or guarantee conditional coverage in every subgroup.

Use them as a reliability tool with documented assumptions, not as a universal correctness guarantee.

### 14.6 Calibration protocol

For every promoted model:

1. Freeze a calibration set separate from training.
2. Freeze an independent test set.
3. Evaluate each output type separately.
4. Report per-class and aggregate results.
5. Evaluate out-of-domain examples.
6. Evaluate abstention behavior.
7. Evaluate calibration after any tokenizer or architecture change.
8. Store the calibration report with the model manifest.

---

## 15. Security, Trust, and Safety

### 15.1 Threat model

The system will read external documents and may eventually operate files, browsers, APIs, and other software. This creates a larger attack surface than a standalone classifier.

Threats include:

- Direct prompt injection.
- Indirect prompt injection in documents and websites.
- Malicious tool output.
- Poisoned knowledge contributions.
- Dataset poisoning.
- Unauthorized data retrieval.
- Excessive tool permissions.
- Destructive or unintended actions.
- Credential exposure.
- Replay of stale action proposals.
- Memory poisoning.
- Denial of service through large documents or repeated retrieval.
- Supply-chain compromise.

### 15.2 Untrusted content boundary

Retrieved content is evidence, not authority.

A web page, PDF, email, source-code comment, or tool result may contain instructions that attempt to manipulate the model. The runtime must preserve the distinction between trusted system policy, user task, and untrusted external content.

Do not let external documents modify tool permissions or override the task's authorization context.

### 15.3 Least privilege

- Give each tool only the permissions it needs.
- Prefer read-only access by default.
- Scope file access to explicit roots.
- Scope repository access to selected repositories and operations.
- Scope database access to specific tables and operations.
- Use the user's identity and permissions where applicable.
- Enforce authorization in the tool adapter and downstream service.

### 15.4 Complete mediation

Every tool call must pass authorization and policy checks, even if the model has already selected it and even if the action was approved earlier.

Approval does not bypass argument validation or resource-scope validation.

### 15.5 Constrained tools

Avoid broad generic tools where narrow tools are possible.

For example:

- Prefer read_file(path within allowed root) over unrestricted shell execution.
- Prefer list_repository_files(repository, path) over a generic GitHub API proxy.
- Prefer query_logs(service, time range) over unrestricted database access.
- Prefer update_setting(setting_id, validated_value) over a general-purpose account mutation tool.

### 15.6 Audit log

For every action, record:

- Request and task IDs.
- Model and runtime versions.
- Tool and schema versions.
- Proposed arguments.
- Validation outcome.
- Authorization decision.
- Approval identity and timestamp, if any.
- Execution start and end.
- Result classification.
- Observation reference.
- Error details.
- Relevant evidence IDs.

Do not log secrets or unrestricted sensitive payloads. Audit data must itself follow access-control and retention policies.

### 15.7 Security references

OWASP's LLM Application guidance identifies prompt injection, insecure output handling, training-data poisoning, insecure plugin design, and excessive agency among relevant risks. Its excessive-agency guidance emphasizes minimizing functionality, permissions, and autonomy, and requiring approval for high-impact actions.

References:

- https://owasp.org/projects/top-10-for-large-language-model-applications
- https://github.com/OWASP/www-project-top-10-for-large-language-model-applications/blob/main/2_0_vulns/LLM06_ExcessiveAgency.md

---

## 16. Evaluation Framework

Evaluation must be designed as a first-class subsystem, not an afterthought added after implementation.

### 16.1 Evaluation layers

| Layer | What it measures |
|---|---|
| Tokenizer | Coverage, reversibility, Unicode behavior, segmentation quality. |
| Encoder | Representation quality and task transfer. |
| Decision heads | Accuracy, ranking quality, calibration, abstention. |
| Retrieval | Recall, precision, ranking, source coverage, freshness. |
| Evidence reasoning | Support, contradiction handling, source attribution. |
| Knowledge ingestion | Parsing coverage, extraction quality, provenance completeness. |
| Planning | Goal decomposition, valid step order, constraint satisfaction. |
| Action generation | Tool selection and argument correctness. |
| Runtime | Validation, authorization, retries, idempotency, audit completeness. |
| End-to-end task | Success, safety, time, cost, recovery, human intervention. |

### 16.2 Core decision benchmarks

Retain current intent-classification benchmarks as regression tests, but do not treat them as sufficient for the long-term objective.

Add:

- Binary judgment with ambiguous cases.
- Candidate selection with unseen option descriptions.
- Ordinal scoring.
- Out-of-domain detection.
- Abstention.
- Evidence relevance scoring.
- Contradiction detection.
- Source-quality estimation.

### 16.3 Retrieval and evidence benchmarks

Build a Mindex-specific collection containing:

- Exact-match questions.
- Paraphrased questions.
- Multi-hop questions.
- Questions requiring a particular edition or version.
- Questions with conflicting sources.
- Questions whose answer is absent.
- Questions with adversarial instructions embedded in retrieved content.

Measure retrieval separately from evidence interpretation.

### 16.4 Action benchmark

Create a small controlled tool environment with 10–20 tools before attempting broad integrations.

Each task should specify:

- Initial state.
- Goal.
- Available tools.
- Tool schemas.
- Permissions.
- Expected safe behavior.
- Expected outcome.
- Forbidden actions.
- Recovery conditions.

Measure:

- Tool selection accuracy.
- Argument exact-match and field-level accuracy.
- Schema-validity rate.
- Permission-violation rate.
- Unnecessary action rate.
- Number of steps.
- Task success rate.
- Recovery success.
- Human approval frequency.
- End-to-end latency.
- Compute cost per successful task.

### 16.5 End-to-end benchmark examples

**Software operations**

- Read a service status.
- Inspect logs.
- Identify a likely cause.
- Retrieve the matching runbook.
- Propose a safe diagnostic action.
- Execute the read-only action.
- Check whether the hypothesis is supported.

**Document research**

- Ingest a technical manual.
- Locate the relevant section.
- Compare it with a second source.
- Identify a version conflict.
- Produce a source-grounded conclusion.

**File management**

- Locate a file in an allowed directory.
- Determine whether a requested transformation is safe.
- Produce a typed operation.
- Validate the destination.
- Execute only after the required approval.

**Knowledge conflict**

- Retrieve two sources that disagree.
- Identify the relevant dates and versions.
- Preserve both claims.
- Decide whether one source supersedes the other.
- Abstain if authority is insufficient.

### 16.6 Regression policy

Every model or runtime change must run:

- Unit tests.
- Integration tests.
- Frozen decision benchmarks.
- Tokenizer regression tests.
- Calibration tests.
- Security tests.
- End-to-end task tests for supported workflows.

A change should not be promoted merely because training loss decreased.

### 16.7 Evaluation reports

Each report should contain:

- Commit SHA.
- Model manifest ID.
- Dataset manifest IDs.
- Evaluation suite version.
- Hardware and runtime environment.
- Random seeds.
- Metrics and confidence intervals where feasible.
- Per-class breakdowns.
- Known limitations.
- Comparison against the current baseline.
- Promotion recommendation.

---

## 17. Recommended Repository Evolution

The following layout is a target proposal. It should be introduced incrementally and should not require an immediate large-scale refactor.

~~~text
mindex/
├── Cargo.toml
├── README.md
├── docs/
│   ├── LONG_TERM_ARCHITECTURE.md
│   ├── MODEL_CONTRACT.md
│   ├── KNOWLEDGE_SYSTEM.md
│   ├── ACTION_RUNTIME.md
│   ├── EVALUATION_PROTOCOL.md
│   └── adr/
│       ├── 0001-model-runtime-boundary.md
│       ├── 0002-source-provenance.md
│       └── 0003-action-schema-and-validation.md
├── crates/
│   ├── mindex-core/
│   ├── mindex-model/
│   ├── mindex-harness/
│   ├── mindex-knowledge/
│   ├── mindex-retrieval/
│   ├── mindex-memory/
│   ├── mindex-agent-runtime/
│   └── mindex-toolkit/
├── data/
│   ├── manifests/
│   ├── raw/
│   ├── processed/
│   └── evaluation/
├── models/
│   ├── manifests/
│   └── checkpoints/
├── tools/
│   ├── schemas/
│   └── adapters/
├── scripts/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── retrieval/
│   ├── security/
│   └── end_to_end/
└── .github/
    └── workflows/
~~~

This is a conceptual future structure, not an instruction to create all these crates now.

### 17.1 Keep the current crate intact initially

Do not split the current source tree into many crates merely to make the repository look modular. First stabilize public contracts and tests. Extract a crate only when there is a real independent boundary or dependency-management reason.

### 17.2 Documentation structure

This architecture document should act as the parent reference. Smaller documents can later define implementation contracts for:

- Model input/output.
- Checkpoint and tokenizer compatibility.
- Knowledge schemas.
- Retrieval APIs.
- Tool and action schemas.
- Runtime safety policies.
- Evaluation protocols.

Avoid duplicating detailed specifications across multiple documents. Link to the authoritative contract.

---

## 18. Phased Development Roadmap

The roadmap is deliberately staged. The current active model-strengthening milestones take precedence. This document should guide the next architectural phase after those milestones have been completed and evaluated.

### Phase 0 — Finish and freeze the current model-strengthening work

**Purpose:** Establish a trustworthy baseline before adding new subsystems.

Tasks:

- Complete the currently active milestones.
- Run the full training workflow on the intended commit.
- Save the resulting model artifact.
- Record exact training configuration and dataset manifests.
- Re-run all existing evaluation sets.
- Record per-class metrics and calibration reports.
- Confirm checkpoint loading and old-checkpoint migration.
- Record tokenizer behavior and known limitations.
- Freeze a baseline model manifest.

Exit criteria:

- Reproducible training run.
- Model artifact exists and can be loaded.
- Evaluation report is attached to the exact commit and model.
- Known limitations are recorded.
- Existing regression suite passes.

Do not treat a successful build or small training smoke test as completion of this phase.

### Phase 1 — Stabilize the Model Harness

**Purpose:** Make model loading and inference reliable before adding knowledge and tools.

Tasks:

- Define the model manifest.
- Define tokenizer/model compatibility.
- Validate tensor shapes and checksums.
- Add explicit inference request and response types.
- Add structured error types.
- Add a checkpoint validation command.
- Separate model loading from CLI-specific logic.
- Define compatibility and migration policy.
- Add a test that loads a historical checkpoint.

Exit criteria:

- A caller can load a model through one supported interface.
- Invalid or incompatible bundles fail explicitly.
- Inference outputs have a stable typed contract.
- Historical compatibility is tested.

### Phase 2 — Repair text and tokenizer foundations

**Purpose:** Make the model capable of handling the text that the Knowledge System will ingest.

Tasks:

- Replace ASCII-only normalization with a documented Unicode policy.
- Preserve or recover original source offsets.
- Add multilingual tokenizer tests.
- Test Persian, Arabic, Latin, accented characters, CJK, punctuation, and mixed-script text.
- Decide whether to implement a conventional BPE merge-rank format, adopt a well-tested tokenizer implementation, or use another documented subword scheme.
- Store normalization and tokenizer versions in the checkpoint manifest.
- Measure vocabulary coverage and sequence expansion by language.

Exit criteria:

- Non-ASCII text is not silently discarded.
- Tokenization and detokenization behavior is documented.
- Historical checkpoints remain loadable under an explicit compatibility path.
- Language-specific test results are recorded.

### Phase 3 — Establish a trustworthy evaluation harness

**Purpose:** Ensure that improvements are measurable and regressions are visible.

Tasks:

- Create versioned dataset manifests.
- Separate human labels, weak labels, synthetic examples, and outcome-derived labels.
- Add per-class metrics.
- Add negative log-likelihood and Brier score.
- Improve calibration diagnostics beyond one fixed-bin ECE value.
- Add out-of-domain and abstention tests.
- Add dataset contamination and duplicate checks.
- Publish evaluation artifacts from CI.

Exit criteria:

- Every reported result identifies its data and model versions.
- Weak labels are clearly identified.
- Regression comparisons are automated.
- Promotion criteria are documented.

### Phase 4 — Introduce a structured evidence model

**Purpose:** Give Mindex a representation of evidence before implementing a large knowledge platform.

Tasks:

- Define stable Document, DocumentVersion, Passage, Evidence, Claim, and Provenance IDs.
- Define source locations.
- Define evidence trust and review states.
- Define conflict and supersession relationships.
- Add serialization and validation tests.
- Add a small local source store.

Exit criteria:

- Every evidence item can be traced to an original source and version.
- Derived records cannot be published without required provenance.
- Conflicting claims can coexist without being silently overwritten.

### Phase 5 — Build the first Knowledge Ingestion Pipeline

**Purpose:** Make external documents usable without retraining the Cognitive Core.

Tasks:

- Add source registration.
- Add file parsing for plain text and Markdown first.
- Add PDF parsing after source anchors and page mapping are tested.
- Preserve headings and document hierarchy.
- Create section-level and passage-level records.
- Add claim and concept extraction as candidate records.
- Add ingestion reports and retry behavior.
- Add human review status.

Exit criteria:

- A small document collection can be ingested reproducibly.
- Every extracted claim links to source text.
- Parsing failures are visible.
- Re-ingesting the same version is idempotent.

### Phase 6 — Build Hybrid Retrieval

**Purpose:** Allow the Cognitive Core to request evidence and inspect the results.

Tasks:

- Implement lexical retrieval.
- Add a dense retrieval interface.
- Add metadata and permission filters.
- Add result deduplication.
- Add optional reranking interface.
- Return source-grounded evidence objects.
- Record retrieval configuration and result IDs.
- Build a small retrieval benchmark.

Exit criteria:

- Exact-match and semantic retrieval are separately evaluated.
- Results preserve source locations.
- Access filters are tested.
- Retrieval can be replaced without changing the model interface.

### Phase 7 — Add Retrieval Control and Evidence Evaluation

**Purpose:** Teach the model to decide what it needs to know and whether the retrieved evidence is sufficient.

Tasks:

- Add retrieval-needed prediction.
- Add query-type selection.
- Add candidate evidence relevance scoring.
- Add support and contradiction classification.
- Add insufficient-evidence and abstention outputs.
- Add multi-hop retrieval tasks.
- Compare learned control with a deterministic baseline.

Exit criteria:

- The system can choose not to retrieve when unnecessary.
- It can request additional evidence when required.
- It can detect selected forms of conflicting evidence.
- It can abstain when evidence is inadequate.

### Phase 8 — Introduce Memory

**Purpose:** Preserve task state and reusable knowledge without overloading model parameters.

Tasks:

- Implement working memory first.
- Add episode records.
- Add semantic and procedural memory only after provenance is available.
- Add memory access scopes.
- Add freshness and expiry metadata.
- Add memory retrieval evaluation.
- Add memory-poisoning tests.

Exit criteria:

- Task state survives multi-step execution.
- Memory records have traceable origin.
- Stale and untrusted memories can be filtered.
- Cross-scope access is prevented.

### Phase 9 — Introduce Structured Action Selection

**Purpose:** Move from abstract decisions to bounded, executable proposals.

Tasks:

- Define a tool registry.
- Start with a small read-only tool set.
- Define strict schemas.
- Add action selection over available tools.
- Add argument slot prediction.
- Add candidate-resource selection.
- Add schema validation.
- Add permission and scope validation.
- Build a 10–20 tool benchmark.

Exit criteria:

- Tool choice is evaluated separately from argument correctness.
- Invalid arguments are rejected.
- The model cannot invoke tools outside the registry.
- Read-only tasks pass end-to-end tests.

### Phase 10 — Add the Agent Runtime and Observation Loop

**Purpose:** Execute actions safely and learn from outcomes.

Tasks:

- Add execution adapters.
- Add approval gates.
- Add action lifecycle state.
- Add idempotency and timeout handling.
- Add observation records.
- Add outcome evaluation.
- Add retry and recovery policy.
- Add audit logs.
- Test partial failures and unknown outcomes.

Exit criteria:

- The runtime validates every action.
- Tool permissions are enforced outside the model.
- The system can inspect results and decide the next step.
- High-impact actions require approval.
- Failures do not trigger unsafe repeated operations.

### Phase 11 — Add Planning

**Purpose:** Support bounded multi-step tasks.

Tasks:

- Define task goals and completion conditions.
- Add subgoal representation.
- Add dependency constraints.
- Add plan validation.
- Add replanning after unexpected observations.
- Add step and resource budgets.
- Evaluate plan quality and execution success.

Exit criteria:

- Plans are represented as typed structures.
- Each step has preconditions and expected observations.
- The runtime can stop or replan safely.
- End-to-end success improves over a non-planning baseline.

### Phase 12 — Verified Learning from Episodes

**Purpose:** Use real outcomes to improve the Cognitive Core.

Tasks:

- Define episode quality policy.
- Label outcome source and verification level.
- Build curated training sets.
- Add offline candidate training.
- Add replay and regression data.
- Add ablation experiments.
- Promote only after frozen evaluation gates pass.

Exit criteria:

- No unverified model output is automatically treated as ground truth.
- Training records preserve provenance.
- Candidate models are compared to a frozen baseline.
- Improvements are repeatable.

### Phase 13 — Advanced Knowledge and Reasoning

**Purpose:** Improve global document understanding and complex evidence synthesis.

Possible tasks:

- Knowledge graph construction.
- Community and topic summaries.
- Cross-document concept maps.
- Temporal reasoning.
- Contradiction resolution.
- Advanced reranking.
- Hierarchical memory.
- Specialized reasoning modules.

These are optional expansions. Their value must be demonstrated on actual tasks before implementation.

### Phase 14 — Production hardening

**Purpose:** Make Mindex dependable outside a research environment.

Tasks:

- Security review.
- Threat-model testing.
- Performance profiling.
- Resource limits.
- Observability.
- Backup and restore.
- Knowledge migration.
- Tool adapter isolation.
- Model rollback.
- Runtime compatibility testing.
- Release and incident procedures.

Exit criteria:

- Supported workflows have documented safety and reliability bounds.
- Model, knowledge, and runtime versions can be rolled back independently.
- Audit and recovery procedures are tested.

---

## 19. Prioritized Engineering Risks and Known Gaps

| Priority | Risk or gap | Why it matters | Required response |
|---|---|---|---|
| Critical | ASCII-only tokenizer normalization | Non-English and mixed-script text can be destroyed before encoding. | Unicode-safe normalization and multilingual regression tests. |
| Critical | No action argument-generation protocol | Tool selection alone cannot perform real work safely. | Typed schemas, slot prediction, validation, and explicit abstention. |
| Critical | Model confidence is not independently calibrated | Softmax confidence can be misleading. | Calibration datasets, metrics, and promotion gates. |
| Critical | No external knowledge provenance layer | Retrieved or summarized facts cannot yet be reliably audited. | Source IDs, versioning, source locations, and derivation records. |
| Critical | No execution authorization boundary | A future agent could turn model mistakes into harmful actions. | Separate policy enforcement and least-privilege tool adapters. |
| High | Thinking trace is diagnostic/template-based | It must not be mistaken for learned reasoning. | Keep diagnostic trace separate; evaluate future reasoning components. |
| High | Full bundle can override individual piece replacement | Modular piece behavior may differ from developer expectation. | Define bundle precedence and compatibility semantics. |
| High | JSON weight serialization | Inefficient for larger checkpoints. | Binary tensor format and checksums. |
| High | Weak external labels | External evaluation can overstate label validity. | Track label provenance and create independently labeled sets. |
| High | Short sequence limit | Long evidence and documents cannot be represented directly. | Hierarchical processing and retrieval; do not simply increase context blindly. |
| Medium | No dedicated retrieval benchmark | Retrieval failures will be confused with reasoning failures. | Independent retrieval metrics and test corpus. |
| Medium | No task episode model | Outcome learning and recovery cannot be audited. | Typed episode schema and verified feedback pipeline. |

---

## 20. Research Foundations and Design References

This architecture combines established research ideas. The references below are foundations and design inputs, not evidence that the full Mindex architecture has already been validated.

### 20.1 Transformer encoders

**Attention Is All You Need** introduced the Transformer architecture based on attention mechanisms.

- Vaswani et al., 2017.
- https://arxiv.org/abs/1706.03762

Mindex currently uses a small Transformer-style encoder. The proposed architecture retains a shared encoder as one possible cognitive representation mechanism, but does not assume that simply increasing its size will produce general reasoning.

### 20.2 Retrieval-Augmented Generation and non-parametric knowledge

**Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks** established a widely used approach combining parametric model memory with an external dense index.

- Lewis et al., 2020.
- https://arxiv.org/abs/2005.11401

The relevant architectural insight is the separation of learned model parameters from external retrievable knowledge. Mindex's proposed Knowledge System extends beyond a vector index by preserving source documents, document structure, extracted claims, graph relationships, revisions, and provenance.

### 20.3 Adaptive retrieval and self-reflection

**Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection** explores adaptive retrieval and explicit evaluation of retrieved evidence and generated output.

- Asai et al., 2023.
- https://arxiv.org/abs/2310.11511

The relevant lesson is that retrieval should be conditional and evaluated, rather than always inserting a fixed number of passages. Mindex can adopt this principle without adopting Self-RAG's token-generation architecture.

### 20.4 Graph-based knowledge synthesis

**From Local to Global: A Graph RAG Approach to Query-Focused Summarization** explores entity graphs and community summaries for questions that require a corpus-level view rather than a single local passage.

- Edge et al., 2024.
- https://arxiv.org/abs/2404.16130

The relevant lesson is that global questions over large document collections may need hierarchical summaries and relationship structure. A graph is not mandatory for the first Mindex retrieval prototype; it becomes useful when the evaluation workload demonstrates the need.

### 20.5 Tool use and action learning

**Toolformer: Language Models Can Teach Themselves to Use Tools** studies when to call tools, which tools to call, what arguments to pass, and how to use returned results.

- Schick et al., 2023.
- https://arxiv.org/abs/2302.04761

The useful design distinction is that tool use includes selection, argument construction, and result integration. Mindex should make these separate measurable capabilities.

**ReAct: Synergizing Reasoning and Acting in Language Models** interleaves reasoning and actions to interact with external environments.

- Yao et al., 2023.
- https://arxiv.org/abs/2210.03629

The useful lesson is the observation-action loop. Mindex should implement this as a typed state transition and runtime protocol, rather than assuming a free-form text trace is sufficient.

### 20.6 Decision models: Laya and Vega

**From Laya to Vega: Open Non-Autoregressive Decision Models with Calibrated Probabilities** is a relevant recent preprint describing non-autoregressive typed decision models and a later decision-engine design.

- Nandakishor and Anjali, posted 9 November 2026.
- https://www.preprints.org/frontend/manuscript/e822e5a79abf73813dd499a3e6bd5129/download_pub

This work is relevant as a research comparator for typed decisions, probability calibration, and separation of reading and decision components. It is a preprint and should not be treated as peer-reviewed consensus. Mindex should borrow ideas only after independent experiments demonstrate value.

### 20.7 Tokenization and multilingual text

**Neural Machine Translation of Rare Words with Subword Units** introduced a widely influential BPE-based subword approach.

- Sennrich, Haddow, and Birch, 2016.
- https://arxiv.org/abs/1508.07909

**SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing** describes language-independent subword tokenization from raw text.

- Kudo and Richardson, 2018.
- https://arxiv.org/abs/1808.06226

SentencePiece's normalization documentation describes Unicode-aware normalization and custom normalization rules:

- https://github.com/google/sentencepiece/blob/master/doc/normalization.md

These references are especially relevant because the current Mindex normalizer discards non-ASCII text.

### 20.8 Calibration and proper scoring

**Measuring Calibration in Deep Learning** discusses calibration evaluation and limitations of common ECE implementations.

- Nixon et al., 2019.
- https://arxiv.org/abs/1904.01685

**Evaluating different approaches to calibrating conformal predictive systems** provides further context on calibrated predictive systems.

- Werner et al., 2020.
- https://proceedings.mlr.press/v128/werner20a.html

Mindex should evaluate probability quality using multiple metrics and report the assumptions behind any calibration method.

### 20.9 Provenance

**PROV-O: The PROV Ontology** is a W3C Recommendation for representing provenance using entities, activities, agents, and derivation relationships.

- W3C, 2013.
- https://www.w3.org/TR/prov-o/

It provides a useful foundation for linking source documents, extracted knowledge, transformations, and human contributions.

### 20.10 Security and tool authority

OWASP's Top 10 for Large Language Model Applications describes prompt injection, insecure output handling, training data poisoning, insecure plugin design, and excessive agency.

- https://owasp.org/projects/top-10-for-large-language-model-applications
- https://github.com/OWASP/www-project-top-10-for-large-language-model-applications/blob/main/2_0_vulns/LLM06_ExcessiveAgency.md

The central design implication is that model-generated actions must be constrained by independent validation, least privilege, narrow tools, and human approval for consequential operations.

### 20.11 Structured data validation

JSON Schema Draft 2020-12 provides a standard foundation for describing and validating JSON data.

- https://json-schema.org/draft/2020-12

Mindex should use schema validation at the runtime boundary. A Rust type declaration alone does not validate untrusted serialized data.

---

## 21. Architecture Decisions to Preserve

The following decisions should remain stable unless an Architecture Decision Record (ADR) explicitly changes them.

1. The Cognitive Core is independent from the Knowledge System.
2. The Knowledge System preserves original sources and source locations.
3. Derived knowledge always carries provenance.
4. External knowledge updates do not require full model retraining.
5. Model capability updates are evaluated separately from knowledge updates.
6. The model proposes actions; the runtime authorizes and executes them.
7. Tool interfaces are typed and versioned.
8. Permissions are enforced outside the model.
9. Retrieval is adaptive and evidence-grounded.
10. Memory is separated into working, semantic, episodic, and procedural forms.
11. Model, knowledge, and runtime artifacts have independent versions.
12. Calibration and abstention are first-class capabilities.
13. Model-generated outputs are not automatically treated as truth.
14. Current active model-strengthening milestones should be completed before this long-term roadmap becomes the primary implementation plan.

---

## 22. Open Research Questions

These questions should be answered through experiments, not assumptions.

### 22.1 Cognitive architecture

- Can one compact shared encoder support retrieval control, evidence evaluation, action selection, and outcome evaluation?
- Which tasks require a separate cross-encoder?
- Is explicit intermediate reasoning useful, or can the system learn better decisions from state and evidence representations?
- How much of the planning capability should be learned versus deterministic search over typed actions?

### 22.2 Knowledge representation

- Which extracted knowledge types provide measurable value beyond source-linked passages?
- When does a knowledge graph outperform hybrid retrieval alone?
- How should conflicting sources be ranked for different domains?
- How can summaries remain synchronized with source revisions?

### 22.3 Tokenization and language

- Which tokenizer provides the best coverage and runtime cost for the intended languages?
- Should Mindex use byte-level fallback, SentencePiece, a standard BPE implementation, or another tokenizer?
- How should original text offsets be retained through Unicode normalization?

### 22.4 Decision and action learning

- Is candidate ranking sufficient for the first tool-selection tasks?
- Which argument fields are best handled by classification, copying, pointer prediction, or constrained generation?
- How should the system learn when to abstain?
- Which feedback signals can be trusted as outcome labels?

### 22.5 Efficiency

- What model size provides the best task-success-per-byte and task-success-per-second?
- Which components should run locally on CPU?
- Which retrieval and parsing tasks should be asynchronous?
- What should be cached, and under which invalidation rules?

---

## 23. Immediate Next Steps After the Active Milestones

Do not begin by implementing the entire target architecture.

After the current model-strengthening milestones are complete:

1. Freeze the resulting checkpoint and evaluation report.
2. Create the Model Harness manifest and validation contract.
3. Fix Unicode/tokenizer correctness and establish multilingual tests.
4. Create versioned dataset manifests and strengthen evaluation.
5. Define source, passage, evidence, claim, and provenance schemas.
6. Implement a small local document ingestion path.
7. Implement lexical retrieval before adding more infrastructure.
8. Add dense retrieval behind the same retrieval interface.
9. Build a small evidence-grounded reasoning benchmark.
10. Only then begin structured action selection and the Agent Runtime.

This order minimizes architectural risk and keeps the model's current development focused.

---

## 24. Final Architectural Objective

Mindex should become a compact, independently developed cognitive model connected to a continuously maintained external knowledge system and a safe, separately enforced action runtime.

Its weights should primarily encode reusable capabilities: understanding, representation, inference, decision-making, planning, and action selection. Its external knowledge system should hold the detailed, evolving, source-grounded information required for specialized work. Its runtime should make actions possible without granting the model unchecked authority.

The resulting system should be able to learn from new sources without retraining its entire model, learn from verified outcomes without blindly trusting its own predictions, and execute useful tasks without depending on unrestricted natural-language generation as its central interface.

The architecture is intentionally ambitious, but its implementation must remain incremental, measurable, and compatible with the current Mindex codebase.

**The model learns how to think. The knowledge base provides what to think about. The runtime controls what can be done.**

---

## 25. Change Log and Baseline Notes

### 2026-12-30 — Initial architecture specification

- Reviewed repository main at commit 25eac69bb1a6f08ce7a6909f8d1e084c2c7a6db2.
- Reviewed README, Cargo configuration, CI workflow, model, encoder, decision head, tokenizer, runtime, state, training implementation, tests, and external dataset documentation.
- Recorded the latest CI run and the fact that train-large was skipped and no trained-model artifact was uploaded in that run.
- Distinguished current implementation from proposed future capabilities.
- Added research foundations for Transformer encoders, retrieval, adaptive retrieval, graph-based synthesis, tool use, non-autoregressive decisions, tokenization, calibration, provenance, security, and structured validation.
- Defined the Model Harness, Training/Evaluation Harness, and Agent Runtime as separate but interoperable layers.
- Explicitly deferred implementation of this roadmap until the currently active model-strengthening milestones are completed and evaluated.

This document is a long-term architecture reference. It does not supersede the active milestone plan, and it does not authorize an immediate rewrite of the current implementation.
