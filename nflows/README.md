# ai as a reusable NFlow package

`nexssflow` keeps provider protocols, HTTP requests, credentials, timeouts, and normalized errors in Go, while NFlow defines orchestration, routing graphs, and reusable workflow logic. This checkout uses Flow `v0.127.2`; the `nflow` runtime/CLI is installed separately from the Go module.

## Load the package

For a single-file inventory of registered actions, generated named routes, schema/tool metadata, embedded modules, host setup, and side-effect boundaries, see [`ai_public_command_catalog.nflow`](ai_public_command_catalog.nflow). Its default pipeline returns static catalog data only.

From a workflow in this checkout:

```nflow
@require ../ as ai {
    timeout: "30s"
}
```

Set `LLM_PROVIDER` to any provider supported by `engine/llm`, and provide `LLM_MODEL`; no workflow picks a provider or model silently. `LLM_BASE_URL` and `LLM_API_KEY` are optional overrides. `openai-compatible` is available for custom Chat Completions endpoints. `ai.decide` additionally requires a driver with the structured/native or supported JSON-mode capability it needs. `api_key_env` and `decision_api_key_env` are environment-variable names, never secret values. Accepted options are `provider`, `model`, `api_key_env`, `timeout`, `base_url`, `decision_provider`, `decision_model`, `decision_api_key_env`, and `decision_base_url`.

## Typed actions

The library exports `ai.prompt`, `ai.prompt.schema`, `ai.schemas.get`, `ai.schemas.list`, `ai.tool_specs`, `ai.tool_specs.list`, `ai.team`, `ai.decide`, `ai.cost.estimate`, `ai.image.generate`, and the bounded `ai.weights.adapters`, `ai.weights.inspect`, and `ai.weights.patch` actions. Each action has a typed contract. `ai.prompt` returns content, model/provider, token counts, usage, and explicitly carried IDs/context; it does not merge arbitrary Flow state fields. `ai.team` executes two or more declared role turns sequentially and returns typed role outputs and per-turn usage.

`ai.image.generate` uses the provider-neutral `engine/image` contract and requires the host to inject an `ImageProviderBuilder` through `HostServices.ImageBuilder` or `NewBundleWithProviderBuilders`; the core does not select a vendor SDK. Per-call `provider`, `model`, and `base_url` fields let the host builder route requests. A missing model falls back to the bundle's `GlobalOptions.DefaultModel`, and an omitted base URL falls back to its configured default.

```nflow
{ provider: "image-provider", model: "image-model", prompt: "A red bicycle by a lake" } -> ai.image.generate
```

### Parallel creative image board

[`examples/creative_image_board.nflow`](examples/creative_image_board.nflow) accepts a typed named request (`request: !CreativeImageBrief`) and uses the schema field name directly as the JSON key. It runs three independent `ai.prompt` calls for composition, palette, and lighting, synthesizes their notes into one image prompt, then calls `ai.image.generate`. It demonstrates Flow v0.127.2 `&` parallelism and the typed image action; it does not include GPU discovery or placement fallback from the attached prototype. The separate [`examples/sd_turbo_image.nflow`](examples/sd_turbo_image.nflow) demonstrates stable-diffusion.cpp's native async generation API, recipe selection, model-file IDs, and job polling. Because the examples are in `nflows/examples/`, their local checkout requirement is `@require ../../ as ai`; the repository-root Go bundle is under `nexssflow/`. A released remote requirement should use Flow's canonical `TARGET@VERSION` spelling only after that release includes the image action.

The host must configure an LLM provider for `ai.prompt` and inject an image provider through `HostServices.ImageBuilder` or `NewBundleWithProviderBuilders`. Replace the example's image provider/model identifiers with routes understood by that host. Prefer URL-backed image responses so the workflow passes asset references; the typed provider contract also accepts base64, which can make the returned Flow payload large.

### SD-Turbo model selection through stable-diffusion.cpp

[`examples/sd_turbo_image.nflow`](examples/sd_turbo_image.nflow) accepts an opaque `model_file_id` from the current server's `GET /sdcpp/v1/model-files` catalog and sends it with the `sd-turbo` recipe to `ai.image.generate`. The adapter submits `POST /sdcpp/v1/img_gen`, polls the returned job, and returns its image data. Model Manager can own the chosen download root and file transfer; the application host must expose that root to `sd-server`, ensure the checkpoint is visible in the `model` slot, and pass the server-issued file ID. AI does not install/start sd-server or infer runtime readiness from a completed download.

## Function tools from NFlow metadata

Avoid repeating provider JSON in a prompt request. A pipeline becomes an LLM-callable function only when it declares both `:tool-schema=SchemaName` and `:tool-description="..."`. The pipeline's name becomes the function name, the description comes from its modifier, and `ai.tool_specs` converts the referenced `@schema` into provider-ready parameters. Prefix the schema name with `!` (for example, `:tool-schema=!NoArguments`) to emit `additionalProperties: false` and request strict provider-side argument enforcement. Add `:tool-result-schema=ResultSchema` to validate the host-produced tool result before it is sent back to the model; this result contract is never included in the vendor tool declaration. This tool-argument schema is independent of the pipeline's request/response signature, so internal task envelopes and dispatch metadata need not be exposed to the model. A schema with an empty body, such as `@schema NoArguments {}`, represents a zero-property object.

`ai.tool_specs.list` returns the generated declarations as a typed `[]llm.ToolSpec`, ready to pass to `ai.prompt`. The optional host-only `result_schema` is a JSON-shaped object within that typed declaration, so the pipeline can project tool specs without exposing methods as data. The original `ai.tool_specs` action remains available for map-based workflows: it preserves current state and adds `ai_tool_specs` to its dynamic map result. Prefer the list action when calling typed actions; a dynamic map projection is intentionally not treated as a statically typed tool slice.

```nflow
@schema CountArguments {
  query! string
}
@pipeline count_words
  :tool-schema=!CountArguments
  :tool-description="Count words in the supplied query."
  # pipeline implementation
@end

@pipeline ask
  ai.tool_specs.list as tools
  -> { user: "Use the available count_words tool to count a supplied query.", tools: tools } -> ai.prompt
@end
```

Only explicitly annotated pipelines are exposed. The schema is compiled from NFlow metadata during materialization, and a missing schema or description is a compile-time error. `ai.prompt.schema` accepts the ordinary prompt fields plus `schema: "SchemaName"` and binds a visible `@schema` directly, without an `ai.schemas.get` step or a manually constructed JSON Schema map. When visible declarations are present, a literal schema name in named action arguments is checked at compile time; projected or dynamic inputs are checked at runtime before provider construction. Existing `ai.prompt` requests with inline `output_schema` remain supported. `ai.schemas.get` and `ai.schemas.list` remain useful when a workflow needs to inspect, project, or pass a JSON-shaped contract. Output contracts default to strict provider enforcement; set `output_schema_mode: "best_effort"` only when you accept local validation for unsupported or unknown provider/model capabilities. See the [provider capability matrix and schema rules](../docs/structured-outputs.md).

```nflow
@schema Answer {
  answer! string
}
@pipeline ask
  { user: "Answer with a short JSON object.", schema: "Answer" } -> ai.prompt.schema
@end
```

`ai.prompt.schema` uses the bundle's default provider/model configuration. When a prompt needs a particular named route, call `llm.NAME` directly and pass the schema name there; no separate route selector is needed.

## Named LLM instances

Declare reusable prompt actions directly in NFlow with `@llm NAME { provider: "...", model: "...", api_key_env: "...", base_url: "..." }`, then call them as `llm.NAME`. Each declaration has its own provider, model, optional endpoint, timeout, and API-key environment-variable name; secret values stay in the environment. When `api_key_env` is explicit, a missing or empty variable fails instead of silently using a provider-wide fallback key. Use Flow's `as NAME` pipeline binding to pass a response into later turns. See [`examples/three_named_groq.nflow`](examples/three_named_groq.nflow) for a three-key conversation.

A named route action also accepts `schema: "SchemaName"`, binding a visible `@schema` without a separate `ai.schemas.get` step. This keeps route and output contract together, while each prompt can remain a reusable pipeline:

```nflow
@schema PromptRequest {
  Task! string
}
@schema Answer {
  answer! string
}
@llm fast {
  provider: "groq"
  model: "your-fast-model"
  api_key_env: "GROQ_FAST_API_KEY"
}
@llm accurate {
  provider: "openai"
  model: "your-schema-capable-model"
  api_key_env: "OPENAI_ACCURATE_API_KEY"
}
@pipeline quick_answer(request: !PromptRequest)
  llm.fast(user: request.task, schema: "Answer")
@end
@pipeline careful_answer(request: !PromptRequest)
  llm.accurate(user: request.task, schema: "Answer")
@end
```

`api_key_env` is the environment-variable name, not the key itself; set each named variable in the host environment. The older bundle-wide settings remain the default for `ai.prompt` and `ai.prompt.schema`.

### Named routes from `@config`

With a Flow version that provides the generic directive-config helper, a named
route can take its options from a flattened `@config.load` section or a host
config passed with `nflow run --config app.yaml`:

```nflow
@config.load:path="../config.yaml" :prefix="occ"

@llm generator from_config "occ.generator"

@llm reviewer from_config "occ.generator" {
  model: "review-model"
  timeout: "90s"
}
```

The section uses the same option names as the block: `provider`, `model`,
`api_key_env`, `base_url`, `timeout`, `max_tokens`, and `temperature`.
`max_tokens` and `temperature` are default sampling values applied when a call
omits those fields; an explicit per-call value wins. Inline block values
override the loaded section, host `--config` values override source defaults,
and a complete section needs no block. Extra or unknown keys are rejected.
`@config.load` must appear before the consuming `@llm`. Source-mode `nflow run`
compiles on the next invocation and sees edits; a built standalone binary does
not reload configuration.

Treat `@llm` declarations as trusted-workflow configuration: the workflow selects an environment-variable name and may select a `base_url`, so an untrusted workflow author could direct an available secret to an attacker-controlled endpoint. This package does not enforce an allowlist of accessible secrets or destinations. Shared or untrusted execution requires host-side secret isolation and allowlisting of permitted credentials and endpoints; do not expose broad process environment secrets to those workflows.

### Local Qwen3.5 through an OpenAI-compatible provider

[`examples/qwen35_openai_compatible.nflow`](examples/qwen35_openai_compatible.nflow) uses the named `@llm` mechanism with `provider: "openai-compatible"`; it does not add a Qwen-specific provider. It pins [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) to immutable revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, downloads that revision locally, and targets a loopback vLLM Chat Completions endpoint. The workflow's served model alias, endpoint, timeout, and optional credential environment-variable name are configurable. No model files or live service are needed by the example's fake-provider integration test.

`ai.decide` requires a positive `max_output_tokens` cap. Anthropic's official Structured Outputs API (`decision_provider: "anthropic"`) receives the cap in `max_tokens` and a typed JSON Schema in `output_config.format`. OpenAI, Gemini, xAI, DeepSeek, and Inception chat (`decision_provider: "inception-chat"`) use locally validated JSON-mode adapters; the cap is sent using each provider's documented field, and reported output usage above the cap is rejected. The documented Inception native `/v1/decisions` and TypeSafe `/v1/systemone` request schemas expose no provider-enforced output cap, so those native adapters fail closed before HTTP dispatch. JSON mode is not claimed to be equivalent to a native decision endpoint or schema-constrained output. Unverified provider names are rejected rather than silently adapted.

The decision action validates the candidate allowlist and returns a typed `DecisionResponse` with ordered `[]DecisionAnswer`; NFlow owns the routing graph and branch behavior. See [`decision_route.nflow`](decision_route.nflow) for a working `match` example. NFlow `@schema` field names are declared in snake_case and used directly without `json` tags. The workflow uses `ai.nflow.view` only after typed action outputs, then branches on `decision_result.answers[0].choice`. `ai.cost.estimate` uses `max_output_tokens` as the nested decision's completion-cost basis, but it does not bill, reserve, or authorize selector spend. The application host guard must approve and reserve cost before provider dispatch.

## Vector retrieval and grounded answers

The bundle also exposes `ai.retrieval.index`, `ai.retrieval.search`, `ai.retrieval.delete`, and `ai.rag.answer`. Each has a concrete Go request/response type; `ai.rag.answer` returns the exact source chunks supplied to the model. Retrieved excerpts are marked as untrusted reference data, and the answer action does not claim to verify model-generated citations. All index/search/delete operations require a namespace, which callers should treat as an authorization and data-isolation boundary.

Hosts inject a configured `retrieval.Service` when building the bundle. The service owns AI policy (chunking, embeddings, search, and prompt assembly); its `VectorIndex` is the adapter boundary, while generic persistence belongs in `nexssp/storage`.

```go
service, err := retrieval.NewService(retrieval.Config{}, embedder, vectorIndex)
if err != nil {
    return err
}
bundle, err := nexssflow.NewBundleWithServices(globalOptions, providerBuilder, service)
if err != nil {
    return err
}
```

[`retrieval_rag.nflow`](retrieval_rag.nflow) contains strict, snake_case `@schema` contracts and reusable pipelines for indexing, deletion, search, and answering. Its root pipeline runs `answer`; the integration test executes each pipeline through Flow `v0.127.2` using an in-memory index and fake embedder/provider. A host must inject the retrieval service before running the example. `MemoryIndex` is only for tests and local demonstrations; production persistence should use a host-selected adapter.

## Conversation memory and host-approved skills

The [`memory_skills_route.nflow`](memory_skills_route.nflow) example uses typed named request signatures while routing among `ai.memory.reply`, `ai.skills.get` plus `ai.prompt`, and `ai.skills.draft`. The NFlow `@symbols` keep route/scope labels finite, and the memory error handler uses `input.user_id` to preserve the original routed identity.

Memory working history always stays scoped to both `user_id` and `conversation_id`. The explicit `memory_scope` field controls only long-term recall/promotion: `conversation` stays in that conversation, while `user` is shared across that user's conversations. Omission preserves the legacy conversation-scoped behavior. The host must set both identity fields from authenticated session state; the long-term adapter must honor `UserID`, with user-scoped calls receiving an empty `ConversationID`.

Create the skills catalog at startup and inject it with the memory service. Approved skills are top-level `<lowercase-name>.md` files from a host-selected directory, loaded as plain instruction text with a bounded count and size. `ai.skills.get` and `ai.skills.list` see only that immutable startup snapshot. `ai.skills.draft` validates the name, text, UTF-8 and size, then writes inert JSON into a separate draft directory; it cannot edit the active catalog or activate itself. A host operator must review a draft, deliberately install approved content in the active directory, and reload the catalog. Skill text is never executed by this package.

```go
catalog, err := skills.New(skills.Config{
    Directory:      "./skills/approved",
    DraftDirectory: "./skills/drafts",
})
if err != nil {
    return err
}
bundle, err := nexssflow.NewBundleWithHostServices(globalOptions, providerBuilder, nexssflow.HostServices{
    Retrieval: retrievalService,
    Memory:    memoryService, // host-owned stores and an explicit completer
    Skills:    catalog,
})
```

See [`../memory/README.md`](../memory/README.md) for scope-aware backend contracts and [`../skills`](../skills) for loader behavior and tests. This host-service injection does not create provider credentials or storage adapters for the application.

## Checkpoint weights (bounded adapter)

The bundle embeds [`lib/weights.nflow`](lib/weights.nflow), which provides `weights.pipeline.list_adapters`, `weights.pipeline.inspect`, and `weights.pipeline.patch` after the module is imported. Implemented adapters are `safetensors.scalar-delta.v1` for single or standard indexed-sharded SafeTensors and `gguf.float-scalar-delta.v1` for a single little-endian GGUF v2/v3 file. Paths are workspace-relative to the process working directory and confined through Nexss `kernel/xfs`; outputs are distinct from all source files.

```nflow
@require github.com/nexssp/ai v0.7.0 as ai
@include ai:nflows/lib/weights.nflow AS weights

{
  model: {
    model_id: "local-experiment-a",
    format: "safetensors",
    adapter: "safetensors.scalar-delta.v1",
    path: "models/base.safetensors"
  },
  include_sha256: true,
  sample_elements: 4
} -> weights.pipeline.inspect
```

Set `include_sha256: true` on inspection, then pass that exact `sha256` in a separate patch call with a caller-supplied `edits` list. For a sharded SafeTensors input, pass the `.safetensors.index.json` path; its digest covers the index and every referenced shard. Use one writer per output path; non-overwrite commits are atomic and reject a competing creator, but concurrent writers that explicitly set `overwrite: true` are not coordinated. Prefer versioned output indexes for sharded checkpoints: replacing an index leaves its previous shard files intact so existing readers are not broken, and cleanup is an operator responsibility. GGUF edits are limited to F16, BF16, F32, and F64 tensors; recognized quantized blocks are preserved but not edited or dequantized, and GGUF split bundles are rejected. PyTorch `.pt`/`.pth`/`.bin` checkpoints are rejected because no safe non-executing tensor-only reader is included; the code does not invoke pickle or Python. Model IDs are opaque labels; the core does not branch by model name. The weights actions do not load or architecture-validate models, generate WSP proposals, score outputs, or evaluate held-out behavior; the optional llama.cpp wrapper below only runs local generations for manual review. See the [standalone inspection workflow](weights_inspect.nflow) and [weights guide](../weights/README.md) for the detailed support matrix and security boundary.

## Local llama.cpp evaluation

The AI bundle also exports [`lib/llama_cpp.nflow`](lib/llama_cpp.nflow), a typed wrapper around Flow's existing `external.exec` action. Flow's standard native bundle already registers `external.exec`, so this project does not add a second subprocess implementation or download a platform-specific executable. Install/build `llama-cli` and obtain the GGUF files through your own trusted process; the workflow accepts the local executable and model paths and does not fetch either one.

```nflow
@require github.com/nexssp/ai as ai
@include ai:nflows/lib/llama_cpp.nflow AS llama_cpp

{
  llama_cli_path: "llama-cli", # or a path to an already-installed local executable
  model_path: "models/base.gguf",
  prompt: "Question: What is the capital of France? Answer:",
  n_predict: 15,
  temperature: 0.0
} -> llama_cpp.pipeline.evaluate
```

The wrapper passes separate argv strings (`-m`, model, `-p`, prompt, and the bounded generation settings); it does not interpolate a shell command. It returns the CLI's raw `stdout`, `stderr`, and exit metadata instead of stripping the prompt or guessing which output is the answer. [`examples/weights/llama_cpp_compare.nflow`](examples/weights/llama_cpp_compare.nflow) runs the same prompt against a baseline and candidate and returns both raw outputs for manual review. Repeat that comparison over a predeclared validation set; this example does not score quality, establish a causal improvement, or release/deploy a model.

Important: `external.exec` runs arbitrary host processes. Treat it as a privileged capability and use only trusted workflows; do not expose it to untrusted tenants or allow an LLM to choose the executable. The local llama.cpp installation and model remain operator-managed. The GGUF editing adapter still edits only supported unquantized float tensors; quantized tensors are preserved, not edited. Inference compatibility and held-out behavior must be checked independently.

## Reusable critic workflow

The bundle embeds and exports `nflows/lib/critic.nflow`; import it without copying the module:

```nflow
@include ai:nflows/lib/critic.nflow AS critic
{
    goal: "Check whether this output answers the request safely.",
    output: "The proposed output to review."
} -> critic.pipeline.review
```

The critic sends the goal and proposed output as explicit prompt context and asks for JSON text with `approved`, `score`, `critique`, and `defects` fields. Importing the module does not run the review. Other fixtures include [`critic.nflow`](critic.nflow), [`roles.nflow`](roles.nflow), and [`parallel_roles.nflow`](parallel_roles.nflow).

## Checks

The tests use fake providers and need no live API credentials:

```sh
task test
```
