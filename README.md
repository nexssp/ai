# Nexss AI

Reusable Go packages for LLM providers, Nexss Flow workflows, and host-integrated conversation memory.

The repository is the Go module [`github.com/nexssp/ai`](https://github.com/nexssp/ai). Select a release tag or branch explicitly in Go dependencies and NFlow `@require` declarations; pin a commit when you need a reproducible source snapshot.

## Install

This module declares Go `1.27.3` in [`go.mod`](go.mod). Add the current branch to a Go application with:

```sh
go get github.com/nexssp/ai@main
```

## Quick start: call a model from Go

Choose any supported driver and model ID for your account or local server. `openai-compatible` is an optional driver for custom endpoints that implement the Chat Completions protocol.

```sh
export LLM_PROVIDER="your-provider-name"
export LLM_MODEL="your-model-id"
# Optional for services without a built-in endpoint or credential variable.
export LLM_BASE_URL="https://your-endpoint.example/v1"
export LLM_API_KEY="your-api-key"
```

```go
package main

import (
    "context"
    "fmt"
    "log"
    "os"

    "github.com/nexssp/ai/engine/llm"
)

func main() {
    provider, err := llm.NewProvider(os.Getenv("LLM_PROVIDER"), llm.Config{
        BaseURL:      os.Getenv("LLM_BASE_URL"),
        APIKey:       os.Getenv("LLM_API_KEY"),
        DefaultModel: os.Getenv("LLM_MODEL"),
    })
    if err != nil {
        log.Fatal(err)
    }

    response, err := provider.Complete(context.Background(), llm.Request{
        Messages: []llm.Message{{
            Role:    llm.RoleUser,
            Content: "Explain what a Go interface is in one sentence.",
        }},
    })
    if err != nil {
        log.Fatal(err)
    }

    fmt.Println(response.Content)
}
```

A request can override its model and include messages, temperature, maximum tokens, JSON mode, tool definitions, an assistant `output_schema`, or a typed reasoning-effort value where the selected provider/model supports it. `ai.prompt` accepts either its `user`/`system` shorthand or explicit `messages` history; use history to preserve assistant tool calls and matching tool results. It maps tools natively for OpenAI-compatible routes, Anthropic, Gemini, and Ollama, validates historical and returned tool arguments, and checks declared host tool-result schemas before dispatch. Output and tool-argument schemas use the same recursive JSON Schema contract; `output_schema_mode` defaults to `strict`, while `best_effort` is an explicit local-validation fallback when provider enforcement is unsupported or unknown. Provider/model capability caveats—including schema-plus-tools combinations, tool-choice differences, and the local-default behavior of `ollama_cloud`—are documented in the [structured-output capability matrix](docs/structured-outputs.md). Streaming remains text-only for schemas and tools; the package does not switch providers or insert datatype coaching into prompts.

## Local deterministic OpenAI-compatible mock

Run the small standard-library-only mock with an ordered script. Plain strings are assistant content; response objects can include `content`, function `tool_calls`, or an OpenAI-shaped `error` with an optional HTTP `status`:

```sh
go run github.com/nexssp/ai/cmd/mock-openai@main \
  -listen 127.0.0.1:8765 \
  -responses '["Analyst draft.",{"content":"Looking up a place.","tool_calls":[{"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{\"city\":\"Warsaw\"}"}}]},{"status":400,"error":{"message":"Scripted failure","type":"invalid_request_error","code":"mock_error"}}]'
```

It serves `POST /v1/chat/completions` and returns one configured reply per request; an exhausted list is an explicit error. Point an `openai-compatible` provider at `http://127.0.0.1:8765/v1`. It makes no provider calls and needs no real API key. It accepts only loopback IP literals (`127.0.0.0/8` or `::1`) and rejects other bind addresses. Stop it with Ctrl+C.

## Packages

| Package | What it provides |
| --- | --- |
| [`engine/image`](engine/image) | Modality-specific image generation provider interface and request/response types. |
| [`engine/image/stablediffusioncpp`](engine/image/stablediffusioncpp) | HTTP adapter for stable-diffusion.cpp's native asynchronous image-generation and model-selection API. |
| [`engine/llm`](engine/llm) | Provider interfaces and implementations, chat and streaming requests, model discovery, provider chains and routing helpers, structured decision DTOs, and externally configured cost estimates. |
| [`gateway`](gateway) | An application-composable provider gateway with per-request route selection, pre-dispatch gates, and content-free outcome hooks. |
| [`retrieval`](retrieval) | Namespace-scoped vector indexing/search and source-grounded RAG over an injected embedder and vector-index adapter. See the [retrieval guide](retrieval/README.md). |
| [`weights`](weights) | Workspace-confined inspection and checksum-bound scalar edits for single or indexed sharded SafeTensors and one GGUF file; no model-family validation, inference, WSP proposals, or evaluation. PyTorch pickle checkpoints are rejected. See the [weights guide](weights/README.md). |
| [`nexssflow`](nexssflow) | A Nexss Flow v0.127.2+ bundle named `ai` with typed prompt/image/team/decision/cost/retrieval/RAG/weights, memory, and skills actions; provider and host services can be injected by the application. See the [NFlow guide](nflows/README.md). |
| [`memory`](memory) | A host-side hybrid conversation-memory service with bounded Redis working history and application-supplied long-term memory and LLM adapters. Long-term `memory_scope` is explicit (`conversation` or `user`). See the [memory guide](memory/README.md). |
| [`skills`](skills) | A bounded host-approved Markdown catalog plus validated, inert JSON drafts that require separate host review and activation. See the [skills guide](skills/README.md). |
| [`extensions/ai_assist`](extensions/ai_assist) | An experimental placeholder bundle. Its asynchronous error-analysis hook is currently a TODO; it does not provide working model analysis yet. |

### Providers and models

`llm.NewProvider` supports these provider names and aliases:

- **OpenAI-compatible chat APIs:** `openai-compatible`, `openai`, `groq`, `nvidia`, `nim`, `deepseek`, `openrouter`, `lmstudio`, `vllm`, `xai`, and `inception`.
- **Provider-specific APIs:** `anthropic` / `claude`, `gemini` / `google`, and `ollama` / `ollama_cloud`.

Presets contain endpoints and credential environment names only. Model IDs are supplied by the caller or provider configuration, or fetched from a live provider catalog. If discovery is unavailable, the library returns an error rather than inventing a fallback model. `openai-compatible` has no preset endpoint or vendor-specific credential name: supply `BaseURL` and `APIKey` yourself. Named drivers can use their documented credential environment variables; Ollama can be used locally without an API key. Override preset endpoints with `llm.Config.BaseURL` and consult the selected service for model names and API compatibility.

### Image generation provider boundary

The [`engine/image`](engine/image) package defines a small `Provider.Generate` contract with a model label, prompt, and optional typed recipe/file selection, returning images as URLs or base64 data. The [`stablediffusioncpp`](engine/image/stablediffusioncpp) adapter calls `POST /sdcpp/v1/img_gen`, polls `GET /sdcpp/v1/jobs/{id}`, bounds response size, supports optional bearer authentication, and returns the server's base64 image data. A selection carries a recipe ID and opaque model-file IDs returned by the server's `/sdcpp/v1/model-files` catalog; without one, the server's current model is used. `SDTurboConfig` follows the current upstream `sd-turbo` recipe: 512x512 PNG, one step, and `txt_cfg=1` (stable-diffusion.cpp's CFG-disabled convention) in the native request. This adapter was checked against release [`master-1257-9496c7b`](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1257-9496c7b), source commit `9496c7b72441f32fc82c5628110cc4a408000b3e`; its [API guide](https://github.com/leejet/stable-diffusion.cpp/blob/master-1257-9496c7b/examples/server/api.md) documents native job submission, model-file IDs, and asynchronous polling. The matching [Windows CUDA 12 x64 release archive](https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1257-9496c7b/sd-master-9496c7b-bin-win-cuda12-x64.zip) contains `sd-server.exe`.

The host still supplies the adapter through `HostServices.ImageBuilder` (or `NewBundleWithProviderBuilders`) and owns download paths, runtime binary provisioning, process lifecycle, and readiness. For Model Manager integration, the host must expose the selected model root to `sd-server` (for example with `--model-dir`), ensure the downloaded checkpoint appears in the server's model-file catalog for the recipe's `model` slot, and pass its returned opaque file ID in `model_selection`. This AI package does not translate Model Manager filesystem paths into sd.cpp catalog IDs or start/configure the server. The example assumes the current SD-Turbo recipe is available; configure the actual server root in the Flow request. See [`sd_turbo_image.nflow`](nflows/examples/sd_turbo_image.nflow) and its end-to-end fake-server test.

For the model, use Stability AI's official [`stabilityai/sd-turbo`](https://huggingface.co/stabilityai/sd-turbo) checkpoint [`sd_turbo.safetensors`](https://huggingface.co/stabilityai/sd-turbo/resolve/main/sd_turbo.safetensors). The current upstream [`sd-turbo` recipe](https://github.com/leejet/stable-diffusion.cpp/blob/master-1257-9496c7b/examples/server/recipes/sd-turbo.json) points to that official repository and requires a single-file checkpoint; the release's [SD model guide](https://github.com/leejet/stable-diffusion.cpp/blob/master-1257-9496c7b/docs/models/sd.md) documents single-file SD 1.x/2.x checkpoints. The official file is 5,214,561,328 bytes (4.86 GiB, F32), which is larger than either of your GPUs' individual VRAM before runtime overhead. Its actual fit/performance with offloading is not established by this patch. The Stability AI model card says `guidance_scale=0.0` for Diffusers; the current stable-diffusion.cpp recipe uses `cfg_scale=1` as its no-guidance setting, which is why the adapter sends `txt_cfg=1`.

### Decision-capable models and providers

`ai.decide` requires a positive `max_output_tokens` cap. Cap-aware chat adapters pass that cap to the provider API (`max_tokens` for OpenAI-compatible and Anthropic APIs; `maxOutputTokens` for Gemini) and reject responses whose reported output usage exceeds it. The documented native Inception `/v1/decisions` and TypeSafe `/v1/systemone` APIs have no provider-enforced output-token cap, so those adapters fail closed before dispatch; use a cap-aware chat adapter such as `inception-chat` instead. Inception's [Decisions API](https://docs.inceptionlabs.ai/capabilities/decisions) and TypeSafe's [System One request schema](https://docs.typesafe.ai/api/system-one) document their current request fields.

Anthropic is supported through its official [Structured Outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) API: `decision_provider: "anthropic"` sends the typed per-question schema in `output_config.format`. Choose a model from Anthropic's currently supported structured-output model list; no model ID is selected automatically.

The same typed `DecisionProvider` contract can use locally validated JSON-mode chat adapters with `openai`, `gemini`, `xai`, and `deepseek`. Their official APIs document structured or JSON output capabilities: [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs), [Gemini structured outputs](https://ai.google.dev/gemini-api/docs/structured-output), [xAI structured outputs](https://docs.x.ai/developers/model-capabilities/text/structured-outputs), and [DeepSeek JSON Output](https://api-docs.deepseek.com/guides/json_mode/). The current adapter asks for JSON, parses the answer into Go structs, and checks declared question/choice IDs and extraction spans locally; it does not send each vendor's stricter schema format. Malformed, blank, undeclared, or out-of-allowlist answers return an error rather than triggering a fallback.

### Rate cards and cost estimates

The default rate-card catalog is empty. The library does not bundle model IDs, token rates, currencies, or billing windows. Load a rate card from application-managed YAML, a file, or a URL before relying on estimates. Each configured card must declare a currency, globally or on the card; unknown or currency-less rates remain unknown rather than appearing as zero-cost.

```yaml
currency: EUR
models:
  exact-model-id-from-provider:
    peak:
      prompt_per_1k: 0.0
      prompt_cache_hit_per_1k: 0.0
    comp_per_1k: 0.0
```

Replace the zeroes and model ID with values verified for the account and provider; they are placeholders, not published prices. If pricing differs by time, configure the `window` and `off_peak` fields as appropriate. `ai.cost.estimate` requires the exact `rate_card_id` and `expected_currency`; for a nested decision, its completion-token basis must equal `max_output_tokens`, so the estimate uses the same cap sent to the provider. Explicit-card estimates round up to the next micro-unit. The estimate action only calculates and reports a number: it does not bill, reserve, authorize a selector, or enforce a budget. The application host guard must approve and reserve selector cost before dispatching a decision. Neither it nor `llm.CalculateCostForRateCard` selects a candidate or retries a failed call.

## Use from Nexss Flow

The Flow bundle is provided by `github.com/nexssp/ai/nexssflow`. In a workflow, select the latest published release (`v0.7.0`) and replace the chat model placeholder with an ID supported by the configured account:

```nflow
@require github.com/nexssp/ai v0.7.0 as ai {
    timeout: "30s"
}

{
    user: "Explain what a Go interface is in one sentence.",
    max_tokens: 160,
    temperature: 0.2
} -> ai.prompt
```

`api_key_env` and `decision_api_key_env` are **environment-variable names**, not secret values. The Flow bundle accepts `provider`, `model`, `api_key_env`, `timeout`, `base_url`, `decision_provider`, `decision_model`, `decision_api_key_env`, and `decision_base_url` as `@require` options. For environment-based setup, set `LLM_PROVIDER` to any supported provider name and `LLM_MODEL` to a model available through it. `LLM_BASE_URL` and `LLM_API_KEY` optionally override endpoint and credential; named providers can also use their usual credential variables. `LLM_API_KEY_ENV` can name another variable containing the key. Explicit per-call values override `@require`, which overrides environment values. A provider must be selected—there is no hidden vendor default. Configure `LLM_DECISION_PROVIDER` and `LLM_DECISION_MODEL` independently for decisions; `ai.decide` is available only through drivers with the structured/native or supported JSON-mode capability it needs. `LLM_DECISION_BASE_URL` can override that endpoint. There is no implicit candidate-model fallback. `base_url` must be an absolute HTTP(S) URL. You can also use a local requirement while developing in this checkout; included workflows use `@require ../` from the `nflows/` directory. The Flow runtime or CLI is separate from this Go module.

To route across several configured providers/models, inject the existing [`gateway`](gateway) through `nexssflow.NewBundleWithProviderBuilder`; the application owns its route table, selector, gates, and any fallback policy. The `gateway` package does not choose a vendor or model by itself.

### Typed Flow actions

Each action has a Go request struct and a typed result. `ai.prompt` accepts a non-empty `user`, optional `system`, provider/model/base URL, token and sampling settings, JSON mode, reasoning effort, candidate and attempt IDs, an explicit nested `context`, and optional exact `rate_card_id`/`expected_currency` attribution with caller token estimates. When pricing metadata is supplied, it must match the configured card for the explicit model before provider dispatch. Its `PromptResult` echoes candidate/attempt and pricing identity and reports actual provider usage. Accounting fields are host metadata and are not sent in provider wire payloads. It does **not** merge arbitrary input keys into the result; carry information needed later in the named `context` field.

`ai.image.generate` sends the prompt, selected model label, and optional `model_selection` (`recipe` plus opaque `models` file IDs) to the host-injected image provider and returns the provider name, model, and images. Provider, model, and base URL are explicit routing inputs; the image provider builder owns route selection. Image responses must contain at least one image, represented by a URL or base64 data. For stable-diffusion.cpp, `model_selection` uses the native API's per-job recipe/file selection; if omitted, the server's current model is authoritative. The model label remains reporting metadata.

Set `stream: true` on `ai.prompt` for text-only generation. The action emits each provider chunk as an `llm.EventTokenDelta` to a sink attached with `llm.WithStreamSink(ctx, sink)` and still returns the accumulated text in `PromptResult.Content`. Streaming requests cannot include tools or `output_schema`; structured tool selection remains a normal completion. The current `Provider.Stream` contract does not include final usage, so streamed results set `usage_available: false` and leave token usage and cost unknown rather than reporting a zero-cost completion.

`ai.team` runs two or more declared role turns **in order** during one Flow invocation. Each role needs a unique `name`, a `role`, and `instructions`; it may override provider, model, base URL, and reasoning effort. Every role sees the original goal and earlier role answers. `TeamResult` includes the goal, typed role turns, transcript, final content/model, aggregate token counts, and per-turn usage. Cost is left per turn because roles may use different currencies or rate cards. This is temporary in-run orchestration, not a persistent agent, session, or memory store.

`ai.decide` requires a separately configured provider and model plus a positive `max_output_tokens` value. Its provider completion may retry transient failures: the OpenAI-compatible, Anthropic, Gemini, and Ollama adapters default to two retries with exponential backoff. Set `max_retries` in the NFlow `@require` options to a positive number to choose the retry limit, or a negative value (for example, `-1`) to disable adapter retries; when omitted or set to zero, the default remains two retries. Embedded Go callers can set `llm.Config.MaxRetries` directly with the same semantics. Each retry is another provider request and may incur cost; decision actions themselves do not retry, change candidate routes, or fall back. Its optional pricing metadata stays separate from model identity and is echoed with the attempt ID. Its `allowed_ids` constrain choice criteria and answers to the supplied candidate IDs; the action validates the choice, but it does not own the application's routing graph, budget policy, selector authorization/reservation, or fallback. Keep those controls in the application host guard and caller's NFlow graph. The runnable [`decision_route.nflow`](nflows/decision_route.nflow) uses `ai.nflow.view` only after typed action results, then branches on `decision_result.answers[0].choice`. Its strict request schema expects typed `decision_allowed_ids` and `decision_questions` fields alongside the candidate attempts. NFlow `@schema` identifiers and input maps are declared directly in snake_case and need no `json` tags; the view is only for typed Go outputs.

A decision request uses typed question definitions. For example, the workflow fixture supplies `state`, `allowed_ids`, and a `choice` question with an explicit candidate description for each ID. `ai.decide` returns the model, typed answers, probabilities/spans where supplied, and per-call usage. For a nested decision, `ai.cost.estimate` requires the completion-token basis to equal `max_output_tokens`; missing, invalid, or mismatched caps are rejected. It includes the configured currency only when the exact rate card matches and remains a calculation, not a billing or reservation gate.

The exported embedded module [`nflows/lib/critic.nflow`](nflows/lib/critic.nflow) defines `critic.pipeline.review`; import it and call the pipeline without copying the module into an application:

```nflow
@include ai:nflows/lib/critic.nflow AS critic

{
    goal: "Check whether this output answers the request safely.",
    output: "The proposed output to review."
} -> critic.pipeline.review
```

The critic sends the goal and proposed output as explicit prompt context and asks for JSON text with `approved`, `score`, `critique`, and `defects` fields. Importing the module does not run the review. Other examples are [`nflows/critic.nflow`](nflows/critic.nflow) for a standalone wrapper, [`nflows/roles.nflow`](nflows/roles.nflow) for ordered roles, and [`nflows/parallel_roles.nflow`](nflows/parallel_roles.nflow) for independent prompts composed in parallel by Flow before synthesis.

## Conversation memory

The `memory` package is a host-side service, not a `.nflow` bundle. It combines recent scoped turns from a `WorkingStore` with optional relevant results from a `LongTermStore`, constructs the prompt, and calls an injected `Completer`. Redis is the included working-history backend; applications provide their own semantic-memory adapter and LLM completer. Importance-based promotion uses a simple keyword scorer by default, which can be replaced with an application-specific scorer. There is no built-in LEANN adapter, scheduler, or active-scope discovery. See [`memory/README.md`](memory/README.md) for setup, request flow, promotion, and failure handling.

## Vector retrieval and RAG

The `retrieval` package adds deterministic character-based chunking, batched embedding, namespace-scoped vector search, document replacement/deletion, and a basic RAG answer flow using any `llm.Provider` or the AI gateway. `retrieval.VectorIndex` is an AI-owned adapter boundary; generic persistence stays in `nexssp/storage`. The included `MemoryIndex` is for tests and local demos only—there is no persistent vector database adapter, reranker, or token-aware chunker in this increment. The answer prompt treats passages as untrusted data and returns the exact source chunks supplied to the model; model-generated citations are not independently validated. See the [retrieval guide](retrieval/README.md).

## Checkpoint weight editing

The `weights` package and `ai.weights.*` NFlow actions provide bounded file editing for single or standard indexed-sharded SafeTensors and one little-endian GGUF v2/v3 file. They inspect tensor metadata, optionally hash/sample supported floats, and apply caller-supplied scalar deltas to new outputs. SafeTensors supports F16, BF16, F32, and F64 edits; GGUF supports those same float types, validates recognized fixed/block layouts, and preserves quantized blocks without editing or dequantizing them. GGUF split files and PyTorch `.pt`/`.pth`/`.bin` checkpoints are not supported; PyTorch's pickle-based object graph is rejected rather than executed. Inputs and outputs are confined to the process working directory through Nexss `kernel/xfs`; patching requires the exact inspected source digest and never overwrites a source member. Model IDs are opaque labels and there is no model-name branching. The exported [`llama_cpp` NFlow helper](nflows/lib/llama_cpp.nflow) uses Flow's existing privileged `external.exec` action to run a locally managed `llama-cli` and compare baseline/candidate outputs; it downloads no executable or model and makes no quality claim. This remains **a bounded editing primitive plus a local smoke-evaluation path, not a general Weight-Space Programming optimizer**. See the [weights guide](weights/README.md), [standalone inspection workflow](nflows/weights_inspect.nflow), and [NFlow modules](nflows/lib/weights.nflow).

## Development

The repository's contribution guide routes development checks through [Task](https://taskfile.dev); see [`CONTRIBUTING.md`](CONTRIBUTING.md) for tool setup and contribution rules. Useful targets include:

```sh
task setup
task test
task ci
```

`task test` runs the short Go test suite; `task ci` runs lint and uncached race-enabled tests. Tests use fake providers and do not require live LLM credentials. The project is licensed under [Apache-2.0](LICENSE).
