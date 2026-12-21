// Package nexssflow exposes reusable AI actions to Flow v0.127.2 and newer.
package nexssflow

import (
	"fmt"
	"slices"
	"strconv"
	"time"

	"github.com/nexssp/flow/compiler"
	schemaext "github.com/nexssp/flow/extensions/schema"
	"github.com/nexssp/kernel/action"
	"github.com/nexssp/kernel/xerr"

	siaimodules "github.com/nexssp/ai"
	"github.com/nexssp/ai/engine/llm"
	"github.com/nexssp/ai/evaluation"
	"github.com/nexssp/ai/memory"
	"github.com/nexssp/ai/retrieval"
	"github.com/nexssp/ai/skills"
)

const (
	ID                 = "ai"
	flowStringTypeName = "string"
)

const (
	criticModule   = "nflows/lib/critic.nflow"
	weightsModule  = "nflows/lib/weights.nflow"
	llamaCppModule = "nflows/lib/llama_cpp.nflow"
)

var acceptedOptions = []string{
	"provider", "model", "api_key_env", "timeout", "base_url",
	"decision_provider", "decision_model", "decision_api_key_env", "decision_base_url",
	"max_retries",
}

func init() {
	compiler.Register(ID, Bundle)
}

// GlobalOptions are supplied by Flow's @require options block.
type GlobalOptions struct {
	APIKeyEnv         string
	Timeout           time.Duration
	MaxRetries        int
	DefaultModel      string
	Provider          string
	BaseURL           string
	DecisionAPIKeyEnv string
	DecisionModel     string
	DecisionProvider  string
	DecisionBaseURL   string
}

// HostServices contains host-owned runtime integrations exposed to NFlow.
// ImageBuilder selects image-generation providers. Skills are read from a
// host-approved directory; generated drafts remain inert.
type HostServices struct {
	Retrieval       *retrieval.Service
	EvaluationStore evaluation.Store
	Memory          *memory.Service
	Skills          *skills.Catalog
	ImageBuilder    ImageProviderBuilder
}

// LLMDecl contains the per-call values accepted by ai.prompt.
type LLMDecl struct {
	Provider string
	Model    string
	BaseURL  string
}

// DecisionDecl selects the separately configured decision-capable provider.
type DecisionDecl struct {
	Provider string
	Model    string
	BaseURL  string
}

// Bundle exposes AI actions as a Flow v0.127.2 library using canonical names.
func Bundle(raw map[string]string) compiler.Bundle {
	global, err := options(raw)
	builder := providerBuilder(buildProvider)
	services := HostServices{}
	if err != nil {
		builder = func(GlobalOptions, LLMDecl) (llm.Provider, error) { return nil, err }
		services.ImageBuilder = failedImageProviderBuilder(err)
	}
	return bundleWithHostServices(global, builder, services)
}

// NewBundleWithProviderBuilder creates an AI Flow bundle whose prompt, team,
// and named LLM actions use a host-supplied provider builder. Hosts can use it
// to inject a gateway while retaining the standard typed actions and default
// decision provider builder.
func NewBundleWithProviderBuilder(global GlobalOptions, builder ProviderBuilder) (compiler.Bundle, error) {
	if builder == nil {
		return compiler.Bundle{}, xerr.Validation("ai: provider builder is required")
	}
	return bundleWithBuilder(global, builder), nil
}

// NewBundleWithProviderBuilders creates a Flow bundle with host-supplied text
// and image provider builders. It is the extension point for image providers;
// this module does not select or construct a vendor image model itself.
func NewBundleWithProviderBuilders(global GlobalOptions, builder ProviderBuilder, imageBuilder ImageProviderBuilder) (compiler.Bundle, error) {
	if builder == nil {
		return compiler.Bundle{}, xerr.Validation("ai: provider builder is required")
	}
	if imageBuilder == nil {
		return compiler.Bundle{}, xerr.Validation("ai: image provider builder is required")
	}
	return NewBundleWithHostServices(global, builder, HostServices{ImageBuilder: imageBuilder})
}

// NewBundleWithServices creates a Flow bundle with an injected retrieval
// service and provider builder. The service owns the embedder and vector index;
// a host may use retrieval.NewMemoryIndex for tests/demos or provide an adapter
// backed by its selected persistence implementation.
func NewBundleWithServices(global GlobalOptions, builder ProviderBuilder, service *retrieval.Service) (compiler.Bundle, error) {
	if builder == nil {
		return compiler.Bundle{}, xerr.Validation("ai: provider builder is required")
	}
	if service == nil {
		return compiler.Bundle{}, xerr.Validation("ai: retrieval service is required")
	}
	return bundleWithHostServices(global, builder, HostServices{Retrieval: service}), nil
}

// NewBundleWithHostServices creates a Flow bundle with host-owned runtime
// integrations. Only the text provider builder is required; image generation
// is enabled when HostServices.ImageBuilder is supplied.
func NewBundleWithHostServices(global GlobalOptions, builder ProviderBuilder, services HostServices) (compiler.Bundle, error) {
	if builder == nil {
		return compiler.Bundle{}, xerr.Validation("ai: provider builder is required")
	}
	return bundleWithHostServices(global, builder, services), nil
}

func options(raw map[string]string) (GlobalOptions, error) {
	for name := range raw {
		if !slices.Contains(acceptedOptions, name) {
			return GlobalOptions{}, xerr.Validation(fmt.Sprintf("ai: unknown @require option %q", name))
		}
	}
	global := GlobalOptions{
		APIKeyEnv:         raw["api_key_env"],
		Timeout:           60 * time.Second,
		DefaultModel:      raw["model"],
		Provider:          raw["provider"],
		BaseURL:           raw["base_url"],
		DecisionAPIKeyEnv: raw["decision_api_key_env"],
		DecisionModel:     raw["decision_model"],
		DecisionProvider:  raw["decision_provider"],
		DecisionBaseURL:   raw["decision_base_url"],
	}
	if raw["max_retries"] != "" {
		retries, err := strconv.Atoi(raw["max_retries"])
		if err != nil {
			return global, xerr.Validation(fmt.Sprintf("ai: invalid max_retries %q; expected an integer", raw["max_retries"]), err)
		}
		global.MaxRetries = retries
	}
	if raw["timeout"] != "" {
		d, err := time.ParseDuration(raw["timeout"])
		if err != nil {
			return global, xerr.Validation(fmt.Sprintf("ai: invalid timeout %q", raw["timeout"]), err)
		}
		if d <= 0 {
			return global, xerr.Validation("ai: timeout must be positive")
		}
		global.Timeout = d
	}
	return global, nil
}

func bundleWithBuilder(global GlobalOptions, builder providerBuilder) compiler.Bundle {
	return bundleWithHostServices(global, builder, HostServices{})
}

func bundleWithBuilders(global GlobalOptions, builder providerBuilder, decisions decisionProviderBuilder) compiler.Bundle {
	return bundleWithBuilderAndServices(global, builder, decisions, HostServices{})
}

func bundleWithHostServices(global GlobalOptions, builder providerBuilder, services HostServices) compiler.Bundle {
	return bundleWithBuilderAndServices(global, builder, buildDecisionProvider, services)
}

func bundleWithBuilderAndServices(global GlobalOptions, builder providerBuilder, decisions decisionProviderBuilder, services HostServices) compiler.Bundle {
	imageBuilder := services.ImageBuilder
	if imageBuilder == nil {
		imageBuilder = unavailableImageProviderBuilder
	}
	actions := []action.AnyAction{
		newPromptActionWith(global, builder),
		newImageGenerationAction(global, imageBuilder),
		newTeamActionWith(global, builder),
		newDecisionActionWith(global, decisions),
		newCostEstimateAction(),
		newNFlowViewAction(),
	}
	actions = append(actions, newWeightActions()...)
	actions = append(actions, newEvaluationActions()...)
	actions = append(actions, newEvaluationRunActionWithStore(global, builder, services.EvaluationStore))
	actions = append(actions, newEvaluationHistoryActions(services.EvaluationStore)...)
	actions = append(actions, newEvaluationBenchmarkAction(global, builder))
	actions = append(actions, newRetrievalActions(global, builder, services.Retrieval)...)
	actions = append(actions, newMemorySkillActions(services.Memory, services.Skills)...)
	return compiler.Bundle{
		ID:              ID,
		SourceModules:   siaimodules.SourceModules,
		ExportedModules: []string{criticModule, weightsModule, llamaCppModule},
		AcceptedOptions: append([]string(nil), acceptedOptions...),
		Directives:      []compiler.Directive{namedLLMDirective},
		OnPreprocess:    schemaPromptCompileContributions,
		ArgSchemas: map[string][]compiler.ArgFieldSpec{
			schemaPromptActionName: {{
				Name:            "schema",
				Kind:            compiler.ArgString,
				DeclarationKind: schemaext.DeclarationKind,
			}},
		},
		Modifiers:   pipelineToolModifiers(),
		Materialize: aiMaterializer(global, builder),
		Libraries: []action.Library{{
			Name:    "ai",
			Actions: actions,
		}},
	}
}
