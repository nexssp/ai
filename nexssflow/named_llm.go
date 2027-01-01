package nexssflow

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/nexssp/flow/compiler"
	"github.com/nexssp/kernel/action"
	"github.com/nexssp/kernel/xerr"

	"github.com/nexssp/ai/engine/llm"
)

const namedLLMMetadataKey = "ai.named_llms"

var namedLLMDirective = compiler.Directive{
	Name:        "llm",
	Example:     `@llm critic { provider: "groq", model: "your-model", api_key_env: "GROQ_CRITIC_API_KEY" }`,
	Handler:     handleNamedLLMDirective,
	OpaqueBlock: true,
}

var namedLLMOptions = []string{"provider", "model", "api_key_env", "base_url", "timeout", "max_tokens", "temperature"}

type namedLLMDeclaration struct {
	Name      string
	Provider  string
	Model     string
	APIKeyEnv string
	BaseURL   string
	Timeout   time.Duration
	MaxTokens int
	// Temperature is nil when no route default was configured.
	Temperature *float64
}

func handleNamedLLMDirective(_ context.Context, req compiler.DirectiveReq) (compiler.DirectiveRes, error) {
	line := strings.TrimSpace(req.Lines[req.I])
	rest := strings.TrimSpace(strings.TrimPrefix(line, "@llm"))
	header, _, hasBlock := strings.Cut(rest, "{")
	pos := compiler.Position{File: req.File, Line: req.I + 1}
	header, configPath, fromConfig, err := compiler.SplitFromConfigClause(header)
	if err != nil {
		return compiler.DirectiveRes{}, compiler.SourceError(pos, "@llm: %v", err)
	}
	if !hasBlock && !fromConfig {
		return compiler.DirectiveRes{}, compiler.SourceError(pos, "@llm: expected `@llm NAME from_config \"path\"` or `@llm NAME { provider: ..., model: ... }`")
	}
	name := strings.TrimSpace(header)
	if !validNamedLLMName(name) {
		return compiler.DirectiveRes{}, compiler.SourceError(pos, "@llm: invalid name %q", name)
	}
	options := map[string]string{}
	next := req.I + 1
	if hasBlock {
		options, next, err = readNamedLLMOptions(req.Lines, req.I)
		if err != nil {
			return compiler.DirectiveRes{}, compiler.SourceError(pos, "@llm %s: %v", name, err)
		}
	}
	if fromConfig {
		section, sectionErr := compiler.DirectiveConfigSection(req.Out, configPath)
		if sectionErr != nil {
			return compiler.DirectiveRes{}, compiler.SourceError(pos, "@llm %s: %v", name, sectionErr)
		}
		merged := make(map[string]string, len(section)+len(options))
		maps.Copy(merged, section)
		// Inline options override values loaded from @config.
		maps.Copy(merged, options)
		options = merged
	}
	declaration, err := parseNamedLLMDeclaration(name, options)
	if err != nil {
		return compiler.DirectiveRes{}, compiler.SourceError(pos, "@llm %s: %v", name, err)
	}
	if err := req.Declare("llm", name); err != nil {
		return compiler.DirectiveRes{}, err
	}
	var declarations []namedLLMDeclaration
	if raw, exists := req.Out[namedLLMMetadataKey]; exists {
		var ok bool
		declarations, ok = raw.([]namedLLMDeclaration)
		if !ok {
			return compiler.DirectiveRes{}, compiler.SourceError(pos, "@llm: invalid declaration metadata type %T", raw)
		}
	}
	if err := publishNamedLLMSymbols(req, declaration, declarations, pos); err != nil {
		return compiler.DirectiveRes{}, err
	}
	req.Out[namedLLMMetadataKey] = append(declarations, declaration)
	return compiler.DirectiveRes{Next: next}, nil
}

func publishNamedLLMSymbols(req compiler.DirectiveReq, declaration namedLLMDeclaration, previous []namedLLMDeclaration, pos compiler.Position) error {
	var namespaces map[string]compiler.SymbolNamespace
	if raw, exists := req.Out["symbols"]; exists {
		var ok bool
		namespaces, ok = raw.(map[string]compiler.SymbolNamespace)
		if !ok {
			return compiler.SourceError(pos, "@llm: invalid symbol namespace metadata type %T", raw)
		}
	}
	if namespaces == nil {
		namespaces = make(map[string]compiler.SymbolNamespace, 1)
	}
	namespace, exists := namespaces["llm"]
	if exists && len(previous) == 0 {
		return compiler.SourceError(pos, "@llm: symbol namespace %q is already declared", "llm")
	}
	if !exists {
		namespace = compiler.SymbolNamespace{Name: "llm", Symbols: make(map[string]any)}
	}
	if namespace.Symbols == nil {
		namespace.Symbols = make(map[string]any)
	}
	if _, duplicate := namespace.Symbols[declaration.Name]; duplicate {
		return compiler.SourceError(pos, "@llm: public symbol %q is already declared", declaration.Name)
	}
	namespace.Symbols[declaration.Name] = map[string]any{
		"provider": compiler.TypedSymbolValue{Type: flowStringTypeName, Value: declaration.Provider},
		"model":    compiler.TypedSymbolValue{Type: flowStringTypeName, Value: declaration.Model},
	}
	namespaces["llm"] = namespace
	req.Out["symbols"] = namespaces
	return nil
}

func readNamedLLMOptions(lines []string, start int) (options map[string]string, next int, err error) {
	entries, next, err := compiler.ReadBlock(lines, start)
	if err != nil {
		return nil, start, err
	}
	options = make(map[string]string, len(entries))
	for _, entry := range entries {
		key, value, ok := strings.Cut(entry, ":")
		if !ok || strings.TrimSpace(key) == "" {
			return nil, start, fmt.Errorf("expected `key: value`, got %q", entry)
		}
		key = strings.TrimSpace(key)
		if _, exists := options[key]; exists {
			return nil, start, fmt.Errorf("duplicate option %q", key)
		}
		options[key] = strings.TrimSpace(value)
	}
	return options, next, nil
}

func parseNamedLLMDeclaration(name string, raw map[string]string) (namedLLMDeclaration, error) {
	if err := validateNamedLLMOptions(raw); err != nil {
		return namedLLMDeclaration{}, err
	}
	provider, err := namedLLMString(raw, "provider")
	if err != nil {
		return namedLLMDeclaration{}, err
	}
	provider = strings.ToLower(strings.TrimSpace(provider))
	if provider == "" {
		return namedLLMDeclaration{}, errors.New("provider is required")
	}
	if !llm.IsKnownProvider(provider) {
		return namedLLMDeclaration{}, fmt.Errorf("unknown provider %q", provider)
	}
	model, err := namedLLMString(raw, "model")
	if err != nil {
		return namedLLMDeclaration{}, err
	}
	if strings.TrimSpace(model) == "" {
		return namedLLMDeclaration{}, errors.New("model is required")
	}
	apiKeyEnv, err := namedLLMString(raw, "api_key_env")
	if err != nil {
		return namedLLMDeclaration{}, err
	}
	baseURL, err := namedLLMString(raw, "base_url")
	if err != nil {
		return namedLLMDeclaration{}, err
	}
	timeout, err := namedLLMTimeout(raw)
	if err != nil {
		return namedLLMDeclaration{}, err
	}
	maxTokens, err := namedLLMMaxTokens(raw)
	if err != nil {
		return namedLLMDeclaration{}, err
	}
	temperature, err := namedLLMTemperature(raw)
	if err != nil {
		return namedLLMDeclaration{}, err
	}
	return namedLLMDeclaration{
		Name:        name,
		Provider:    provider,
		Model:       model,
		APIKeyEnv:   apiKeyEnv,
		BaseURL:     baseURL,
		Timeout:     timeout,
		MaxTokens:   maxTokens,
		Temperature: temperature,
	}, nil
}

func validateNamedLLMOptions(raw map[string]string) error {
	keys := make([]string, 0, len(raw))
	for key := range raw {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	for _, key := range keys {
		if !slices.Contains(namedLLMOptions, key) {
			return fmt.Errorf("unknown option %q", key)
		}
	}
	return nil
}

func namedLLMTimeout(raw map[string]string) (time.Duration, error) {
	timeout := time.Duration(0)
	if rawTimeout, exists := raw["timeout"]; exists {
		timeoutText, parseErr := namedLLMString(raw, "timeout")
		if parseErr != nil {
			return 0, parseErr
		}
		var err error
		timeout, err = time.ParseDuration(timeoutText)
		if err != nil {
			return 0, fmt.Errorf("invalid timeout %q: %w", timeoutText, err)
		}
		if timeout <= 0 {
			return 0, fmt.Errorf("timeout must be positive (got %q)", rawTimeout)
		}
	}
	return timeout, nil
}

func namedLLMMaxTokens(raw map[string]string) (int, error) {
	maxTokens := 0
	if rawMaxTokens, exists := raw["max_tokens"]; exists {
		text, parseErr := namedLLMString(raw, "max_tokens")
		if parseErr != nil {
			return 0, parseErr
		}
		parsed, err := strconv.Atoi(text)
		if err != nil || parsed <= 0 {
			return 0, fmt.Errorf("max_tokens must be a positive integer (got %q)", rawMaxTokens)
		}
		maxTokens = parsed
	}
	return maxTokens, nil
}

func namedLLMTemperature(raw map[string]string) (*float64, error) {
	var temperature *float64
	if rawTemperature, exists := raw["temperature"]; exists {
		text, parseErr := namedLLMString(raw, "temperature")
		if parseErr != nil {
			return nil, parseErr
		}
		value, parseErr := strconv.ParseFloat(text, 64)
		if parseErr != nil || math.IsNaN(value) || math.IsInf(value, 0) {
			return nil, fmt.Errorf("temperature must be a finite number (got %q)", rawTemperature)
		}
		temperature = &value
	}
	return temperature, nil
}

func namedLLMString(options map[string]string, key string) (string, error) {
	raw, exists := options[key]
	if !exists {
		return "", nil
	}
	value := strings.TrimSpace(raw)
	if value == "" {
		return "", fmt.Errorf("%s must not be empty", key)
	}
	if value[0] == '"' || value[0] == '`' {
		unquoted, err := strconv.Unquote(value)
		if err != nil {
			return "", fmt.Errorf("invalid %s string: %w", key, err)
		}
		return unquoted, nil
	}
	if value[0] == '\'' {
		if len(value) < 2 || value[len(value)-1] != '\'' {
			return "", fmt.Errorf("invalid %s string %q", key, value)
		}
		return value[1 : len(value)-1], nil
	}
	return value, nil
}

func validNamedLLMName(name string) bool {
	if name == "" {
		return false
	}
	for i, r := range name {
		valid := r == '_' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z'
		if i > 0 {
			valid = valid || r >= '0' && r <= '9' || r == '-'
		}
		if !valid {
			return false
		}
	}
	return true
}

func namedLLMMaterializer(global GlobalOptions, builder providerBuilder, contracts map[string]llm.JSONSchema) compiler.Materializer {
	return func(req compiler.MaterializeReq) error {
		if req.Meta == nil {
			return nil
		}
		raw, exists := req.Meta[namedLLMMetadataKey]
		if !exists {
			return nil
		}
		declarations, ok := raw.([]namedLLMDeclaration)
		if !ok {
			return xerr.Internal(fmt.Sprintf("ai: invalid named LLM metadata type %T", raw))
		}
		for _, declaration := range declarations {
			namedGlobal := global
			namedGlobal.Provider = declaration.Provider
			namedGlobal.DefaultModel = declaration.Model
			if declaration.APIKeyEnv != "" {
				namedGlobal.APIKeyEnv = declaration.APIKeyEnv
			}
			if declaration.BaseURL != "" {
				namedGlobal.BaseURL = declaration.BaseURL
			}
			if declaration.Timeout > 0 {
				namedGlobal.Timeout = declaration.Timeout
			}
			namedBuilder := builder
			if declaration.APIKeyEnv != "" {
				namedBuilder = func(options GlobalOptions, prompt LLMDecl) (llm.Provider, error) {
					if value, exists := os.LookupEnv(declaration.APIKeyEnv); !exists || strings.TrimSpace(value) == "" {
						return nil, xerr.Validation(fmt.Sprintf("ai: named LLM %q requires a non-empty %s environment variable", declaration.Name, declaration.APIKeyEnv))
					}
					if builder == nil {
						return nil, xerr.Internal("ai: provider builder is unavailable")
					}
					return builder(options, prompt)
				}
			}
			act := newNamedLLMPromptAction(declaration.Name, namedGlobal, namedBuilder, contracts, declaration.MaxTokens, declaration.Temperature)
			owner := compiler.DeclarationOwner(req.Meta, "llm", declaration.Name, "llm."+declaration.Name)
			if err := req.Resolver.Mount(action.Library{
				Name:    owner,
				Actions: []action.AnyAction{act},
			}); err != nil {
				return xerr.Internal(fmt.Sprintf("ai: mount named LLM %q", declaration.Name), err)
			}
		}
		return nil
	}
}
