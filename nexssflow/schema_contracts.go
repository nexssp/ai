package nexssflow

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/nexssp/flow/compiler"
	schemaext "github.com/nexssp/flow/extensions/schema"
	"github.com/nexssp/kernel/action"
	"github.com/nexssp/kernel/xerr"

	"github.com/nexssp/ai/engine/llm"
)

const (
	schemaGetActionName  = "ai.schemas.get"
	schemaListActionName = "ai.schemas.list"
)

type schemaGetRequest struct {
	Name string `json:"name"`
}

// schemaContractsMaterializer exposes visible @schema declarations as reusable
// provider-neutral JSON Schema contracts for prompt and tool declarations.
func schemaContractsMaterializer(global GlobalOptions, build providerBuilder) compiler.Materializer {
	return func(req compiler.MaterializeReq) error {
		contracts, err := schemaContractsFromMeta(req.Meta)
		if err != nil {
			return xerr.Internal("ai: convert visible Flow schemas", err)
		}
		get := action.New[schemaGetRequest, map[string]any](schemaGetActionName, func(_ context.Context, input schemaGetRequest) (map[string]any, error) {
			schema, ok := contracts[input.Name]
			if !ok {
				return nil, xerr.Validation(fmt.Sprintf("ai.schemas.get: unknown schema %q", input.Name))
			}
			value, err := flowJSONSchemaValue(schema)
			if err != nil {
				return nil, xerr.Internal("ai.schemas.get: encode schema", err)
			}
			return value, nil
		}).Description("Return a provider-neutral JSON Schema contract derived from @schema").Tag("ai", "schema").Build()
		list := action.New(schemaListActionName, func(_ context.Context, _ any) (map[string]map[string]any, error) {
			values := make(map[string]map[string]any, len(contracts))
			for name := range contracts {
				schema := contracts[name]
				value, err := flowJSONSchemaValue(schema)
				if err != nil {
					return nil, xerr.Internal("ai.schemas.list: encode schema", err)
				}
				values[name] = value
			}
			return values, nil
		}).Description("List provider-neutral JSON Schema contracts derived from @schema").Tag("ai", "schema").Build()
		promptSchema := newSchemaPromptAction(global, build, contracts)
		owner := compiler.DeclarationOwner(req.Meta, ID, "schemas", schemaListActionName)
		if err := mountAIMaterializedLibrary(req, action.Library{Name: owner, Actions: []action.AnyAction{get, list, promptSchema}}); err != nil {
			return xerr.Internal("ai: mount schema contract actions", err)
		}
		return nil
	}
}

func mountAIMaterializedLibrary(req compiler.MaterializeReq, library action.Library) error {
	if req.Alias != "" {
		return req.Resolver.MountWithAlias(library, req.Alias)
	}
	return req.Resolver.Mount(library)
}

func schemaContractsFromMeta(meta map[string]any) (map[string]llm.JSONSchema, error) {
	schemas := schemaext.VisibleSchemasFromMeta(meta)
	contracts := make(map[string]llm.JSONSchema, len(schemas))
	for _, source := range schemas {
		contract, err := flowSchemaToJSONSchema(source, true)
		if err != nil {
			return nil, fmt.Errorf("schema %q: %w", source.Name, err)
		}
		contracts[source.Name] = contract
	}
	return contracts, nil
}

func flowSchemaToJSONSchema(source schemaext.Schema, strict bool) (llm.JSONSchema, error) {
	value := schemaext.ToJSONSchemaWithOptions(source, schemaext.JSONSchemaOptions{Strict: strict})
	stripFlowSchemaAnnotations(value)
	contract, err := llm.ParseJSONSchema(value)
	if err != nil {
		return llm.JSONSchema{}, fmt.Errorf("parse generated JSON Schema: %w", err)
	}
	if err := contract.ValidateDefinition(); err != nil {
		return llm.JSONSchema{}, fmt.Errorf("validate generated JSON Schema: %w", err)
	}
	return contract, nil
}

// Flow emits standard annotations that the provider-facing llm.JSONSchema
// subset does not model. Defaults are runtime input behavior, and writeOnly is
// descriptive metadata; neither belongs in a generated model output contract.
func stripFlowSchemaAnnotations(schema map[string]any) {
	delete(schema, "default")
	delete(schema, "writeOnly")
	if properties, ok := schema["properties"].(map[string]any); ok {
		for _, raw := range properties {
			if property, ok := raw.(map[string]any); ok {
				stripFlowSchemaAnnotations(property)
			}
		}
	}
	if items, ok := schema["items"].(map[string]any); ok {
		stripFlowSchemaAnnotations(items)
	}
}

func flowJSONSchemaValue(schema llm.JSONSchema) (map[string]any, error) {
	data, err := json.Marshal(schema)
	if err != nil {
		return nil, err
	}
	var value map[string]any
	if err := json.Unmarshal(data, &value); err != nil {
		return nil, err
	}
	return value, nil
}
