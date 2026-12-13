package nexssflow

import (
	"strings"
	"testing"

	"github.com/nexssp/flow/compiler"
	schemaext "github.com/nexssp/flow/extensions/schema"
)

func TestPromptSchemaCompileValidatorUsesInheritedAndLocalSchemas(t *testing.T) {
	parentMeta := map[string]any{"schemas": []schemaext.Schema{{Name: "Parent"}}}
	childMeta := map[string]any{"schemas": []schemaext.Schema{{Name: "Local"}}}
	if err := inheritPromptSchemas(parentMeta, childMeta); err != nil {
		t.Fatalf("inherit prompt schemas: %v", err)
	}

	for _, name := range []string{"Parent", "Local"} {
		atom := &compiler.Atom{
			Name: schemaPromptActionName,
			Args: map[string]*compiler.Value{"schema": {Kind: compiler.ValueString, Str: name}},
		}
		if err := validateSchemaPromptReferences(atom, childMeta); err != nil {
			t.Errorf("validate visible schema %q: %v", name, err)
		}
	}

	unknown := &compiler.Atom{
		Name: schemaPromptActionName,
		Args: map[string]*compiler.Value{"schema": {Kind: compiler.ValueString, Str: "Missing"}},
	}
	if err := validateSchemaPromptReferences(unknown, childMeta); err == nil || !strings.Contains(err.Error(), `unknown schema "Missing"`) {
		t.Fatalf("unknown schema validation error = %v, want Missing", err)
	}
}
