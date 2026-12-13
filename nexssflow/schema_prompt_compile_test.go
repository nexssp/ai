package nexssflow

import (
	"strings"
	"testing"

	"github.com/nexssp/flow/compiler"
)

func TestPromptFieldValidatorRetainsFieldAndTypeChecks(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name      string
		atom      *compiler.Atom
		wantError string
	}{
		{
			name: "unknown prompt field",
			atom: &compiler.Atom{
				Name: schemaPromptActionName,
				Args: map[string]*compiler.Value{
					"schema":      {Kind: compiler.ValueString, Str: "Output"},
					"prompt_typo": {Kind: compiler.ValueString, Str: "x"},
				},
			},
			wantError: `unknown prompt field "prompt_typo"`,
		},
		{
			name: "wrong prompt field type",
			atom: &compiler.Atom{
				Name: schemaPromptActionName,
				Args: map[string]*compiler.Value{
					"schema":     {Kind: compiler.ValueString, Str: "Output"},
					"max_tokens": {Kind: compiler.ValueString, Str: "many"},
				},
			},
			wantError: `field "max_tokens" must be int, got string`,
		},
		{
			name: "missing schema remains an AI argument error",
			atom: &compiler.Atom{
				Name: schemaPromptActionName,
				Args: map[string]*compiler.Value{
					"user": {Kind: compiler.ValueString, Str: "prompt"},
				},
			},
			wantError: "schema name is required",
		},
		{
			name: "schema declaration lookup is handled by Flow",
			atom: &compiler.Atom{
				Name: schemaPromptActionName,
				Args: map[string]*compiler.Value{
					"schema": {Kind: compiler.ValueString, Str: "Missing"},
				},
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			err := validateSchemaPromptArguments(tc.atom)
			if tc.wantError == "" {
				if err != nil {
					t.Fatalf("validateSchemaPromptArguments() error = %v, want nil", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantError) {
				t.Fatalf("validateSchemaPromptArguments() error = %v, want substring %q", err, tc.wantError)
			}
		})
	}
}
