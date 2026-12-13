package nexssflow

import (
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"

	"github.com/nexssp/flow/compiler"
	schemaext "github.com/nexssp/flow/extensions/schema"
	"github.com/nexssp/kernel/xerr"
)

const inheritedPromptSchemasMetaKey = "ai.prompt.schema.inherited_names"

func schemaPromptCompileContributions(_ map[string]any) compiler.PreprocessContributions {
	return compiler.PreprocessContributions{CompileOpts: []compiler.CompileOption{
		compiler.WithASTValidators(validateSchemaPromptReferences),
	}}
}

func inheritPromptSchemas(parentMeta, childMeta map[string]any) error {
	if childMeta == nil {
		return nil
	}
	visible := make([]string, 0)
	for _, schema := range schemaext.VisibleSchemasFromMeta(parentMeta) {
		visible = append(visible, schema.Name)
	}
	if inherited, ok := parentMeta[inheritedPromptSchemasMetaKey].([]string); ok {
		visible = append(visible, inherited...)
	}
	if len(visible) == 0 {
		return nil
	}
	current, _ := childMeta[inheritedPromptSchemasMetaKey].([]string)
	for _, name := range visible {
		if !slices.Contains(current, name) {
			current = append(current, name)
		}
	}
	childMeta[inheritedPromptSchemasMetaKey] = current
	return nil
}

func validateSchemaPromptReferences(ast compiler.Expr, meta map[string]any) error {
	schemas := make(map[string]struct{})
	for _, schema := range schemaext.VisibleSchemasFromMeta(meta) {
		schemas[schema.Name] = struct{}{}
	}
	if inherited, ok := meta[inheritedPromptSchemasMetaKey].([]string); ok {
		for _, name := range inherited {
			schemas[name] = struct{}{}
		}
	}
	return walkSchemaPromptReferences(ast, schemas)
}

func walkSchemaPromptReferences(ast compiler.Expr, schemas map[string]struct{}) error {
	if ast == nil {
		return nil
	}
	if atom, ok := ast.(*compiler.Atom); ok && (atom.Name == schemaPromptActionName || strings.HasSuffix(atom.Name, ".prompt.schema")) {
		if err := validateSchemaPromptArguments(atom); err != nil {
			return err
		}
		if value, exists := atom.Args["schema"]; exists && value != nil && value.Kind == compiler.ValueString {
			if value.Str == "" {
				return xerr.Validation("ai.prompt.schema: schema name is required")
			}
			if _, exists := schemas[value.Str]; !exists {
				return xerr.Validation(fmt.Sprintf("ai.prompt.schema: unknown schema %q", value.Str))
			}
		}
	}
	for _, child := range ast.Children() {
		if err := walkSchemaPromptReferences(child, schemas); err != nil {
			return err
		}
	}
	return nil
}

func validateSchemaPromptArguments(atom *compiler.Atom) error {
	if len(atom.Args) == 0 && !atom.HasArgumentObject {
		return nil
	}
	fields := jsonRequestFieldTypes(reflect.TypeFor[flowSchemaPromptRequest]())
	for name, value := range atom.Args {
		fieldType, exists := fields[name]
		if !exists {
			return xerr.Validation(fmt.Sprintf("ai.prompt.schema: unknown prompt field %q", name))
		}
		if name == "output_schema" && isStaticNonNullValue(value) {
			return xerr.Validation("ai.prompt.schema: use either schema or output_schema, not both")
		}
		if err := validatePromptValueType(value, fieldType, name); err != nil {
			return err
		}
	}
	// A runtime argument-map spread may provide schema; the action validates it.
	if _, exists := atom.Args["schema"]; !exists && len(atom.ArgSpreads) == 0 {
		return xerr.Validation("ai.prompt.schema: schema name is required")
	}
	return nil
}

func jsonRequestFieldTypes(requestType reflect.Type) map[string]reflect.Type {
	fields := make(map[string]reflect.Type)
	collectJSONStructFields(fields, requestType)
	return fields
}

func collectJSONStructFields(fields map[string]reflect.Type, requestType reflect.Type) {
	for requestType.Kind() == reflect.Pointer {
		requestType = requestType.Elem()
	}
	if requestType.Kind() != reflect.Struct {
		return
	}
	for field := range requestType.Fields() {
		if field.Anonymous && field.Type.Kind() == reflect.Struct {
			collectJSONStructFields(fields, field.Type)
			continue
		}
		name, _, _ := strings.Cut(field.Tag.Get("json"), ",")
		if name == "-" {
			continue
		}
		if name == "" {
			name = field.Name
		}
		fields[name] = field.Type
	}
}

func validatePromptValueType(value *compiler.Value, expected reflect.Type, path string) error {
	if value == nil {
		return nil
	}
	nullable := false
	for expected.Kind() == reflect.Pointer {
		nullable = true
		expected = expected.Elem()
	}
	mismatch := func(got string) error {
		return xerr.Validation(fmt.Sprintf("ai.prompt.schema: field %q must be %s, got %s", path, expected.Kind(), got))
	}
	switch value.Kind {
	case compiler.ValueString:
		if expected.Kind() != reflect.String && expected.Kind() != reflect.Interface {
			return mismatch("string")
		}
	case compiler.ValueNumber:
		return validatePromptNumberType(value.Num, expected, mismatch)
	case compiler.ValueBool:
		if expected.Kind() != reflect.Bool && expected.Kind() != reflect.Interface {
			return mismatch("boolean")
		}
	case compiler.ValueMap:
		return validatePromptMapType(value.Map, expected, path, mismatch)
	case compiler.ValueSlice:
		return validatePromptSliceType(value.Slice, expected, path, mismatch)
	case compiler.ValueNull:
		if !nullable && expected.Kind() != reflect.Interface && expected.Kind() != reflect.Map && expected.Kind() != reflect.Slice {
			return mismatch("null")
		}
	case compiler.ValueBare, compiler.ValueRef, compiler.ValueTyped, compiler.ValueExpression:
		// Bare values, references, and expressions may resolve to a compatible
		// value at runtime; the typed action remains the final guard for them.
	}
	return nil
}

func validatePromptNumberType(number float64, expected reflect.Type, mismatch func(string) error) error {
	kind := expected.Kind()
	if isPromptIntegerKind(kind) {
		if math.Trunc(number) != number {
			return mismatch("non-integer number")
		}
		return nil
	}
	if kind == reflect.Float32 || kind == reflect.Float64 || kind == reflect.Interface {
		return nil
	}
	return mismatch("number")
}

func isPromptIntegerKind(kind reflect.Kind) bool {
	return slices.Contains([]reflect.Kind{
		reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64,
	}, kind)
}

func validatePromptMapType(values []compiler.MapEntry, expected reflect.Type, path string, mismatch func(string) error) error {
	kind := expected.Kind()
	if kind == reflect.Interface {
		return nil
	}
	if kind == reflect.Struct {
		return validatePromptStructValue(values, expected, path)
	}
	if kind != reflect.Map || expected.Key().Kind() != reflect.String {
		return mismatch("object")
	}
	if expected.Elem().Kind() == reflect.Interface {
		return nil
	}
	for _, entry := range values {
		if err := validatePromptValueType(entry.Value, expected.Elem(), path+"."+entry.Key); err != nil {
			return err
		}
	}
	return nil
}

func validatePromptSliceType(values []*compiler.Value, expected reflect.Type, path string, mismatch func(string) error) error {
	if expected.Kind() == reflect.Interface {
		return nil
	}
	if expected.Kind() != reflect.Slice && expected.Kind() != reflect.Array {
		return mismatch("array")
	}
	for index, item := range values {
		if err := validatePromptValueType(item, expected.Elem(), fmt.Sprintf("%s[%d]", path, index)); err != nil {
			return err
		}
	}
	return nil
}

func validatePromptStructValue(values []compiler.MapEntry, expected reflect.Type, path string) error {
	fields := jsonRequestFieldTypes(expected)
	for _, entry := range values {
		fieldType, exists := fields[entry.Key]
		if !exists {
			return xerr.Validation(fmt.Sprintf("ai.prompt.schema: unknown field %q in %s", entry.Key, path))
		}
		if err := validatePromptValueType(entry.Value, fieldType, path+"."+entry.Key); err != nil {
			return err
		}
	}
	return nil
}

func isStaticNonNullValue(value *compiler.Value) bool {
	return value != nil && (value.Kind == compiler.ValueString || value.Kind == compiler.ValueNumber ||
		value.Kind == compiler.ValueBool || value.Kind == compiler.ValueMap || value.Kind == compiler.ValueSlice)
}
