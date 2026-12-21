// Package dataset loads and saves portable evaluation suites.
// It deliberately delegates check semantics to github.com/nexssp/ai/evaluation.
package dataset

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/nexssp/ai/evaluation"
)

const (
	MaxCases     = 1000
	MaxLineBytes = 4 << 20
)

// Suite is a named, portable collection of evaluation test cases.
type Suite struct {
	ID          string                `json:"id"`
	Name        string                `json:"name"`
	Description string                `json:"description,omitempty"`
	Tests       []evaluation.TestCase `json:"tests"`
}

// LoadJSON reads a complete suite from JSON.
func LoadJSON(r io.Reader) (Suite, error) {
	var suite Suite
	dec := json.NewDecoder(io.LimitReader(r, 32<<20))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&suite); err != nil {
		return Suite{}, fmt.Errorf("dataset: decode JSON suite: %w", err)
	}
	if err := ensureEOF(dec); err != nil {
		return Suite{}, err
	}
	if err := Validate(suite); err != nil {
		return Suite{}, err
	}
	return suite, nil
}

// LoadJSONL reads one TestCase per non-empty line. Metadata is supplied by caller.
func LoadJSONL(r io.Reader, id, name, description string) (Suite, error) {
	suite := Suite{ID: id, Name: name, Description: description}
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), MaxLineBytes)
	line := 0
	for scanner.Scan() {
		line++
		raw := strings.TrimSpace(scanner.Text())
		if raw == "" || strings.HasPrefix(raw, "#") {
			continue
		}
		var test evaluation.TestCase
		dec := json.NewDecoder(strings.NewReader(raw))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&test); err != nil {
			return Suite{}, fmt.Errorf("dataset: line %d: %w", line, err)
		}
		if err := ensureEOF(dec); err != nil {
			return Suite{}, fmt.Errorf("dataset: line %d: %w", line, err)
		}
		suite.Tests = append(suite.Tests, test)
		if len(suite.Tests) > MaxCases {
			return Suite{}, fmt.Errorf("dataset: more than %d cases", MaxCases)
		}
	}
	if err := scanner.Err(); err != nil {
		return Suite{}, fmt.Errorf("dataset: read JSONL: %w", err)
	}
	if err := Validate(suite); err != nil {
		return Suite{}, err
	}
	return suite, nil
}

// SaveJSON writes a validated suite as indented JSON.
func SaveJSON(w io.Writer, suite Suite) error {
	if err := Validate(suite); err != nil {
		return err
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	if err := enc.Encode(suite); err != nil {
		return fmt.Errorf("dataset: encode JSON suite: %w", err)
	}
	return nil
}

// SaveJSONL writes one test case per line (metadata is intentionally separate).
func SaveJSONL(w io.Writer, suite Suite) error {
	if err := Validate(suite); err != nil {
		return err
	}
	enc := json.NewEncoder(w)
	for _, test := range suite.Tests {
		if err := enc.Encode(test); err != nil {
			return fmt.Errorf("dataset: encode case %q: %w", test.ID, err)
		}
	}
	return nil
}

// LoadJSONFile and LoadJSONLFile are convenience helpers for local datasets.
func LoadJSONFile(path string) (Suite, error) {
	f, err := os.Open(path)
	if err != nil {
		return Suite{}, err
	}
	defer f.Close()
	return LoadJSON(f)
}

func LoadJSONLFile(path, id, name, description string) (Suite, error) {
	f, err := os.Open(path)
	if err != nil {
		return Suite{}, err
	}
	defer f.Close()
	return LoadJSONL(f, id, name, description)
}

// Validate checks suite metadata, bounds, unique IDs, and check definitions.
func Validate(suite Suite) error {
	if strings.TrimSpace(suite.ID) == "" {
		return errors.New("dataset: suite id is required")
	}
	if strings.TrimSpace(suite.Name) == "" {
		return errors.New("dataset: suite name is required")
	}
	if len(suite.Tests) == 0 {
		return errors.New("dataset: suite has no test cases")
	}
	if len(suite.Tests) > MaxCases {
		return fmt.Errorf("dataset: suite exceeds %d cases", MaxCases)
	}
	placeholders := make([]evaluation.CaseResult, len(suite.Tests))
	for i, test := range suite.Tests {
		placeholders[i] = evaluation.CaseResult{ID: test.ID}
	}
	if _, err := evaluation.Evaluate(suite.Tests, placeholders); err != nil {
		return fmt.Errorf("dataset: invalid suite: %w", err)
	}
	return nil
}

func ensureEOF(dec *json.Decoder) error {
	var extra any
	if err := dec.Decode(&extra); err == io.EOF {
		return nil
	} else if err != nil {
		return fmt.Errorf("dataset: trailing JSON: %w", err)
	}
	return errors.New("dataset: unexpected content after JSON value")
}
