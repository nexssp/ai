package evaluation

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

// ErrRunNotFound is returned when a history record does not exist.
var ErrRunNotFound = errors.New("evaluation: run not found")

// RunRecord is a persisted, inspectable result of one model evaluation run.
// Keep provider-specific configuration out of this record; secrets must never
// be persisted as evaluation metadata.
type RunRecord struct {
	ID               string       `json:"id"`
	CreatedAt        time.Time    `json:"created_at"`
	Suite            string       `json:"suite,omitempty"`
	Provider         string       `json:"provider,omitempty"`
	Model            string       `json:"model,omitempty"`
	PromptTokens     int          `json:"prompt_tokens,omitempty"`
	CompletionTokens int          `json:"completion_tokens,omitempty"`
	TotalTokens      int          `json:"total_tokens,omitempty"`
	Results          []CaseResult `json:"results"`
	Report           Report       `json:"report"`
}

// Store is the persistence boundary for evaluation history. Hosts can provide
// their own database-backed implementation without coupling evaluation to it.
type Store interface {
	Save(context.Context, RunRecord) error
	Get(context.Context, string) (RunRecord, error)
	List(context.Context, int) ([]RunRecord, error)
}

const (
	// MaxHistoryListLimit bounds the number of records returned by a history query.
	MaxHistoryListLimit   = 500
	maxHistoryRecordBytes = 16 << 20
)

var runIDPattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`)

// FileStore stores one JSON record per run. It is intended for a single
// application process; deployments needing concurrent multi-process writers
// should inject a database-backed Store implementation.
type FileStore struct {
	dir string
	mu  sync.RWMutex
}

// NewFileStore creates a JSON-file history store in dir.
func NewFileStore(dir string) (*FileStore, error) {
	if dir == "" {
		return nil, errors.New("evaluation: history directory is required")
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("evaluation: create history directory: %w", err)
	}
	return &FileStore{dir: dir}, nil
}

// Save validates and atomically writes a new record. Existing IDs are never
// overwritten, preventing accidental loss of prior evaluation results.
func (s *FileStore) Save(ctx context.Context, record RunRecord) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := validateRunRecord(record); err != nil {
		return err
	}
	data, err := json.MarshalIndent(record, "", "  ")
	if err != nil {
		return fmt.Errorf("evaluation: encode history record: %w", err)
	}
	if len(data) > maxHistoryRecordBytes {
		return fmt.Errorf("evaluation: history record exceeds the %d-byte limit", maxHistoryRecordBytes)
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if ctxErr := ctx.Err(); ctxErr != nil {
		return ctxErr
	}
	target := filepath.Join(s.dir, record.ID+".json")
	if _, statErr := os.Stat(target); statErr == nil {
		return fmt.Errorf("evaluation: run %q already exists", record.ID)
	} else if !errors.Is(statErr, os.ErrNotExist) {
		return fmt.Errorf("evaluation: inspect history record: %w", statErr)
	}

	tmp, err := os.CreateTemp(s.dir, ".evaluation-*.tmp")
	if err != nil {
		return fmt.Errorf("evaluation: create temporary history record: %w", err)
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return fmt.Errorf("evaluation: write history record: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return fmt.Errorf("evaluation: sync history record: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("evaluation: close history record: %w", err)
	}
	if err := os.Rename(tmpName, target); err != nil {
		return fmt.Errorf("evaluation: commit history record: %w", err)
	}
	return nil
}

// Get returns one stored run by ID.
func (s *FileStore) Get(ctx context.Context, id string) (RunRecord, error) {
	if err := ctx.Err(); err != nil {
		return RunRecord{}, err
	}
	if !validRunID(id) {
		return RunRecord{}, fmt.Errorf("evaluation: invalid run id %q", id)
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	record, err := readHistoryRecord(filepath.Join(s.dir, id+".json"), id)
	if errors.Is(err, os.ErrNotExist) {
		return RunRecord{}, fmt.Errorf("%w: %s", ErrRunNotFound, id)
	}
	if err != nil {
		return RunRecord{}, err
	}
	return record, nil
}

// List returns records newest-first and requires a limit within the public cap.
func (s *FileStore) List(ctx context.Context, limit int) ([]RunRecord, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if limit <= 0 || limit > MaxHistoryListLimit {
		return nil, fmt.Errorf("evaluation: history list limit must be between 1 and %d", MaxHistoryListLimit)
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return nil, fmt.Errorf("evaluation: list history: %w", err)
	}
	records := make([]RunRecord, 0, len(entries))
	for _, entry := range entries {
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".json" {
			continue
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		id := entry.Name()[:len(entry.Name())-len(".json")]
		if !validRunID(id) {
			continue
		}
		record, err := readHistoryRecord(filepath.Join(s.dir, entry.Name()), id)
		if err != nil {
			return nil, err
		}
		records = append(records, record)
	}
	sort.Slice(records, func(i, j int) bool {
		if records[i].CreatedAt.Equal(records[j].CreatedAt) {
			return records[i].ID > records[j].ID
		}
		return records[i].CreatedAt.After(records[j].CreatedAt)
	})
	if len(records) > limit {
		records = records[:limit]
	}
	return records, nil
}

func readHistoryRecord(path, id string) (RunRecord, error) {
	info, err := os.Stat(path)
	if err != nil {
		return RunRecord{}, fmt.Errorf("evaluation: inspect history record %q: %w", id, err)
	}
	if info.Size() > maxHistoryRecordBytes {
		return RunRecord{}, fmt.Errorf("evaluation: history record %q exceeds the %d-byte limit", id, maxHistoryRecordBytes)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return RunRecord{}, fmt.Errorf("evaluation: read history record %q: %w", id, err)
	}
	var record RunRecord
	if err := json.Unmarshal(data, &record); err != nil {
		return RunRecord{}, fmt.Errorf("evaluation: decode history record %q: %w", id, err)
	}
	if err := validateRunRecord(record); err != nil {
		return RunRecord{}, fmt.Errorf("evaluation: invalid stored record %q: %w", id, err)
	}
	return record, nil
}

func validRunID(id string) bool {
	return runIDPattern.MatchString(id)
}

func validateRunRecord(record RunRecord) error {
	if !validRunID(record.ID) {
		return fmt.Errorf("evaluation: invalid run id %q", record.ID)
	}
	if record.CreatedAt.IsZero() {
		return fmt.Errorf("evaluation: run %q has no creation time", record.ID)
	}
	if record.PromptTokens < 0 || record.CompletionTokens < 0 || record.TotalTokens < 0 {
		return fmt.Errorf("evaluation: run %q has negative token usage", record.ID)
	}
	if record.TotalTokens != record.PromptTokens+record.CompletionTokens {
		return fmt.Errorf("evaluation: run %q has inconsistent token totals", record.ID)
	}
	if err := validateReport(record.Report); err != nil {
		return fmt.Errorf("evaluation: run %q has invalid report: %w", record.ID, err)
	}
	if len(record.Results) > 0 {
		if err := validateResultCases(record.Report, record.Results); err != nil {
			return fmt.Errorf("evaluation: run %q has inconsistent results: %w", record.ID, err)
		}
	}
	return nil
}

// validateResultCases checks that persisted results and report case IDs agree.
// It deliberately does not re-run checks because suite definitions are not
// part of RunRecord.
func validateResultCases(report Report, results []CaseResult) error {
	if len(results) != len(report.Cases) {
		return errors.New("result count does not match report")
	}
	seen := make(map[string]struct{}, len(results))
	for _, result := range results {
		if strings.TrimSpace(result.ID) == "" {
			return errors.New("empty result case id")
		}
		if _, ok := seen[result.ID]; ok {
			return fmt.Errorf("duplicate result case id %q", result.ID)
		}
		seen[result.ID] = struct{}{}
	}
	for _, score := range report.Cases {
		if _, ok := seen[score.ID]; !ok {
			return fmt.Errorf("report case %q has no result", score.ID)
		}
	}
	return nil
}
