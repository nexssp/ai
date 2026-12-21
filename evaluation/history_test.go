package evaluation

import (
	"context"
	"errors"
	"path/filepath"
	"testing"
	"time"
)

func sampleRunRecord(id string, at time.Time) RunRecord {
	return RunRecord{
		ID: id, CreatedAt: at, Provider: "test", Model: "model-a",
		PromptTokens: 2, CompletionTokens: 3, TotalTokens: 5,
		Results: []CaseResult{{ID: "case-a", Output: "ok"}},
		Report: Report{
			TotalCases: 1, PassedCases: 1, PassRate: 100,
			Cases: []CaseScore{{ID: "case-a", Passed: true, PassedChecks: 1, TotalChecks: 1}},
		},
	}
}

func TestFileStoreSaveGetAndList(t *testing.T) {
	store, err := NewFileStore(filepath.Join(t.TempDir(), "history"))
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	newer := sampleRunRecord("run-new", time.Date(2026, 12, 20, 12, 0, 0, 0, time.UTC))
	older := sampleRunRecord("run-old", newer.CreatedAt.Add(-time.Hour))
	if err := store.Save(ctx, older); err != nil {
		t.Fatal(err)
	}
	if err := store.Save(ctx, newer); err != nil {
		t.Fatal(err)
	}
	got, err := store.Get(ctx, "run-new")
	if err != nil {
		t.Fatal(err)
	}
	if got.Model != newer.Model || got.TotalTokens != 5 || got.Report.PassRate != 100 {
		t.Fatalf("unexpected stored record: %+v", got)
	}
	list, err := store.List(ctx, 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(list) != 2 || list[0].ID != "run-new" || list[1].ID != "run-old" {
		t.Fatalf("unexpected history order: %+v", list)
	}
	list, err = store.List(ctx, 1)
	if err != nil || len(list) != 1 || list[0].ID != "run-new" {
		t.Fatalf("limited history = %+v, err=%v", list, err)
	}
}

func TestFileStoreRejectsOverwriteInvalidIDsAndInvalidRecords(t *testing.T) {
	store, err := NewFileStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	record := sampleRunRecord("run-a", time.Now().UTC())
	if err := store.Save(ctx, record); err != nil {
		t.Fatal(err)
	}
	if err := store.Save(ctx, record); err == nil {
		t.Fatal("expected duplicate ID error")
	}
	if _, err := store.Get(ctx, "../escape"); err == nil {
		t.Fatal("expected invalid ID error")
	}
	if _, err := store.Get(ctx, "missing"); !errors.Is(err, ErrRunNotFound) {
		t.Fatalf("missing error = %v", err)
	}
	bad := sampleRunRecord("run-b", time.Now().UTC())
	bad.TotalTokens = 99
	if err := store.Save(ctx, bad); err == nil {
		t.Fatal("expected inconsistent token total error")
	}
}

func TestFileStoreHonorsListLimitAndContext(t *testing.T) {
	store, err := NewFileStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.List(context.Background(), 0); err == nil {
		t.Fatal("expected positive limit error")
	}
	if _, err := store.List(context.Background(), MaxHistoryListLimit+1); err == nil {
		t.Fatal("expected maximum limit error")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := store.Save(ctx, sampleRunRecord("run-a", time.Now().UTC())); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled save error = %v", err)
	}
}
