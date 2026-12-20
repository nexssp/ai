package weights

import (
	"context"
	"os"
	"testing"

	"github.com/nexssp/ai/weights/safetensors"
)

func TestCompareSafeTensorsExactSharedPayloads(t *testing.T) {
	t.Chdir(t.TempDir())

	left := map[string]safetensors.TensorData{
		"shared":  {DType: "F32", Shape: []uint64{2}, Data: []byte{1, 2, 3, 4, 5, 6, 7, 8}},
		"changed": {DType: "F32", Shape: []uint64{2}, Data: []byte{9, 9, 9, 9, 9, 9, 9, 9}},
	}
	right := map[string]safetensors.TensorData{
		"shared":  {DType: "F32", Shape: []uint64{2}, Data: []byte{1, 2, 3, 4, 5, 6, 7, 8}},
		"changed": {DType: "F32", Shape: []uint64{2}, Data: []byte{8, 8, 8, 8, 8, 8, 8, 8}},
	}
	if err := safetensors.Write("left.safetensors", left, nil, false); err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write("right.safetensors", right, nil, false); err != nil {
		t.Fatal(err)
	}

	result, err := Compare(context.Background(), CompareRequest{
		Left:  Model{ID: "left", Format: FormatSafeTensors, Adapter: AdapterSafeTensorsScalarDelta, Path: "left.safetensors"},
		Right: Model{ID: "right", Format: FormatSafeTensors, Adapter: AdapterSafeTensorsScalarDelta, Path: "right.safetensors"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.ExactCheckpointMatch {
		t.Fatal("different checkpoint files reported as identical")
	}
	if result.MatchingTensorCount != 1 || result.DifferentTensorCount != 1 {
		t.Fatalf("unexpected counts: matching=%d different=%d", result.MatchingTensorCount, result.DifferentTensorCount)
	}
	if result.SharedTensorBytes != 8 || result.ComparableTensorBytes != 16 {
		t.Fatalf("unexpected byte counts: shared=%d comparable=%d", result.SharedTensorBytes, result.ComparableTensorBytes)
	}
}

func TestCompareRejectsGGUFUntilRawBlockSupportExists(t *testing.T) {
	_, err := Compare(context.Background(), CompareRequest{
		Left:  Model{ID: "a", Format: FormatGGUF, Adapter: AdapterGGUFScalarDelta, Path: "a.gguf"},
		Right: Model{ID: "b", Format: FormatGGUF, Adapter: AdapterGGUFScalarDelta, Path: "b.gguf"},
	})
	if err == nil {
		t.Fatal("expected GGUF to be rejected explicitly")
	}
}

func TestCompareCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := Compare(ctx, CompareRequest{})
	if err == nil {
		t.Fatal("expected canceled context error")
	}
}

func TestCompareDoesNotCreateFiles(t *testing.T) {
	// Keep an explicit filesystem assertion in the test suite: comparison must
	// be read-only and never publish an output checkpoint.
	dir := t.TempDir()
	t.Chdir(dir)
	_, _ = Compare(context.Background(), CompareRequest{})
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 0 {
		t.Fatalf("Compare unexpectedly created files: %v", entries)
	}
}
