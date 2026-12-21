package weights

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"hash"
	"io"
	"math"
	"os"
	"sort"

	"github.com/nexssp/ai/weights/safetensors"
)

// CompareRequest compares the tensor payloads of two SafeTensors checkpoints.
// Both selectors use the same explicit SafeTensors adapter as Inspect/Patch.
// Single-file and indexed sharded checkpoints are supported.
type CompareRequest struct {
	Left  Model `json:"left"`
	Right Model `json:"right"`
}

// TensorComparison is a byte-level comparison of a tensor with the same name
// in both checkpoints. SameBytes is meaningful only when SameLayout is true.
type TensorComparison struct {
	Name        string   `json:"name"`
	LeftDType   string   `json:"left_dtype"`
	RightDType  string   `json:"right_dtype"`
	LeftShape   []uint64 `json:"left_shape"`
	RightShape  []uint64 `json:"right_shape"`
	LeftBytes   uint64   `json:"left_bytes"`
	RightBytes  uint64   `json:"right_bytes"`
	SameLayout  bool     `json:"same_layout"`
	SameBytes   bool     `json:"same_bytes"`
	LeftSHA256  string   `json:"left_sha256"`
	RightSHA256 string   `json:"right_sha256"`
}

// Comparison reports exact tensor-payload equality. SharedTensorBytes counts
// payload bytes only for same-name tensors whose dtype, shape, byte length and
// complete raw payload match. It does not imply runtime compatibility.
type Comparison struct {
	LeftModel             Model              `json:"left_model"`
	RightModel            Model              `json:"right_model"`
	LeftSHA256            string             `json:"left_sha256"`
	RightSHA256           string             `json:"right_sha256"`
	ExactCheckpointMatch  bool               `json:"exact_checkpoint_match"`
	MatchingTensorCount   int                `json:"matching_tensor_count"`
	DifferentTensorCount  int                `json:"different_tensor_count"`
	LeftOnlyTensorCount   int                `json:"left_only_tensor_count"`
	RightOnlyTensorCount  int                `json:"right_only_tensor_count"`
	SharedTensorBytes     uint64             `json:"shared_tensor_bytes"`
	ComparableTensorBytes uint64             `json:"comparable_tensor_bytes"`
	Tensors               []TensorComparison `json:"tensors"`
}

// Compare hashes complete tensor payloads directly from the validated
// SafeTensors byte ranges. It never loads an entire tensor or checkpoint into
// memory. For indexed bundles it resolves each tensor to its validated shard.
//
// GGUF is intentionally not accepted in this first implementation: its
// quantized block layouts need a format-specific raw-range accessor. The
// comparison API must not pretend that GGUF payloads are ordinary float arrays.
//
//nolint:gocyclo // Existing comprehensive diff, provenance, and stability checks; split into helpers in a dedicated refactor.
func Compare(ctx context.Context, request CompareRequest) (Comparison, error) {
	if ctx == nil {
		return Comparison{}, errors.New("weights: context is required")
	}
	if err := ctx.Err(); err != nil {
		return Comparison{}, err
	}
	if request.Left.Format != FormatSafeTensors || request.Right.Format != FormatSafeTensors {
		return Comparison{}, fmt.Errorf("%w: weights.Compare currently supports SafeTensors only; GGUF comparison requires a format-specific raw-block implementation", ErrUnsupportedFormat)
	}
	if request.Left.Adapter != AdapterSafeTensorsScalarDelta || request.Right.Adapter != AdapterSafeTensorsScalarDelta {
		return Comparison{}, fmt.Errorf("%w: weights.Compare requires adapter %q on both models", ErrUnsupportedAdapter, AdapterSafeTensorsScalarDelta)
	}

	left, err := openCheckpoint(ctx, request.Left)
	if err != nil {
		return Comparison{}, fmt.Errorf("weights: open left checkpoint: %w", err)
	}
	defer left.Close()

	right, err := openCheckpoint(ctx, request.Right)
	if err != nil {
		return Comparison{}, fmt.Errorf("weights: open right checkpoint: %w", err)
	}
	defer right.Close()

	leftFiles, leftDigest, _, err := left.provenance(ctx)
	if err != nil {
		return Comparison{}, fmt.Errorf("weights: hash left checkpoint: %w", err)
	}
	rightFiles, rightDigest, _, err := right.provenance(ctx)
	if err != nil {
		return Comparison{}, fmt.Errorf("weights: hash right checkpoint: %w", err)
	}

	leftHashes, err := hashCheckpointTensors(ctx, left)
	if err != nil {
		return Comparison{}, fmt.Errorf("weights: hash left tensor payloads: %w", err)
	}
	rightHashes, err := hashCheckpointTensors(ctx, right)
	if err != nil {
		return Comparison{}, fmt.Errorf("weights: hash right tensor payloads: %w", err)
	}

	// Re-hash the file members after tensor hashing. This detects a checkpoint
	// being modified while the comparison is running instead of returning a
	// mixed-time result.
	leftFilesAfter, leftDigestAfter, _, err := left.provenance(ctx)
	if err != nil {
		return Comparison{}, fmt.Errorf("weights: verify left checkpoint stability: %w", err)
	}
	rightFilesAfter, rightDigestAfter, _, err := right.provenance(ctx)
	if err != nil {
		return Comparison{}, fmt.Errorf("weights: verify right checkpoint stability: %w", err)
	}
	if leftDigest != leftDigestAfter || !sameFileDigests(leftFiles, leftFilesAfter) {
		return Comparison{}, errors.New("weights: left checkpoint changed during comparison")
	}
	if rightDigest != rightDigestAfter || !sameFileDigests(rightFiles, rightFilesAfter) {
		return Comparison{}, errors.New("weights: right checkpoint changed during comparison")
	}

	result := Comparison{
		LeftModel:            request.Left,
		RightModel:           request.Right,
		LeftSHA256:           leftDigest,
		RightSHA256:          rightDigest,
		ExactCheckpointMatch: leftDigest == rightDigest,
		Tensors:              make([]TensorComparison, 0),
	}

	leftNames := sortedTensorNames(left.tensors)
	rightNames := sortedTensorNames(right.tensors)
	rightSet := make(map[string]struct{}, len(rightNames))
	for _, name := range rightNames {
		rightSet[name] = struct{}{}
	}
	leftSet := make(map[string]struct{}, len(leftNames))
	for _, name := range leftNames {
		leftSet[name] = struct{}{}
		if _, ok := rightSet[name]; !ok {
			result.LeftOnlyTensorCount++
		}
	}
	for _, name := range rightNames {
		if _, ok := leftSet[name]; !ok {
			result.RightOnlyTensorCount++
		}
	}

	for _, name := range leftNames {
		if err := ctx.Err(); err != nil {
			return Comparison{}, err
		}
		leftInfo := left.tensors[name]
		rightInfo, exists := right.tensors[name]
		if !exists {
			continue
		}

		leftHash := leftHashes[name]
		rightHash := rightHashes[name]
		sameLayout := leftInfo.DType == rightInfo.DType &&
			equalUint64s(leftInfo.Shape, rightInfo.Shape) &&
			leftInfo.Bytes == rightInfo.Bytes
		sameBytes := sameLayout && leftHash.digest == rightHash.digest

		tensorResult := TensorComparison{
			Name:        name,
			LeftDType:   leftInfo.DType,
			RightDType:  rightInfo.DType,
			LeftShape:   append([]uint64(nil), leftInfo.Shape...),
			RightShape:  append([]uint64(nil), rightInfo.Shape...),
			LeftBytes:   leftInfo.Bytes,
			RightBytes:  rightInfo.Bytes,
			SameLayout:  sameLayout,
			SameBytes:   sameBytes,
			LeftSHA256:  leftHash.digest,
			RightSHA256: rightHash.digest,
		}
		result.Tensors = append(result.Tensors, tensorResult)

		if sameLayout {
			if leftInfo.Bytes > math.MaxUint64-result.ComparableTensorBytes {
				return Comparison{}, errors.New("weights: comparable tensor byte count overflows uint64")
			}
			result.ComparableTensorBytes += leftInfo.Bytes
		}
		if sameBytes {
			result.MatchingTensorCount++
			if leftInfo.Bytes > math.MaxUint64-result.SharedTensorBytes {
				return Comparison{}, errors.New("weights: shared tensor byte count overflows uint64")
			}
			result.SharedTensorBytes += leftInfo.Bytes
		} else {
			result.DifferentTensorCount++
		}
	}

	sort.Slice(result.Tensors, func(i, j int) bool {
		return result.Tensors[i].Name < result.Tensors[j].Name
	})
	return result, nil
}

type tensorDigest struct {
	digest string
}

//nolint:gocyclo // Existing shard-open and range-validation flow is intentionally flat; split into helpers in a dedicated refactor.
func hashCheckpointTensors(ctx context.Context, checkpoint *openedCheckpoint) (map[string]tensorDigest, error) {
	// Open and parse each shard only once. The existing checkpoint opener has
	// already validated the index-to-shard mapping and path confinement.
	type openedShard struct {
		file   *os.File
		parsed *safetensors.File
	}
	shards := make(map[string]openedShard)
	defer func() {
		for _, shard := range shards {
			_ = shard.parsed.Close()
		}
	}()

	for _, name := range sortedTensorNames(checkpoint.tensors) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		path := checkpoint.tensorPaths[name]
		if _, ok := shards[path]; ok {
			continue
		}
		file, err := checkpoint.root.Open(path)
		if err != nil {
			return nil, fmt.Errorf("open tensor shard %q: %w", path, err)
		}
		info, err := file.Stat()
		if err != nil {
			_ = file.Close()
			return nil, fmt.Errorf("stat tensor shard %q: %w", path, err)
		}
		if !info.Mode().IsRegular() {
			_ = file.Close()
			return nil, fmt.Errorf("%w: tensor shard %q is not a regular file", ErrUnsupportedLayout, path)
		}
		parsed, err := safetensors.OpenFile(file, path)
		if err != nil {
			// OpenFile owns and closes file on parse failure.
			return nil, fmt.Errorf("parse tensor shard %q: %w", path, err)
		}
		shards[path] = openedShard{file: file, parsed: parsed}
	}

	result := make(map[string]tensorDigest, len(checkpoint.tensors))
	for _, name := range sortedTensorNames(checkpoint.tensors) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		path := checkpoint.tensorPaths[name]
		shard := shards[path]
		info, ok := shard.parsed.Tensors[name]
		if !ok {
			return nil, fmt.Errorf("weights: tensor %q disappeared from validated shard %q", name, path)
		}
		start, end := info.DataOffsets[0], info.DataOffsets[1]
		if end < start {
			return nil, fmt.Errorf("weights: invalid byte range for tensor %q", name)
		}
		length := end - start
		if length > math.MaxInt64 || start > math.MaxInt64 || shard.parsed.DataStart < 0 ||
			shard.parsed.DataStart > math.MaxInt64-int64(start) {
			return nil, fmt.Errorf("weights: byte range overflows for tensor %q", name)
		}
		offset := shard.parsed.DataStart + int64(start)
		stat, err := shard.file.Stat()
		if err != nil {
			return nil, fmt.Errorf("stat tensor shard %q: %w", path, err)
		}
		if offset < 0 || offset > stat.Size() || int64(length) > stat.Size()-offset {
			return nil, fmt.Errorf("weights: tensor %q byte range exceeds shard %q", name, path)
		}
		digest, err := hashSection(ctx, shard.file, offset, int64(length))
		if err != nil {
			return nil, fmt.Errorf("hash tensor %q: %w", name, err)
		}
		result[name] = tensorDigest{digest: digest}
	}
	return result, nil
}

func hashSection(ctx context.Context, file *os.File, offset, length int64) (string, error) {
	if offset < 0 || length < 0 {
		return "", errors.New("weights: negative tensor byte range")
	}
	hasher := sha256.New()
	buffer := make([]byte, 4<<20)
	var consumed int64
	for consumed < length {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		want := int64(len(buffer))
		if remaining := length - consumed; remaining < want {
			want = remaining
		}
		n, err := file.ReadAt(buffer[:int(want)], offset+consumed)
		if err != nil && !errors.Is(err, io.EOF) {
			return "", err
		}
		if int64(n) != want {
			return "", io.ErrUnexpectedEOF
		}
		if err := writeHash(hasher, buffer[:n]); err != nil {
			return "", err
		}
		consumed += int64(n)
	}
	return hex.EncodeToString(hasher.Sum(nil)), nil
}

func writeHash(hasher hash.Hash, data []byte) error {
	_, err := hasher.Write(data)
	return err
}

func equalUint64s(a, b []uint64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func sameFileDigests(a, b []FileDigest) bool {
	if len(a) != len(b) {
		return false
	}
	left := append([]FileDigest(nil), a...)
	right := append([]FileDigest(nil), b...)
	sort.Slice(left, func(i, j int) bool { return left[i].Path < left[j].Path })
	sort.Slice(right, func(i, j int) bool { return right[i].Path < right[j].Path })
	for i := range left {
		if left[i] != right[i] {
			return false
		}
	}
	return true
}
