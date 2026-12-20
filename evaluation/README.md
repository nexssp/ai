# evaluation

`github.com/nexssp/ai/evaluation` is a deterministic, inference-independent
output validation package. It does not execute models, inspect checkpoints,
select providers, or make subjective quality claims.

## Example

```go
tests := []evaluation.TestCase{
    {
        ID: "json-response",
        Prompt: "Return a JSON object with an ok field.",
        Checks: []evaluation.Check{
            {Type: evaluation.CheckJSONValid},
            {Type: evaluation.CheckContains, Value: `"ok"`},
        },
    },
}
results := []evaluation.CaseResult{
    {ID: "json-response", Output: `{"ok":true}`, ExitCode: 0},
}
report, err := evaluation.Evaluate(tests, results)
```

Supported checks:

- `contains`, `not_contains`, `exact`
- `regex`
- `json_valid`
- `exit_code` (set `Value` to the expected integer)

Every case must have at least one check. The result set must match the test
case IDs exactly. Empty suites, duplicate IDs, missing/extra results, unknown
check types, and invalid regular expressions return errors.

`evaluation.Compare(baseline, candidate)` requires identical case IDs and
returns per-case improvements/regressions plus the pass-rate delta in
percentage points. This is a deterministic assertion score, not a general
measure of model quality. Use held-out tests and human review before claiming
that a model is better.
