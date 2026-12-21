// Package retrieval provides deterministic, offline retrieval-quality metrics
// for labeled RAG evaluation datasets.
package retrieval

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
)

const (
	DefaultK          = 5
	MaxK              = 1000
	MaxCases          = 10000
	MaxResultsPerCase = 10000
)

// Case is one retrieval evaluation example. Relevance maps stable document or
// chunk IDs to graded relevance (0 means irrelevant; positive values are relevant).
type Case struct {
	ID        string         `json:"id"`
	Query     string         `json:"query"`
	Relevant  map[string]int `json:"relevant"`
	Retrieved []string       `json:"retrieved"`
}

// Metrics contains per-query metrics at K and rank-sensitive aggregate metrics.
// Recall is the fraction of all labeled relevant IDs found in the top K.
// Precision is relevant retrieved IDs divided by K (unfilled slots count as misses).
// NDCG uses graded relevance and exponential gain (2^rel - 1).
type Metrics struct {
	K         int     `json:"k"`
	HitRate   float64 `json:"hit_rate"`
	Recall    float64 `json:"recall"`
	Precision float64 `json:"precision"`
	MRR       float64 `json:"mrr"`
	NDCG      float64 `json:"ndcg"`
}

// CaseResult preserves case-level values for debugging and failure analysis.
type CaseResult struct {
	ID      string  `json:"id"`
	Metrics Metrics `json:"metrics"`
}

// Report is a deterministic aggregate over all cases.
type Report struct {
	CaseCount int          `json:"case_count"`
	Metrics   Metrics      `json:"metrics"`
	Cases     []CaseResult `json:"cases"`
}

// Evaluate validates the dataset and computes retrieval metrics at k.
func Evaluate(cases []Case, k int) (Report, error) {
	if k < 1 || k > MaxK {
		return Report{}, fmt.Errorf("retrieval: k must be between 1 and %d", MaxK)
	}
	if len(cases) == 0 {
		return Report{}, errors.New("retrieval: dataset must contain at least one case")
	}
	if len(cases) > MaxCases {
		return Report{}, fmt.Errorf("retrieval: dataset exceeds %d cases", MaxCases)
	}

	out := Report{CaseCount: len(cases), Cases: make([]CaseResult, 0, len(cases))}
	seenCases := make(map[string]bool, len(cases))
	var sums Metrics
	sums.K = k
	for i := range cases {
		c := cases[i]
		if strings.TrimSpace(c.ID) == "" {
			return Report{}, fmt.Errorf("retrieval: case %d has an empty id", i)
		}
		if seenCases[c.ID] {
			return Report{}, fmt.Errorf("retrieval: duplicate case id %q", c.ID)
		}
		seenCases[c.ID] = true
		if strings.TrimSpace(c.Query) == "" {
			return Report{}, fmt.Errorf("retrieval: case %q has an empty query", c.ID)
		}
		if len(c.Relevant) == 0 {
			return Report{}, fmt.Errorf("retrieval: case %q has no relevance labels", c.ID)
		}
		if len(c.Retrieved) > MaxResultsPerCase {
			return Report{}, fmt.Errorf("retrieval: case %q exceeds %d retrieved IDs", c.ID, MaxResultsPerCase)
		}
		for id, grade := range c.Relevant {
			if strings.TrimSpace(id) == "" {
				return Report{}, fmt.Errorf("retrieval: case %q contains an empty relevant ID", c.ID)
			}
			if grade < 0 || grade > 30 {
				return Report{}, fmt.Errorf("retrieval: case %q relevance for %q must be between 0 and 30", c.ID, id)
			}
		}
		seenRetrieved := map[string]bool{}
		for _, id := range c.Retrieved {
			if strings.TrimSpace(id) == "" {
				return Report{}, fmt.Errorf("retrieval: case %q contains an empty retrieved ID", c.ID)
			}
			if seenRetrieved[id] {
				return Report{}, fmt.Errorf("retrieval: case %q contains duplicate retrieved ID %q", c.ID, id)
			}
			seenRetrieved[id] = true
		}
		m := score(c, k)
		out.Cases = append(out.Cases, CaseResult{ID: c.ID, Metrics: m})
		sums.HitRate += m.HitRate
		sums.Recall += m.Recall
		sums.Precision += m.Precision
		sums.MRR += m.MRR
		sums.NDCG += m.NDCG
	}
	n := float64(len(cases))
	out.Metrics = Metrics{K: k, HitRate: sums.HitRate / n, Recall: sums.Recall / n, Precision: sums.Precision / n, MRR: sums.MRR / n, NDCG: sums.NDCG / n}
	return out, nil
}

func score(c Case, k int) Metrics {
	retrieved := c.Retrieved
	if len(retrieved) > k {
		retrieved = retrieved[:k]
	}
	relevantCount := 0
	for _, grade := range c.Relevant {
		if grade > 0 {
			relevantCount++
		}
	}
	hits := 0
	reciprocalRank := 0.0
	dcg := 0.0
	for i, id := range retrieved {
		grade := c.Relevant[id]
		if grade > 0 {
			hits++
			if reciprocalRank == 0 {
				reciprocalRank = 1 / float64(i+1)
			}
		}
		if grade > 0 {
			dcg += (math.Pow(2, float64(grade)) - 1) / math.Log2(float64(i+2))
		}
	}
	idealGrades := make([]int, 0, relevantCount)
	for _, grade := range c.Relevant {
		if grade > 0 {
			idealGrades = append(idealGrades, grade)
		}
	}
	sort.Sort(sort.Reverse(sort.IntSlice(idealGrades)))
	idealDCG := 0.0
	for i := 0; i < len(idealGrades) && i < k; i++ {
		idealDCG += (math.Pow(2, float64(idealGrades[i])) - 1) / math.Log2(float64(i+2))
	}
	ndcg := 0.0
	if idealDCG > 0 {
		ndcg = dcg / idealDCG
	}
	return Metrics{
		K: k, HitRate: boolFloat(hits > 0), Recall: float64(hits) / float64(relevantCount),
		Precision: float64(hits) / float64(k), MRR: reciprocalRank, NDCG: ndcg,
	}
}

func boolFloat(v bool) float64 {
	if v {
		return 1
	}
	return 0
}
