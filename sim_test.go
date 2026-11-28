package main

import (
	"math"
	"sort"
	"testing"
)

// TestInvariants runs every policy and checks physical conservation laws:
// all jobs finish, no GPU is double-booked, and trained steps balance
// (steps executed = steps kept + steps lost to preemption).
func TestInvariants(t *testing.T) {
	jobs, numGPUs := generateWorkload(seed)
	for _, policy := range allPolicies {
		for _, protect := range []bool{true, false} {
			res := NewSim(baseConfig(policy, protect, numGPUs), cloneJobs(jobs)).Run()
			name := policy
			if protect {
				name += "+protect"
			}

			// 1. every job completes
			for _, j := range res.Jobs {
				if j.End < 0 {
					t.Fatalf("%s: job %d never completed", name, j.ID)
				}
			}

			// 2. no GPU hosts two intervals at the same time
			perGPU := make(map[int][][2]float64)
			for _, j := range res.Jobs {
				for _, iv := range j.Intervals {
					if iv.K == "lost" {
						continue // lost segments mark discarded work, not occupancy... they do overlap the freed instant
					}
					for g := iv.G; g < iv.G+iv.N; g++ {
						perGPU[g] = append(perGPU[g], [2]float64{iv.S, iv.E})
					}
				}
			}
			for g, ivs := range perGPU {
				sort.Slice(ivs, func(a, b int) bool { return ivs[a][0] < ivs[b][0] })
				for i := 1; i < len(ivs); i++ {
					if ivs[i][0] < ivs[i-1][1]-1e-6 {
						t.Fatalf("%s: GPU %d double-booked at %.0f", name, g, ivs[i][0])
					}
				}
			}

			// 3. step conservation: trained = kept + lost
			for _, j := range res.Jobs {
				var trainSec float64
				for _, iv := range j.Intervals {
					if iv.K == "train" {
						trainSec += iv.E - iv.S
					}
				}
				trained := trainSec / j.StepTime
				want := j.TotalSteps + j.LostSteps
				if math.Abs(trained-want) > math.Max(1, want*1e-6) {
					t.Fatalf("%s: job %d trained %.1f steps, want kept+lost=%.1f", name, j.ID, trained, want)
				}
			}

			// 4. starvation guarantee under protection
			if protect {
				for _, j := range res.Jobs {
					if j.Preemptions > 3 {
						t.Fatalf("%s: job %d preempted %d times despite protection", name, j.ID, j.Preemptions)
					}
				}
			}
		}
	}
}

// TestNotifyLosesNothing: graceful preemption must never lose steps.
func TestNotifyLosesNothing(t *testing.T) {
	jobs, numGPUs := generateWorkload(seed)
	res := NewSim(baseConfig("notify", true, numGPUs), cloneJobs(jobs)).Run()
	for _, p := range res.Preemptions {
		if p.Grace && p.LostSteps != 0 {
			t.Fatalf("graceful preemption of job %d lost %.0f steps", p.Victim, p.LostSteps)
		}
	}
}
