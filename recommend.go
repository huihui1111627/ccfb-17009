package main

import "math"

// RecommendReport holds the output of the recommend command.
type RecommendReport struct {
	Jobs             []*Job  `json:"jobs"`
	TotPredLostCardH float64 `json:"totPredLostCardH"`
	TotActLostCardH  float64 `json:"totActLostCardH"`
	TotPredLostSteps float64 `json:"totPredLostSteps"`
	TotActLostSteps  float64 `json:"totActLostSteps"`
	OldWasteCardH    float64 `json:"oldWasteCardH"`
	NewWasteCardH    float64 `json:"newWasteCardH"`
}

// recommendIntervals estimates each job's preemption rate lambda (preemptions
// per second of occupancy) from a baseline run and computes the interval that
// minimizes expected overhead:
//
//	overhead rate = C/tau          (checkpoint cost C every tau seconds)
//	              + lambda * tau/2 (expected work lost per preemption)
//
//	d/dtau = 0  =>  tau* = sqrt(2C / lambda)
//
// Jobs never preempted get their priority tier's average rate, so the
// recommendation still reflects how risky their tier is.
func recommendIntervals(base *Result) map[int]float64 {
	// per-tier fallback rates
	tierPre := map[int]float64{}
	tierTime := map[int]float64{}
	for _, j := range base.Jobs {
		occ := j.End - j.FirstStart
		if occ <= 0 {
			continue
		}
		tierPre[j.Priority] += float64(j.Preemptions)
		tierTime[j.Priority] += occ
	}
	rec := map[int]float64{}
	for _, j := range base.Jobs {
		occ := j.End - j.FirstStart
		lambda := 0.0
		if occ > 0 {
			lambda = float64(j.Preemptions) / occ
		}
		if lambda == 0 && tierTime[j.Priority] > 0 {
			lambda = tierPre[j.Priority] / tierTime[j.Priority]
		}
		var tau float64
		if lambda <= 0 {
			tau = 4 * 3600 // no observed preemption risk: save rarely
		} else {
			tau = math.Sqrt(2 * j.CkptCost / lambda)
		}
		tau = clamp(tau, 300, 4*3600) // between 5min and 4h
		steps := math.Max(50, math.Round(tau/j.StepTime))
		if steps > j.TotalSteps {
			steps = j.TotalSteps
		}
		rec[j.ID] = steps
	}
	return rec
}

// predictLost predicts per-job lost steps in a rerun with new intervals.
// Expected preemptions = observed count, or (for jobs never preempted in the
// baseline) their tier's rate × occupancy — a job that happened to escape the
// baseline run still carries its tier's risk. Only a fraction pTrain of
// preemptions hit a job mid-training (the rest catch it still restoring, with
// nothing new to lose), estimated from the baseline's preemption records.
//
//	E[lost steps] = E[preemptions] * pTrain * interval/2
func predictLost(base *Result, rec map[int]float64) map[int]float64 {
	tierPre := map[int]float64{}
	tierTime := map[int]float64{}
	for _, j := range base.Jobs {
		occ := j.End - j.FirstStart
		if occ <= 0 {
			continue
		}
		tierPre[j.Priority] += float64(j.Preemptions)
		tierTime[j.Priority] += occ
	}
	midTrain := 0
	for _, p := range base.Preemptions {
		if p.MidTrain {
			midTrain++
		}
	}
	pTrain := 1.0
	if len(base.Preemptions) > 0 {
		pTrain = float64(midTrain) / float64(len(base.Preemptions))
	}
	pred := map[int]float64{}
	for _, j := range base.Jobs {
		expPre := float64(j.Preemptions)
		if expPre == 0 && tierTime[j.Priority] > 0 {
			occ := j.End - j.FirstStart
			expPre = tierPre[j.Priority] / tierTime[j.Priority] * occ
		}
		pred[j.ID] = expPre * pTrain * rec[j.ID] / 2
	}
	return pred
}

// runRecommendation executes the full recommend experiment:
// baseline run -> recommend -> rerun with recommended intervals -> compare.
func runRecommendation(jobs []*Job, numGPUs int, policy string) *RecommendReport {
	cfg := baseConfig(policy, true, numGPUs)
	base := NewSim(cfg, cloneJobs(jobs)).Run()

	rec := recommendIntervals(base)
	pred := predictLost(base, rec)

	cfg2 := cfg
	cfg2.Recommended = rec
	rerun := NewSim(cfg2, cloneJobs(jobs)).Run()

	rep := &RecommendReport{Jobs: rerun.Jobs}
	baseByID := map[int]*Job{}
	for _, j := range base.Jobs {
		baseByID[j.ID] = j
	}
	for _, j := range rerun.Jobs {
		b := baseByID[j.ID]
		j.RecommendedInterval = rec[j.ID]
		j.PredictedLostSteps = pred[j.ID]
		rep.TotPredLostSteps += pred[j.ID]
		rep.TotActLostSteps += j.LostSteps
		rep.TotPredLostCardH += pred[j.ID] * j.StepTime * float64(j.Cards) / 3600
		rep.TotActLostCardH += j.LostCardSec / 3600
		rep.OldWasteCardH += (b.LostCardSec + b.CkptCardSec + b.RestCardSec) / 3600
		rep.NewWasteCardH += (j.LostCardSec + j.CkptCardSec + j.RestCardSec) / 3600
	}
	return rep
}

// cloneJobs deep-copies a workload so multiple runs don't share state.
func cloneJobs(jobs []*Job) []*Job {
	out := make([]*Job, len(jobs))
	for i, j := range jobs {
		c := *j
		c.State = StateQueued
		c.StepsDone, c.StepsAtLastCkpt = 0, 0
		c.CkptEndAt, c.QueuedAt, c.LastCkptTime, c.RestoreStart = 0, 0, -1, 0
		c.PreemptedAt = -1
		c.GPUs = nil
		c.EverStarted = false
		c.Preemptions = 0
		c.LostSteps, c.LostCardSec, c.CkptCardSec, c.DrainCardSec, c.RestCardSec = 0, 0, 0, 0, 0
		c.QueueSec, c.TrainSec = 0, 0
		c.FirstStart, c.End, c.MaxGap = -1, -1, 0
		c.Intervals = nil
		c.curK = ""
		out[i] = &c
	}
	return out
}
