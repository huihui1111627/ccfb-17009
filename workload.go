package main

import (
	"math/rand"
	"sort"
)

// generateWorkload builds a realistic cluster workload:
//   - 512 GPUs
//   - ~350 background jobs (priority 0..3, weighted to low/mid) arriving over 3 days
//   - high-priority (P3) jobs arriving in bursts every 6-12h, 2-5 jobs per burst
//   - job sizes from 1 to 128 cards
//   - checkpoint cost and restore cost scale with model size (~ cards)
func generateWorkload(seed int64) ([]*Job, int) {
	rng := rand.New(rand.NewSource(seed))
	const numGPUs = 512
	horizon := 3 * 24 * 3600.0 // 3 days of arrivals

	var jobs []*Job
	id := 0

	mkJob := func(t float64, prio int) *Job {
		cards := pickCards(rng)
		stepTime := 0.5 + rng.Float64()*3.0 // 0.5 .. 3.5 s/step
		// model size scales with cards: checkpoint 15..90s per card, clamped
		ckptCost := clamp(float64(cards)*(15+rng.Float64()*75), 30, 900)
		// restore = reload checkpoint + data pipeline warmup (the "十几分钟" people complain about)
		restoreCost := ckptCost*(1.0+rng.Float64()) + 300 + rng.Float64()*600
		// default checkpoint interval: 30min .. 3h of training (some jobs save rarely!)
		ckptIntervalTime := (0.5 + rng.Float64()*2.5) * 3600
		ckptInterval := ckptIntervalTime / stepTime
		// total training: 3 .. 30 hours of pure step time
		runtime := (3 + rng.Float64()*12) * 3600
		totalSteps := runtime / stepTime
		j := &Job{
			ID:            id,
			Priority:      prio,
			Cards:         cards,
			TotalSteps:    totalSteps,
			StepTime:      stepTime,
			CkptInterval:  ckptInterval,
			CkptCost:      ckptCost,
			RestoreCost:   restoreCost,
			SubmitTime:    t,
			FirstStart:    -1,
			End:           -1,
			LastCkptTime:  -1,
			PreemptedAt:   -1,
		}
		id++
		return j
	}

	// background stream of jobs
	t := 0.0
	for id < 400 {
		t += rng.ExpFloat64() * (horizon / 400)
		if t > horizon {
			break
		}
		prio := pickWeighted(rng, []float64{0.45, 0.35, 0.15, 0.05})
		jobs = append(jobs, mkJob(t, prio))
	}

	// high-priority bursts (P3), 3-6 jobs each, every 4-8 hours
	bt := 3 * 3600.0
	for bt < horizon {
		n := 3 + rng.Intn(4)
		for k := 0; k < n; k++ {
			jobs = append(jobs, mkJob(bt+rng.Float64()*1800, 3))
		}
		bt += (4 + rng.Float64()*4) * 3600
	}

	sort.Slice(jobs, func(i, j int) bool { return jobs[i].SubmitTime < jobs[j].SubmitTime })
	for i, j := range jobs {
		j.ID = i
	}
	return jobs, numGPUs
}

func pickCards(rng *rand.Rand) int {
	// 1,2,4,8,16,32,64,128 with decreasing weights
	opts := []int{1, 2, 4, 8, 16, 32, 64, 128}
	w := []float64{30, 25, 20, 12, 6, 4, 2, 1}
	return opts[pickWeighted(rng, w)]
}

func pickWeighted(rng *rand.Rand, w []float64) int {
	sum := 0.0
	for _, x := range w {
		sum += x
	}
	r := rng.Float64() * sum
	for i, x := range w {
		r -= x
		if r <= 0 {
			return i
		}
	}
	return len(w) - 1
}

func clamp(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
