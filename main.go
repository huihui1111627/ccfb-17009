package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"sort"
)

const seed = 42

func baseConfig(policy string, protect bool, numGPUs int) Config {
	return Config{
		NumGPUs:        numGPUs,
		Policy:         policy,
		Protect:        protect,
		MaxPreemptions: 3,
		AgingWindow:    3600, // +1 effective priority per hour of queue wait
		RequeueDelay:   600,  // 10min cooldown before a preempted job re-enters the queue
	}
}

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(1)
	}
	switch os.Args[1] {
	case "run":
		cmdRun(os.Args[2:])
	case "compare":
		cmdCompare(os.Args[2:])
	case "recommend":
		cmdRecommend(os.Args[2:])
	case "verify":
		cmdVerify(os.Args[2:])
	case "serve":
		cmdServe(os.Args[2:])
	default:
		usage()
		os.Exit(1)
	}
}

func usage() {
	fmt.Println(`schedsim — training cluster preemption/checkpoint simulator

Usage:
  schedsim run       -policy checkpoint -protect=true   run one policy, print stats
  schedsim compare                                        run all victim-selection policies, print comparison
  schedsim recommend                                      recommend checkpoint intervals, predicted vs actual
  schedsim verify                                         verify starvation-freedom guarantee
  schedsim serve   -addr :8080                            web UI (per-GPU timeline, preemption events)`)
}

func cmdRun(args []string) {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	policy := fs.String("policy", "priority-cards", "victim selection policy")
	protect := fs.Bool("protect", true, "starvation protection")
	out := fs.String("out", "", "write full result JSON to file")
	fs.Parse(args)

	jobs, numGPUs := generateWorkload(seed)
	res := NewSim(baseConfig(*policy, *protect, numGPUs), jobs).Run()
	printSummary(res.Summary)
	printTopVictims(res, 10)
	if *out != "" {
		f, err := os.Create(*out)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		defer f.Close()
		enc := json.NewEncoder(f)
		if err := enc.Encode(res); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		fmt.Printf("wrote %s\n", *out)
	}
}

func cmdCompare(args []string) {
	fs := flag.NewFlagSet("compare", flag.ExitOnError)
	protect := fs.Bool("protect", true, "starvation protection")
	fs.Parse(args)

	jobs, numGPUs := generateWorkload(seed)
	var sums []Summary
	for _, p := range allPolicies {
		res := NewSim(baseConfig(p, *protect, numGPUs), cloneJobs(jobs)).Run()
		sums = append(sums, res.Summary)
	}
	fmt.Printf("%-16s %8s %9s %9s %9s %9s %9s | %9s %9s | %10s %10s | %6s %8s\n",
		"policy", "preempt", "lostCardH", "ckptCardH", "drainCardH", "restCardH", "wasteCardH",
		"predLostH", "hiWaitAvg", "hiWaitMax", "maxGapH", "maxPre", "starved")
	for _, s := range sums {
		fmt.Printf("%-16s %8d %9.1f %9.1f %9.1f %9.1f %9.1f | %9.1f %9.0fs | %9.0fs %10.2f | %6d %8d\n",
			s.Policy, s.Preemptions, s.LostCardHours, s.CkptCardHours, s.DrainCardHours,
			s.RestoreCardHours, s.WasteCardHours, s.PredLostCardHours,
			s.HighWaitAvg, s.HighWaitMax, s.MaxGapHours, s.MaxPreemptions, s.StarvedJobs)
	}
	fmt.Println("\n(predLostH = analytic prediction: sum over jobs of preemptions x pTrain x interval/2 x stepTime x cards,")
	fmt.Println(" where pTrain = fraction of preemptions hitting a job mid-training; compare against lostCardH = measured)")
}

func cmdRecommend(args []string) {
	fs := flag.NewFlagSet("recommend", flag.ExitOnError)
	policy := fs.String("policy", "priority-cards", "policy used for baseline + rerun")
	fs.Parse(args)

	jobs, numGPUs := generateWorkload(seed)
	rep := runRecommendation(jobs, numGPUs, *policy)

	fmt.Printf("checkpoint interval recommendation (baseline policy %s)\n\n", *policy)
	fmt.Printf("total waste (lost+ckpt+restore card-hours):  default intervals %9.1f  ->  recommended %9.1f  (%.1f%% reduction)\n\n",
		rep.OldWasteCardH, rep.NewWasteCardH, 100*(rep.OldWasteCardH-rep.NewWasteCardH)/rep.OldWasteCardH)
	fmt.Printf("predicted lost steps total: %12.0f   actual: %12.0f\n", rep.TotPredLostSteps, rep.TotActLostSteps)
	fmt.Printf("predicted lost card-hours:  %12.1f   actual: %12.1f\n\n", rep.TotPredLostCardH, rep.TotActLostCardH)

	// show the jobs with the largest actual loss
	js := append([]*Job(nil), rep.Jobs...)
	sort.Slice(js, func(a, b int) bool { return js[a].LostSteps > js[b].LostSteps })
	fmt.Printf("%-5s %-9s %6s %8s %10s %10s | %12s %12s | %10s\n",
		"id", "priority", "cards", "preempt", "oldInt(min)", "newInt(min)", "predLostSteps", "actLostSteps", "predErr%")
	shown := 0
	for _, j := range js {
		if j.Preemptions == 0 && shown >= 15 {
			break
		}
		if shown >= 25 {
			break
		}
		shown++
		oldMin := baseIntervalOf(j) * j.StepTime / 60
		newMin := j.RecommendedInterval * j.StepTime / 60
		errPct := 0.0
		if j.PredictedLostSteps > 0 {
			errPct = 100 * (j.LostSteps - j.PredictedLostSteps) / j.PredictedLostSteps
		}
		fmt.Printf("%-5d %-9s %6d %8d %10.1f %10.1f | %12.0f %12.0f | %9.1f%%\n",
			j.ID, priorityName(j.Priority), j.Cards, j.Preemptions, oldMin, newMin,
			j.PredictedLostSteps, j.LostSteps, errPct)
	}
}

// baseIntervalOf recovers the job's original interval (rerun jobs carry the
// recommended one; the original is regenerated deterministically).
func baseIntervalOf(j *Job) float64 {
	jobs, _ := generateWorkload(seed)
	if j.ID < len(jobs) {
		return jobs[j.ID].CkptInterval
	}
	return j.CkptInterval
}

func cmdVerify(args []string) {
	fs := flag.NewFlagSet("verify", flag.ExitOnError)
	fs.Parse(args)

	jobs, numGPUs := generateWorkload(seed)
	fmt.Println("starvation guarantee: a job preempted MaxPreemptions(=3) times becomes")
	fmt.Println("non-preemptible; aging (+1 effective priority per hour queued) guarantees")
	fmt.Println("it is eventually scheduled. Running with protection OFF vs ON (policy=priority-cards):")
	fmt.Println()
	for _, protect := range []bool{false, true} {
		res := NewSim(baseConfig("priority-cards", protect, numGPUs), cloneJobs(jobs)).Run()
		s := res.Summary
		incomplete := 0
		for _, j := range res.Jobs {
			if j.End < 0 {
				incomplete++
			}
		}
		fmt.Printf("protect=%-5v  completed=%d/%d  maxPreemptions=%d  jobsPreempted>3=%d  maxNoCheckpointGap=%.2fh  lostCardH=%.1f\n",
			protect, s.Jobs-incomplete, s.Jobs, s.MaxPreemptions, s.StarvedJobs, s.MaxGapHours, s.LostCardHours)
		if protect && (s.MaxPreemptions > 3 || incomplete > 0) {
			fmt.Println("  FAIL: guarantee violated")
		} else if protect {
			fmt.Println("  PASS: no job preempted more than 3 times, every job completed")
		}
	}
}

func printSummary(s Summary) {
	fmt.Printf("policy=%s protect=%v  jobs=%d  preemptions=%d\n",
		s.Policy, s.Protect, s.Jobs, s.Preemptions)
	fmt.Printf("  lost work:        %9.1f card-hours\n", s.LostCardHours)
	fmt.Printf("  checkpoint cost:  %9.1f card-hours\n", s.CkptCardHours)
	fmt.Printf("  drain cost:       %9.1f card-hours\n", s.DrainCardHours)
	fmt.Printf("  restore cost:     %9.1f card-hours\n", s.RestoreCardHours)
	fmt.Printf("  total waste:      %9.1f card-hours (predicted lost %.1f)\n", s.WasteCardHours, s.PredLostCardHours)
	fmt.Printf("  high-prio wait:   avg %.0fs  max %.0fs\n", s.HighWaitAvg, s.HighWaitMax)
	fmt.Printf("  max preemptions/job: %d   starved(>%d): %d   max no-checkpoint gap: %.2fh\n",
		s.MaxPreemptions, 3, s.StarvedJobs, s.MaxGapHours)
	fmt.Printf("  makespan: %.1fh   GPU utilization(train): %.1f%%\n", s.MakespanHours, 100*s.GPUUtilization)
}

func printTopVictims(res *Result, n int) {
	js := append([]*Job(nil), res.Jobs...)
	sort.Slice(js, func(a, b int) bool { return js[a].LostCardSec > js[b].LostCardSec })
	fmt.Printf("\ntop %d jobs by lost card-time:\n", n)
	fmt.Printf("%-5s %-9s %6s %8s %12s %12s %10s\n", "id", "priority", "cards", "preempt", "lostSteps", "lostCardH", "maxGapH")
	for i := 0; i < n && i < len(js); i++ {
		j := js[i]
		if j.LostCardSec <= 0 {
			break
		}
		fmt.Printf("%-5d %-9s %6d %8d %12.0f %12.2f %10.2f\n",
			j.ID, priorityName(j.Priority), j.Cards, j.Preemptions, j.LostSteps, j.LostCardSec/3600, j.MaxGap/3600)
	}
}
