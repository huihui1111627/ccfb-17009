package main

import "sort"

// orderVictims sorts preemption candidates according to the active policy.
// All policies only consider jobs of strictly lower priority (filtered by the
// caller); they differ in which of those are picked first.
func orderVictims(cands []*Job, policy string, now float64) {
	switch policy {
	case "checkpoint":
		// checkpoint-aware: preempt whoever would lose the fewest card-seconds
		// of work. The scheduler can see each job's exact unsaved progress
		// (steps done since last checkpoint × step time × cards); a job that
		// just checkpointed — or is still restoring and has nothing new to
		// lose — is the cheapest victim.
		sort.Slice(cands, func(a, b int) bool {
			if cands[a].Priority != cands[b].Priority {
				return cands[a].Priority < cands[b].Priority
			}
			la := unsavedCost(cands[a], now)
			lb := unsavedCost(cands[b], now)
			if la != lb {
				return la < lb
			}
			return cands[a].Cards > cands[b].Cards
		})
	case "remaining":
		// fewest remaining steps first: sacrifice jobs that are almost done
		// (their absolute loss is bounded) rather than long-running ones.
		sort.Slice(cands, func(a, b int) bool {
			if cands[a].Priority != cands[b].Priority {
				return cands[a].Priority < cands[b].Priority
			}
			ra := cands[a].TotalSteps - cands[a].StepsDone
			rb := cands[b].TotalSteps - cands[b].StepsDone
			if ra != rb {
				return ra < rb
			}
			return cands[a].Cards > cands[b].Cards
		})
	case "notify":
		// same victim choice as priority-cards, but victims checkpoint first.
		fallthrough
	default: // "priority-cards": the status quo — lowest priority, most cards
		sort.Slice(cands, func(a, b int) bool {
			if cands[a].Priority != cands[b].Priority {
				return cands[a].Priority < cands[b].Priority
			}
			return cands[a].Cards > cands[b].Cards
		})
	}
}

var allPolicies = []string{"priority-cards", "checkpoint", "remaining", "notify"}

// unsavedCost estimates the card-seconds thrown away if j is preempted now:
// training steps since its last checkpoint, plus any restore already in progress.
func unsavedCost(j *Job, now float64) float64 {
	c := (j.StepsDone - j.StepsAtLastCkpt) * j.StepTime * float64(j.Cards)
	if j.State == StateRestoring {
		c += (now - j.RestoreStart) * float64(j.Cards)
	}
	return c
}
