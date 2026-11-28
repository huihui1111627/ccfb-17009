package main

import (
	"math"
	"sort"
)

// Sim is an event-driven cluster simulator. Time advances analytically between
// events (arrivals, checkpoint boundaries, completions, drains, restores), so
// every step and every checkpoint is accounted for without per-step iteration.
type Sim struct {
	cfg     Config
	jobs    []*Job
	queue   []*Job
	time    float64
	free    []bool
	freeCnt int
	arr     []*Job
	arrIdx  int
	cooling []*Job // preempted jobs waiting out their requeue cooldown
	done    int
	preempts []Preemption
}

func NewSim(cfg Config, jobs []*Job) *Sim {
	s := &Sim{cfg: cfg, jobs: jobs, free: make([]bool, cfg.NumGPUs), freeCnt: cfg.NumGPUs}
	for i := range s.free {
		s.free[i] = true
	}
	s.arr = make([]*Job, len(jobs))
	copy(s.arr, jobs)
	sort.Slice(s.arr, func(i, j int) bool { return s.arr[i].SubmitTime < s.arr[j].SubmitTime })
	// apply recommended checkpoint intervals if provided
	for id, iv := range cfg.Recommended {
		if id >= 0 && id < len(jobs) {
			jobs[id].CkptInterval = iv
		}
	}
	return s
}

func (s *Sim) Run() *Result {
	for {
		s.schedule()
		if s.done == len(s.jobs) {
			break
		}
		t := s.nextEventTime()
		if math.IsInf(t, 1) {
			break
		}
		s.advance(t)
		s.processArrivals()
		s.processCooling()
		s.processJobs()
	}
	return s.buildResult()
}

// advance moves time forward, crediting training steps to all running jobs.
func (s *Sim) advance(to float64) {
	dt := to - s.time
	if dt <= 0 {
		return
	}
	for _, j := range s.jobs {
		if j.State == StateTraining {
			j.StepsDone += dt / j.StepTime
			j.TrainSec += dt
		}
	}
	s.time = to
}

func (s *Sim) nextEventTime() float64 {
	t := math.Inf(1)
	if s.arrIdx < len(s.arr) {
		t = s.arr[s.arrIdx].SubmitTime
	}
	for _, j := range s.jobs {
		switch j.State {
		case StateTraining:
			rem := j.TotalSteps - j.StepsDone
			toCkpt := j.StepsAtLastCkpt + j.CkptInterval - j.StepsDone
			d := math.Min(rem, toCkpt)
			if d < 0 {
				d = 0
			}
			if c := s.time + d*j.StepTime; c < t {
				t = c
			}
		case StateCheckpointing, StateDraining, StateRestoring:
			if j.CkptEndAt < t {
				t = j.CkptEndAt
			}
		}
	}
	for _, j := range s.cooling {
		if j.RequeueAt < t {
			t = j.RequeueAt
		}
	}
	return t
}

func (s *Sim) processArrivals() {
	for s.arrIdx < len(s.arr) && s.arr[s.arrIdx].SubmitTime <= s.time+1e-9 {
		j := s.arr[s.arrIdx]
		s.arrIdx++
		j.QueuedAt = s.time
		s.queue = append(s.queue, j)
	}
}

// cool parks a preempted job until its requeue cooldown expires.
func (s *Sim) cool(j *Job) {
	j.State = StateQueued
	j.RequeueAt = s.time + s.cfg.RequeueDelay
	s.cooling = append(s.cooling, j)
}

func (s *Sim) processCooling() {
	kept := s.cooling[:0]
	for _, j := range s.cooling {
		if j.RequeueAt <= s.time+1e-9 {
			j.QueuedAt = s.time
			s.queue = append(s.queue, j)
		} else {
			kept = append(kept, j)
		}
	}
	s.cooling = kept
}

func (s *Sim) processJobs() {
	for {
		changed := false
		for _, j := range s.jobs {
			switch j.State {
			case StateTraining:
				if j.StepsDone >= j.TotalSteps-1e-9 {
					s.completeJob(j)
					changed = true
				} else if j.StepsDone >= j.StepsAtLastCkpt+j.CkptInterval-1e-9 {
					s.startCkpt(j)
					changed = true
				}
			case StateCheckpointing:
				if s.time >= j.CkptEndAt-1e-9 {
					s.finishCkpt(j)
					changed = true
				}
			case StateDraining:
				if s.time >= j.CkptEndAt-1e-9 {
					s.finishDrain(j)
					changed = true
				}
			case StateRestoring:
				if s.time >= j.CkptEndAt-1e-9 {
					s.finishRestore(j)
					changed = true
				}
			}
		}
		if !changed {
			return
		}
		s.schedule()
	}
}

// ---- interval recording ----

func (s *Sim) openInterval(j *Job, kind string) {
	j.curK = kind
	j.curS = s.time
}

func (s *Sim) closeInterval(j *Job) {
	if j.curK == "" || s.time-j.curS < 1e-9 {
		j.curK = ""
		return
	}
	g, n := 0, 0
	if len(j.GPUs) > 0 {
		g, n = j.GPUs[0], len(j.GPUs)
	}
	j.Intervals = append(j.Intervals, Interval{K: j.curK, S: j.curS, E: s.time, G: g, N: n})
	j.curK = ""
}

func (s *Sim) pushInterval(j *Job, kind string, from, to float64) {
	if to-from < 1e-9 {
		return
	}
	g, n := 0, 0
	if len(j.GPUs) > 0 {
		g, n = j.GPUs[0], len(j.GPUs)
	}
	j.Intervals = append(j.Intervals, Interval{K: kind, S: from, E: to, G: g, N: n})
}

// ---- job lifecycle transitions ----

func (s *Sim) startCkpt(j *Job) {
	s.closeInterval(j)
	j.State = StateCheckpointing
	j.CkptEndAt = s.time + j.CkptCost
	j.CkptCardSec += j.CkptCost * float64(j.Cards)
	s.openInterval(j, "ckpt")
}

func (s *Sim) finishCkpt(j *Job) {
	s.closeInterval(j)
	j.StepsAtLastCkpt = j.StepsDone
	if gap := s.time - j.LastCkptTime; j.LastCkptTime >= 0 && gap > j.MaxGap {
		j.MaxGap = gap
	}
	j.LastCkptTime = s.time
	j.State = StateTraining
	s.openInterval(j, "train")
}

func (s *Sim) finishDrain(j *Job) {
	// graceful yield: final checkpoint completed, nothing is lost
	s.closeInterval(j)
	j.StepsAtLastCkpt = j.StepsDone
	if gap := s.time - j.LastCkptTime; j.LastCkptTime >= 0 && gap > j.MaxGap {
		j.MaxGap = gap
	}
	j.LastCkptTime = s.time
	s.release(j)
	s.cool(j)
}

func (s *Sim) finishRestore(j *Job) {
	s.closeInterval(j)
	j.LastCkptTime = s.time
	j.State = StateTraining
	s.openInterval(j, "train")
}

func (s *Sim) completeJob(j *Job) {
	s.closeInterval(j)
	j.StepsDone = j.TotalSteps
	if gap := s.time - j.LastCkptTime; j.LastCkptTime >= 0 && gap > j.MaxGap {
		j.MaxGap = gap
	}
	j.End = s.time
	s.release(j)
	j.State = StateDone
	s.done++
}

func (s *Sim) release(j *Job) {
	for _, g := range j.GPUs {
		s.free[g] = true
	}
	s.freeCnt += len(j.GPUs)
	j.GPUs = nil
}

// alloc finds a contiguous block of n free GPUs.
func (s *Sim) alloc(n int) []int {
	if n > s.freeCnt {
		return nil
	}
	for start := 0; start+n <= s.cfg.NumGPUs; start++ {
		ok := true
		for k := 0; k < n; k++ {
			if !s.free[start+k] {
				ok = false
				break
			}
		}
		if ok {
			gs := make([]int, n)
			for k := 0; k < n; k++ {
				s.free[start+k] = false
				gs[k] = start + k
			}
			s.freeCnt -= n
			return gs
		}
	}
	return nil
}

func (s *Sim) startJob(j *Job, gs []int) {
	j.GPUs = gs
	j.QueueSec += s.time - j.QueuedAt
	if j.FirstStart < 0 {
		j.FirstStart = s.time
	}
	if j.EverStarted {
		// was preempted before: pay reload + restore cost
		j.State = StateRestoring
		j.RestoreStart = s.time
		j.CkptEndAt = s.time + j.RestoreCost
		j.RestCardSec += j.RestoreCost * float64(j.Cards)
		s.openInterval(j, "restore")
	} else {
		j.EverStarted = true
		j.State = StateTraining
		j.LastCkptTime = s.time
		s.openInterval(j, "train")
	}
}

// ---- scheduling & preemption ----

func (s *Sim) effPriority(j *Job) int {
	p := j.Priority
	if s.cfg.AgingWindow > 0 {
		p += int((s.time - j.QueuedAt) / s.cfg.AgingWindow)
	}
	return p
}

func (s *Sim) schedule() {
	for len(s.queue) > 0 {
		// highest effective priority first, then longest waiting
		sort.Slice(s.queue, func(a, b int) bool {
			ea, eb := s.effPriority(s.queue[a]), s.effPriority(s.queue[b])
			if ea != eb {
				return ea > eb
			}
			return s.queue[a].QueuedAt < s.queue[b].QueuedAt
		})
		started := false
		for i, j := range s.queue {
			if j.Cards > s.freeCnt {
				continue
			}
			if j.PreemptedAt == s.time {
				continue // just preempted at this instant; may not bounce straight back
			}
			gs := s.alloc(j.Cards)
			if gs == nil {
				continue // fragmented: no contiguous block right now
			}
			s.queue = append(s.queue[:i], s.queue[i+1:]...)
			s.startJob(j, gs)
			started = true
			break
		}
		if started {
			continue
		}
		// nothing fits: walk the queue in priority order and preempt for the
		// first job that is allowed to preempt (an aged low-priority job at
		// the head cannot, but a fresh high-priority job behind it can).
		preempted := false
		for _, j := range s.queue {
			if s.tryPreempt(j) {
				preempted = true
				break
			}
		}
		if !preempted {
			return
		}
	}
}

// tryPreempt frees cards for job j by preempting lower-priority running jobs.
// Returns true if any preemption was initiated.
func (s *Sim) tryPreempt(j *Job) bool {
	need := j.Cards - s.freeCnt
	if need <= 0 {
		return false
	}
	// cards already being freed by draining victims count toward the goal
	draining := 0
	for _, o := range s.jobs {
		if o.State == StateDraining {
			draining += o.Cards
		}
	}
	if draining >= need {
		return false // a drain is already on the way; wait for it
	}

	var cands []*Job
	total := 0
	for _, o := range s.jobs {
		running := o.State == StateTraining || o.State == StateCheckpointing || o.State == StateRestoring
		if !running || o.Priority >= j.Priority {
			continue
		}
		if s.cfg.Protect && o.Preemptions >= s.cfg.MaxPreemptions {
			continue // starvation protection: this job may not be preempted again
		}
		cands = append(cands, o)
		total += o.Cards
	}
	if total < need {
		return false // even preempting everything lower wouldn't fit the job
	}

	orderVictims(cands, s.cfg.Policy, s.time)

	freed := 0
	for _, v := range cands {
		if freed >= need {
			break
		}
		if s.cfg.Policy == "notify" {
			s.notifyVictim(v, j)
		} else {
			s.preemptVictim(v, j)
		}
		freed += v.Cards
	}
	return true
}

// preemptVictim immediately kills v; all work since its last checkpoint is lost.
func (s *Sim) preemptVictim(v, by *Job) {
	s.closeInterval(v)
	lost := v.StepsDone - v.StepsAtLastCkpt
	if lost < 0 {
		lost = 0
	}
	lostFrom := v.LastCkptTime
	if v.State == StateRestoring {
		// killed while reloading: the restore itself is wasted
		lost = 0
		lostFrom = v.RestoreStart
		v.LostCardSec += (s.time - v.RestoreStart) * float64(v.Cards)
	}
	v.LostSteps += lost
	v.LostCardSec += lost * v.StepTime * float64(v.Cards)
	s.pushInterval(v, "lost", lostFrom, s.time)
	if gap := s.time - v.LastCkptTime; v.LastCkptTime >= 0 && gap > v.MaxGap {
		v.MaxGap = gap // long stretch with no completed checkpoint
	}
	v.StepsDone = v.StepsAtLastCkpt // roll back to last checkpoint
	v.Preemptions++
	s.preempts = append(s.preempts, Preemption{
		Time: s.time, Victim: v.ID, Preemptor: by.ID, LostSteps: lost, Grace: false,
		MidTrain: v.State == StateTraining || v.State == StateCheckpointing,
	})
	s.release(v)
	v.PreemptedAt = s.time
	s.cool(v)
}

// notifyVictim asks v to write one final checkpoint and then yield (graceful).
func (s *Sim) notifyVictim(v, by *Job) {
	s.closeInterval(v)
	v.Preemptions++
	v.PreemptedAt = s.time
	s.preempts = append(s.preempts, Preemption{
		Time: s.time, Victim: v.ID, Preemptor: by.ID, LostSteps: 0, Grace: true,
		MidTrain: v.State == StateTraining || v.State == StateCheckpointing,
	})
	if v.State == StateCheckpointing {
		// already writing a checkpoint; just mark it as the final one
		v.State = StateDraining
		s.openInterval(v, "drain")
		return
	}
	if v.State == StateRestoring {
		// nothing to save yet; kill immediately like a hard preemption
		v.LostCardSec += (s.time - v.RestoreStart) * float64(v.Cards)
		s.pushInterval(v, "lost", v.RestoreStart, s.time)
		s.release(v)
		s.cool(v)
		return
	}
	v.State = StateDraining
	v.CkptEndAt = s.time + v.CkptCost
	v.DrainCardSec += v.CkptCost * float64(v.Cards)
	s.openInterval(v, "drain")
}

// ---- result ----

func (s *Sim) buildResult() *Result {
	res := &Result{
		Policy:      s.cfg.Policy,
		NumGPUs:     s.cfg.NumGPUs,
		Horizon:     s.time,
		Jobs:        s.jobs,
		Preemptions: s.preempts,
	}
	sum := Summary{Policy: s.cfg.Policy, Protect: s.cfg.Protect, Jobs: len(s.jobs)}
	// fraction of preemptions that hit a job mid-training (the rest hit jobs
	// still restoring, which lose no steps) — used by the loss predictor
	midTrain := 0
	for _, p := range s.preempts {
		if p.MidTrain {
			midTrain++
		}
	}
	pTrain := 1.0
	if len(s.preempts) > 0 {
		pTrain = float64(midTrain) / float64(len(s.preempts))
	}
	var highWaitSum float64
	var highN int
	var trainCardSec float64
	for _, j := range s.jobs {
		sum.LostCardHours += j.LostCardSec / 3600
		sum.CkptCardHours += j.CkptCardSec / 3600
		sum.DrainCardHours += j.DrainCardSec / 3600
		sum.RestoreCardHours += j.RestCardSec / 3600
		trainCardSec += j.TrainSec * float64(j.Cards)
		// analytic prediction of lost card-time for this job:
		// each mid-training preemption loses on average half a checkpoint interval
		sum.PredLostCardHours += pTrain * float64(j.Preemptions) * (j.CkptInterval * j.StepTime / 2) * float64(j.Cards) / 3600
		if j.Preemptions > sum.MaxPreemptions {
			sum.MaxPreemptions = j.Preemptions
		}
		if j.Preemptions > s.cfg.MaxPreemptions {
			sum.StarvedJobs++
		}
		if j.MaxGap/3600 > sum.MaxGapHours {
			sum.MaxGapHours = j.MaxGap / 3600
		}
		if j.Priority >= 2 && j.FirstStart >= 0 {
			w := j.FirstStart - j.SubmitTime
			highWaitSum += w
			highN++
			if w > sum.HighWaitMax {
				sum.HighWaitMax = w
			}
		}
	}
	sum.Preemptions = len(s.preempts)
	sum.WasteCardHours = sum.LostCardHours + sum.CkptCardHours + sum.DrainCardHours + sum.RestoreCardHours
	if highN > 0 {
		sum.HighWaitAvg = highWaitSum / float64(highN)
	}
	sum.MakespanHours = s.time / 3600
	if s.time > 0 {
		sum.GPUUtilization = trainCardSec / (s.time * float64(s.cfg.NumGPUs))
	}
	res.Summary = sum
	return res
}
