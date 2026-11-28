package main

// JobState is the lifecycle state of a job inside the simulation.
type JobState int

const (
	StateQueued JobState = iota
	StateTraining
	StateCheckpointing // writing a periodic checkpoint (cards held, no training)
	StateDraining      // notified by scheduler: writing one final checkpoint before yielding
	StateRestoring     // re-acquired cards, loading data + last checkpoint
	StateDone
)

// Interval is one colored segment on a job's timeline.
// K: "train" | "ckpt" | "drain" | "restore" | "lost"
type Interval struct {
	K string  `json:"k"`
	S float64 `json:"s"`
	E float64 `json:"e"`
	G int     `json:"g"` // first GPU index (allocation is contiguous)
	N int     `json:"n"` // number of GPUs
}

// Job describes one training job and its mutable runtime state.
type Job struct {
	ID           int     `json:"id"`
	Priority     int     `json:"priority"` // 0=lowest .. 3=highest
	Cards        int     `json:"cards"`
	TotalSteps   float64 `json:"totalSteps"`
	StepTime     float64 `json:"stepTime"` // seconds per step
	CkptInterval float64 `json:"ckptInterval"` // steps between checkpoints
	CkptCost     float64 `json:"ckptCost"`     // seconds to write one checkpoint
	RestoreCost  float64 `json:"restoreCost"`  // seconds to reload data + checkpoint
	SubmitTime   float64 `json:"submit"`

	// ---- runtime state (not all exported to JSON) ----
	State            JobState `json:"-"`
	StepsDone        float64  `json:"-"`
	StepsAtLastCkpt  float64  `json:"-"`
	CkptEndAt        float64  `json:"-"` // when current ckpt/drain/restore finishes
	GPUs             []int    `json:"-"`
	QueuedAt         float64  `json:"-"`
	LastCkptTime     float64  `json:"-"` // wall time of last completed checkpoint / restore / start
	RestoreStart     float64  `json:"-"`
	EverStarted      bool     `json:"-"`
	PreemptedAt      float64  `json:"-"` // sim time of last preemption (-1 if none); banned from restarting at that same instant
	RequeueAt        float64  `json:"-"` // cooling until this time after a preemption

	// ---- metrics ----
	Preemptions   int     `json:"preemptions"`
	LostSteps     float64 `json:"lostSteps"`
	LostCardSec   float64 `json:"lostCardSec"`   // card-seconds of training/restore work thrown away
	CkptCardSec   float64 `json:"ckptCardSec"`   // card-seconds spent writing checkpoints
	DrainCardSec  float64 `json:"drainCardSec"`  // card-seconds spent on notify-checkpoint drains
	RestCardSec   float64 `json:"restoreCardSec"`// card-seconds spent restoring after preemption
	QueueSec      float64 `json:"queueSec"`
	FirstStart    float64 `json:"firstStart"` // -1 until first start
	End           float64 `json:"end"`        // -1 until done
	MaxGap        float64 `json:"maxGap"`     // longest stretch with no completed checkpoint (s)
	TrainSec      float64 `json:"trainSec"`

	Intervals []Interval `json:"intervals"`

	// recommended checkpoint interval (steps), filled by the recommend command
	RecommendedInterval float64 `json:"recommendedInterval,omitempty"`
	PredictedLostSteps  float64 `json:"predictedLostSteps,omitempty"`

	curK string  // currently open interval kind
	curS float64 // currently open interval start
}

// Config tunes one simulation run.
type Config struct {
	NumGPUs        int
	Policy         string // "priority-cards" | "checkpoint" | "remaining" | "notify"
	Protect        bool   // starvation protection on/off
	MaxPreemptions int    // after this many preemptions a job becomes non-preemptible
	AgingWindow    float64// seconds of queue wait per +1 effective priority
	RequeueDelay   float64// cooldown before a preempted job re-enters the queue
	Recommended    map[int]float64 // job ID -> checkpoint interval override (steps)
}

// Preemption records one preemption event.
type Preemption struct {
	Time      float64 `json:"t"`
	Victim    int     `json:"victim"`
	Preemptor int     `json:"preemptor"`
	LostSteps float64 `json:"lostSteps"`
	Grace     bool    `json:"grace"` // true if victim was allowed to checkpoint first
	MidTrain  bool    `json:"midTrain"` // true if victim was actively training (vs restoring)
}

// Summary aggregates one run.
type Summary struct {
	Policy            string  `json:"policy"`
	Protect           bool    `json:"protect"`
	Jobs              int     `json:"jobs"`
	Preemptions       int     `json:"preemptions"`
	LostCardHours     float64 `json:"lostCardHours"`
	CkptCardHours     float64 `json:"ckptCardHours"`
	DrainCardHours    float64 `json:"drainCardHours"`
	RestoreCardHours  float64 `json:"restoreCardHours"`
	WasteCardHours    float64 `json:"wasteCardHours"` // lost + ckpt + drain + restore
	PredLostCardHours float64 `json:"predLostCardHours"` // analytic prediction: preemptions * interval/2 * stepTime * cards
	HighWaitAvg       float64 `json:"highWaitAvg"` // avg queue wait of priority>=2 jobs (s)
	HighWaitMax       float64 `json:"highWaitMax"`
	MaxPreemptions    int     `json:"maxPreemptions"`
	StarvedJobs       int     `json:"starvedJobs"` // jobs preempted more than MaxPreemptions times
	MaxGapHours       float64 `json:"maxGapHours"` // longest no-checkpoint stretch across all jobs
	MakespanHours     float64 `json:"makespanHours"`
	GPUUtilization    float64 `json:"gpuUtilization"`
}

// Result is the full output of one run (also the JSON served to the UI).
type Result struct {
	Policy      string       `json:"policy"`
	NumGPUs     int          `json:"numGPUs"`
	Horizon     float64      `json:"horizon"`
	Jobs        []*Job       `json:"jobs"`
	Preemptions []Preemption `json:"preemptions"`
	Summary     Summary      `json:"summary"`
}

var priorityNames = []string{"P0-low", "P1-mid", "P2-high", "P3-urgent"}

func priorityName(p int) string {
	if p < 0 {
		p = 0
	}
	if p > 3 {
		p = 3
	}
	return priorityNames[p]
}
