package main

import (
	_ "embed"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"sync"
)

//go:embed web/index.html
var indexHTML []byte

var (
	runCache   = map[string]*Result{}
	cacheMu    sync.Mutex
	cachedJobs []*Job
	cachedGPUs int
)

func cmdServe(args []string) {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	addr := fs.String("addr", ":8080", "listen address")
	fs.Parse(args)

	cachedJobs, cachedGPUs = generateWorkload(seed)

	http.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Write(indexHTML)
	})
	http.HandleFunc("/api/run", handleRun)
	http.HandleFunc("/api/compare", handleCompare)
	http.HandleFunc("/api/recommend", handleRecommend)

	fmt.Printf("serving on http://localhost%s\n", *addr)
	log.Fatal(http.ListenAndServe(*addr, nil))
}

func handleRun(w http.ResponseWriter, r *http.Request) {
	policy := r.URL.Query().Get("policy")
	if policy == "" {
		policy = "priority-cards"
	}
	protect := r.URL.Query().Get("protect") != "0"
	key := fmt.Sprintf("%s/%v", policy, protect)

	cacheMu.Lock()
	res, ok := runCache[key]
	cacheMu.Unlock()
	if !ok {
		res = NewSim(baseConfig(policy, protect, cachedGPUs), cloneJobs(cachedJobs)).Run()
		cacheMu.Lock()
		runCache[key] = res
		cacheMu.Unlock()
	}
	writeJSON(w, res)
}

func handleCompare(w http.ResponseWriter, r *http.Request) {
	var sums []Summary
	for _, p := range allPolicies {
		res := NewSim(baseConfig(p, true, cachedGPUs), cloneJobs(cachedJobs)).Run()
		sums = append(sums, res.Summary)
	}
	writeJSON(w, sums)
}

func handleRecommend(w http.ResponseWriter, r *http.Request) {
	rep := runRecommendation(cachedJobs, cachedGPUs, "priority-cards")
	writeJSON(w, rep)
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	enc := json.NewEncoder(w)
	if err := enc.Encode(v); err != nil {
		log.Printf("encode: %v", err)
	}
}
