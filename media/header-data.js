// Header numbers: edit this file for each release, then run ./render-header.sh.
// Source: bench/ frozen results for the release named in `version`.
window.HEADER = {
  version: "v1.5.0",
  model: "Qwen4-35B-A3B",
  hero: "80",                       // agent-turn tok/s, rounded
  what: ["AGENT", "TURNS"],         // label beside the hero number: 1 or 2 short lines
  speedup: "2.45×",                 // vs the base below
  claim: "faster than v1.0.0, same quality",
  compareTitle: "Agent-turn throughput comparison",
  compare: [                        // last row is highlighted as this recipe
    ["v1.0.0 (no MTP)", "32.8 tok/s"],
    ["This recipe (v1.5.0)", "80.4 tok/s"],
  ],
  stats: [                          // [value, label, note]
    ["70", "Prose", "Temperature 0 · cold start"],
    ["93", "Code", "Temperature 0 · cold start"],
    ["242", "8 concurrent requests", "Total, sampled"],
  ],
};
