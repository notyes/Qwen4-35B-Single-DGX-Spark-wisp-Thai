// Header numbers: edit this file for each release, then run ./render-header.sh.
// Source: bench/ frozen results for the release named in `version`.
window.HEADER = {
  version: "v1.4.0",
  model: "Qwen4-35B-A3B",
  hero: "71",                       // agent-turn tok/s, rounded
  speedup: "2.16×",                 // vs the base below
  claim: "faster than v1.0.0, same quality",
  compareTitle: "Agent-turn throughput comparison",
  compare: [                        // last row is highlighted as this recipe
    ["v1.0.0 (no MTP)", "32.8 tok/s"],
    ["This recipe (v1.4.0)", "70.9 tok/s"],
  ],
  stats: [                          // [value, label, note]
    ["63", "Prose", "Temperature 0 · cold start"],
    ["83", "Code", "Temperature 0 · cold start"],
    ["227", "8 concurrent requests", "Total, sampled"],
  ],
  foot: "v1.4.0 · vLLM · DFlash2 drafter (3 tokens) · NVFP4 + FP8 GDN · image input · Docker Compose  |  Agent turns: sampled · thinking on · tool calls · frozen bench",
  repo: "github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark",
};
