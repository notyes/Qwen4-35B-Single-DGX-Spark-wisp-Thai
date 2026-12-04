# Qwen4-35B-A3B on a Single NVIDIA DGX Spark

<p align="center">
  <a href="https://x.com/iamprestonlogan"><img alt="Follow @iamprestonlogan on X" src="https://img.shields.io/badge/Follow-%40iamprestonlogan-000000?style=for-the-badge&logo=x&logoColor=white"></a>
</p>

**Status: placeholder. The first release is coming soon.**

Qwen released **Qwen4-35B-A3B** on December 3, 2026 under the Apache 2.0 license. It is a natively multimodal MoE model with 35B total parameters, 3B active parameters, and a native 1M-token context window. I am building a recipe to run it fast on **one NVIDIA DGX Spark (GB10, Grace Blackwell, 128 GB unified memory)**. The first release will be published in this repo shortly.

## What the recipe will cover

- Running Qwen4-35B-A3B locally on a single DGX Spark, with no second Spark or cluster required
- A quantized checkpoint sized for the GB10's unified memory
- Measured tokens per second, time to first token, and quality numbers from a real DGX Spark
- One-command setup with Docker Compose
- An OpenAI-compatible API for local apps, agents, and coding tools

## Follow along

Star or watch this repo to get notified when the first release is published.

My earlier recipe for the same hardware: [Qwen3.8-Flash-Next on a Single DGX Spark](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast).

---

Keywords: Qwen4, Qwen4-35B, Qwen4-35B-A3B, Qwen 4, DGX Spark, NVIDIA DGX Spark, single DGX Spark, GB10, Grace Blackwell, local LLM, MoE, multimodal, NVFP4, Docker, OpenAI-compatible API, inference recipe.
