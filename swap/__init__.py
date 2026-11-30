"""Character swap system: replace the main person in any video with a target identity, optionally
saying new speech, with automatic source cleanup, quality gates and a benchmark.

Pure modules (recipe, prompt, windows, gates) run anywhere; swap.pod.pipeline runs on the GPU pod;
swap.cli orchestrates from a laptop.
"""
