#!/bin/bash
# Downloads the public arrival traces into one new directory per dataset, outside the repository.
# Run once: bash download_raw.sh   (about 3.5 GB in total)
R="/c/Users/Akshat/Desktop/Claude Code/Nova-Research-wt/COORD/icml-2027/accept_2026-11-30/regime_raw"
dl() { # dir url [name]
  local d="$1" u="$2" n="${3:-$(basename "$2")}"
  [ -s "$R/$d/$n" ] && { echo "have $d/$n"; return; }
  curl -sSL --fail --retry 3 -o "$R/$d/$n.part" "$u" && mv "$R/$d/$n.part" "$R/$d/$n" && echo "ok $d/$n $(stat -c %s "$R/$d/$n")"
}
G=https://github.com
dl burstgpt $G/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_1.csv
dl burstgpt $G/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_2.csv
dl burstgpt $G/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_3.csv
A=https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data
dl azure_llm_2023 $A/AzureLLMInferenceTrace_code.csv
dl azure_llm_2023 $A/AzureLLMInferenceTrace_conv.csv
dl azure_lmm_2025 $A/AzureLMMInferenceTrace_multimodal.csv.gz
dl azure_llm_2024 $G/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv
dl azure_llm_2024 $G/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv
M=https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release
for f in conversation_trace toolagent_trace synthetic_trace; do dl mooncake_fast25 $M/traces/$f.jsonl; done
dl mooncake_fast25 $M/arxiv-trace/mooncake_trace.jsonl
Q=https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main
for f in qwen_traceA qwen_traceB qwen_thinking qwen_coder; do dl qwen_bailian $Q/${f}_blksz_16.jsonl; done
H=https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/resolve/main/release
for w in 2026-05-17_2026-05-23 2026-05-24_2026-05-30 2026-05-31_2026-06-06 2026-06-07_2026-06-13 2026-06-14_2026-06-20 2026-06-21_2026-06-27 2026-06-28_2026-07-04 2026-07-05_2026-07-11 2026-07-12_2026-07-18 2026-07-19_2026-07-25; do  # the first 10 of the 16 weeks only (weeks grow to 0.5 GB each; 1.4 GB kept to stay under the 2 GB limit)
  dl freeinference_agentic $H/$w/processed/requests.parquet requests_$w.parquet
  dl freeinference_agentic $H/$w/processed/sessions.parquet sessions_$w.parquet
done
C=$G/Azure/AzurePublicDataset/releases/download/ghcp-coding-agent-2026
for d in 03 04 05 06 07; do dl azure_copilot_agent_2026 $C/date.2026-06-$d.tar.gz; done
echo DONE
