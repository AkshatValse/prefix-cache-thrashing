# Trace statistics (arrival shape only)

Computed by scripts/describe_traces.py from the per-10-second counts in this folder. Blocks are non-overlapping; the last partial window is dropped; n/a means fewer than 20 blocks. IDC = variance / mean of the block counts (1 for a Poisson process at any window; at 10 min and 1 h it also carries the daily cycle, since the counts are not detrended). The threshold fractions use the mean of the whole trace, so a trace that spans a weekend or a daily cycle shows part of that structure as exceedance; when the mean count per window is below about 5, the fractions mostly reflect that counts are integers (one arrival is already several times the mean).

## Size and mean rate

| trace | requests | span (h) | mean rate (req/s) | mean per 10 s |
|---|---:|---:|---:|---:|
| azure23_code | 8768 | 0.95 | 2.5563 | 25.56 |
| azure23_conv | 19364 | 0.97 | 5.5326 | 55.33 |
| azure24_code | 16803398 | 168.00 | 27.7839 | 277.84 |
| azure24_conv | 27303605 | 168.00 | 45.1456 | 451.46 |
| azure_lmm_multimodal | 999945 | 168.00 | 1.6534 | 16.53 |
| burstgpt_12_all | 5288172 | 2904.00 | 0.5058 | 5.06 |
| burstgpt_12_log_API_log | 5052893 | 2903.99 | 0.4833 | 4.83 |
| burstgpt_12_log_Conversation_log | 235278 | 2904.00 | 0.0225 | 0.23 |
| burstgpt_12_model_ChatGPT | 4970267 | 2903.97 | 0.4754 | 4.75 |
| burstgpt_12_model_GPT-4 | 317904 | 2904.00 | 0.0304 | 0.30 |
| burstgpt_3_all | 5344020 | 2639.96 | 0.5623 | 5.62 |
| burstgpt_3_log_API_log | 5110403 | 2639.96 | 0.5377 | 5.38 |
| burstgpt_3_log_Conversation_log | 233616 | 2639.96 | 0.0246 | 0.25 |
| burstgpt_3_model_ChatGPT | 4553781 | 2639.96 | 0.4792 | 4.79 |
| burstgpt_3_model_GPT-4 | 790238 | 2639.96 | 0.0831 | 0.83 |
| copilot_llmcalls | 5727289 | 119.99 | 13.2585 | 132.59 |
| copilot_sessions | 184541 | 119.97 | 0.4273 | 4.27 |
| copilot_userturns | 692221 | 119.98 | 1.6027 | 16.03 |
| freeinference_requests | 399461 | 1680.00 | 0.0660 | 0.66 |
| freeinference_sessionstarts | 5146 | 1679.74 | 0.0009 | 0.01 |
| mooncake_arxiv | 23588 | 1.00 | 6.5522 | 65.52 |
| mooncake_conversation | 11993 | 0.98 | 3.3975 | 33.97 |
| mooncake_synthetic | 3982 | 0.28 | 3.9039 | 39.04 |
| mooncake_toolagent | 23530 | 0.98 | 6.6657 | 66.66 |
| qwen_coder_requests | 42992 | 2.00 | 5.9794 | 59.79 |
| qwen_coder_roots | 26389 | 2.00 | 3.6702 | 36.70 |
| qwen_thinking_requests | 10811 | 2.00 | 1.5036 | 15.04 |
| qwen_thinking_roots | 9611 | 2.00 | 1.3367 | 13.37 |
| qwen_traceA_requests | 42978 | 2.00 | 5.9775 | 59.77 |
| qwen_traceA_roots | 23071 | 2.00 | 3.2088 | 32.09 |
| qwen_traceB_requests | 172580 | 2.00 | 24.0028 | 240.03 |
| qwen_traceB_roots | 172580 | 2.00 | 24.0028 | 240.03 |

## Index of dispersion of counts, and peak-to-mean ratio of the window count

| trace | IDC 10 s | IDC 1 min | IDC 10 min | IDC 1 h | peak/mean 10 s | peak/mean 1 min | peak/mean 10 min | peak/mean 1 h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| azure23_code | 71.9 | 166.9 | n/a | n/a | 12.79 | 4.18 | n/a | n/a |
| azure23_conv | 3.9 | 16.4 | n/a | n/a | 1.77 | 1.52 | n/a | n/a |
| azure24_code | 207.2 | 1221.5 | 12102.0 | 72330.5 | 3.96 | 3.53 | 3.16 | 3.01 |
| azure24_conv | 42.7 | 244.2 | 2346.3 | 13631.1 | 2.04 | 1.89 | 1.76 | 1.65 |
| azure_lmm_multimodal | 8.0 | 31.8 | 186.2 | 941.9 | 6.23 | 4.71 | 2.71 | 2.01 |
| burstgpt_12_all | 27.7 | 155.1 | 1329.2 | 6298.1 | 63.26 | 43.33 | 23.38 | 18.30 |
| burstgpt_12_log_API_log | 28.9 | 161.7 | 1385.6 | 6559.6 | 65.79 | 45.24 | 24.32 | 19.09 |
| burstgpt_12_log_Conversation_log | 1.2 | 2.6 | 16.8 | 85.9 | 39.99 | 19.25 | 7.70 | 5.50 |
| burstgpt_12_model_ChatGPT | 28.4 | 160.5 | 1380.4 | 6553.6 | 67.31 | 46.06 | 24.83 | 19.44 |
| burstgpt_12_model_GPT-4 | 12.3 | 45.3 | 278.5 | 800.4 | 684.02 | 598.51 | 347.38 | 72.28 |
| burstgpt_3_all | 44.3 | 229.7 | 1972.8 | 10609.7 | 45.53 | 30.71 | 27.05 | 22.45 |
| burstgpt_3_log_API_log | 46.3 | 239.9 | 2060.7 | 11082.2 | 47.42 | 31.96 | 28.18 | 23.47 |
| burstgpt_3_log_Conversation_log | 1.3 | 2.9 | 19.3 | 99.6 | 28.48 | 18.98 | 9.42 | 5.75 |
| burstgpt_3_model_ChatGPT | 46.9 | 244.3 | 2103.6 | 11468.8 | 53.22 | 35.97 | 29.85 | 26.34 |
| burstgpt_3_model_GPT-4 | 22.5 | 103.2 | 789.8 | 3341.1 | 224.90 | 143.52 | 70.39 | 51.30 |
| copilot_llmcalls | 75.6 | 449.0 | 4455.3 | 26570.3 | 3.21 | 2.96 | 2.73 | 2.64 |
| copilot_sessions | 3.5 | 15.9 | 149.8 | 887.6 | 5.38 | 3.43 | 2.76 | 2.57 |
| copilot_userturns | 10.7 | 59.5 | 586.6 | 3500.3 | 4.12 | 3.13 | 2.87 | 2.74 |
| freeinference_requests | 2.6 | 11.2 | 79.2 | 369.4 | 66.62 | 35.83 | 19.41 | 10.76 |
| freeinference_sessionstarts | 1.2 | 1.3 | 2.4 | 7.5 | 587.55 | 176.26 | 33.29 | 16.32 |
| mooncake_arxiv | 3.5 | 4.1 | n/a | n/a | 1.80 | 1.16 | n/a | n/a |
| mooncake_conversation | 2.1 | 2.9 | n/a | n/a | 1.97 | 1.21 | n/a | n/a |
| mooncake_synthetic | 1.2 | n/a | n/a | n/a | 1.41 | n/a | n/a | n/a |
| mooncake_toolagent | 3.6 | 4.3 | n/a | n/a | 1.98 | 1.17 | n/a | n/a |
| qwen_coder_requests | 1.9 | 5.2 | n/a | n/a | 1.54 | 1.28 | n/a | n/a |
| qwen_coder_roots | 1.3 | 2.3 | n/a | n/a | 1.85 | 1.31 | n/a | n/a |
| qwen_thinking_requests | 7.0 | 22.8 | n/a | n/a | 6.98 | 2.84 | n/a | n/a |
| qwen_thinking_roots | 5.2 | 13.8 | n/a | n/a | 7.33 | 2.41 | n/a | n/a |
| qwen_traceA_requests | 3.6 | 16.4 | n/a | n/a | 1.64 | 1.36 | n/a | n/a |
| qwen_traceA_roots | 1.4 | 2.9 | n/a | n/a | 1.93 | 1.33 | n/a | n/a |
| qwen_traceB_requests | 8.2 | 38.3 | n/a | n/a | 1.54 | 1.36 | n/a | n/a |
| qwen_traceB_roots | 8.2 | 38.3 | n/a | n/a | 1.54 | 1.36 | n/a | n/a |

## Daily cycle (hour-of-day profile, clock of the trace: UTC unless noted)

| trace | peak hour / mean | peak hour | trough hour / mean |
|---|---:|---:|---:|
| azure23_code | n/a (span under 2 days) | n/a | n/a |
| azure23_conv | n/a (span under 2 days) | n/a | n/a |
| azure24_code | 2.16 | 19 | 0.24 |
| azure24_conv | 1.32 | 14 | 0.74 |
| azure_lmm_multimodal | 1.33 | 8 | 0.76 |
| burstgpt_12_all | 1.35 | 16 | 0.54 |
| burstgpt_12_log_API_log | 1.30 | 16 | 0.56 |
| burstgpt_12_log_Conversation_log | 2.43 | 16 | 0.04 |
| burstgpt_12_model_ChatGPT | 1.36 | 16 | 0.56 |
| burstgpt_12_model_GPT-4 | 1.80 | 11 | 0.12 |
| burstgpt_3_all | 1.40 | 20 | 0.61 |
| burstgpt_3_log_API_log | 1.41 | 19 | 0.54 |
| burstgpt_3_log_Conversation_log | 2.36 | 16 | 0.05 |
| burstgpt_3_model_ChatGPT | 1.39 | 19 | 0.55 |
| burstgpt_3_model_GPT-4 | 2.00 | 16 | 0.37 |
| copilot_llmcalls | 1.55 | 13 | 0.46 |
| copilot_sessions | 1.55 | 8 | 0.49 |
| copilot_userturns | 1.58 | 13 | 0.43 |
| freeinference_requests | 1.25 | 13 | 0.67 |
| freeinference_sessionstarts | 1.33 | 10 | 0.64 |
| mooncake_arxiv | n/a (span under 2 days) | n/a | n/a |
| mooncake_conversation | n/a (span under 2 days) | n/a | n/a |
| mooncake_synthetic | n/a (span under 2 days) | n/a | n/a |
| mooncake_toolagent | n/a (span under 2 days) | n/a | n/a |
| qwen_coder_requests | n/a (span under 2 days) | n/a | n/a |
| qwen_coder_roots | n/a (span under 2 days) | n/a | n/a |
| qwen_thinking_requests | n/a (span under 2 days) | n/a | n/a |
| qwen_thinking_roots | n/a (span under 2 days) | n/a | n/a |
| qwen_traceA_requests | n/a (span under 2 days) | n/a | n/a |
| qwen_traceA_roots | n/a (span under 2 days) | n/a | n/a |
| qwen_traceB_requests | n/a (span under 2 days) | n/a | n/a |
| qwen_traceB_roots | n/a (span under 2 days) | n/a | n/a |

## Fraction of time the window rate exceeds a multiple of the trace mean

| trace | window | > 1.25x | > 1.5x | > 2x | > 3x |
|---|---|---:|---:|---:|---:|
| azure23_code | 1 min | 0.3158 | 0.2807 | 0.1579 | 0.0526 |
| azure23_code | 10 min | n/a | n/a | n/a | n/a |
| azure23_conv | 1 min | 0.1724 | 0.0172 | 0.0000 | 0.0000 |
| azure23_conv | 10 min | n/a | n/a | n/a | n/a |
| azure24_code | 1 min | 0.2833 | 0.2558 | 0.1894 | 0.0201 |
| azure24_code | 10 min | 0.2850 | 0.2612 | 0.1956 | 0.0149 |
| azure24_conv | 1 min | 0.2190 | 0.0458 | 0.0000 | 0.0000 |
| azure24_conv | 10 min | 0.2105 | 0.0407 | 0.0000 | 0.0000 |
| azure_lmm_multimodal | 1 min | 0.3006 | 0.1814 | 0.0528 | 0.0032 |
| azure_lmm_multimodal | 10 min | 0.2850 | 0.1221 | 0.0129 | 0.0000 |
| burstgpt_12_all | 1 min | 0.2106 | 0.1930 | 0.1695 | 0.1184 |
| burstgpt_12_all | 10 min | 0.2195 | 0.2041 | 0.1774 | 0.1208 |
| burstgpt_12_log_API_log | 1 min | 0.2082 | 0.1928 | 0.1716 | 0.1234 |
| burstgpt_12_log_API_log | 10 min | 0.2191 | 0.2044 | 0.1799 | 0.1260 |
| burstgpt_12_log_Conversation_log | 1 min | 0.3282 | 0.2068 | 0.2068 | 0.0745 |
| burstgpt_12_log_Conversation_log | 10 min | 0.3276 | 0.2625 | 0.1724 | 0.0687 |
| burstgpt_12_model_ChatGPT | 1 min | 0.2089 | 0.1918 | 0.1689 | 0.1219 |
| burstgpt_12_model_ChatGPT | 10 min | 0.2188 | 0.2016 | 0.1780 | 0.1243 |
| burstgpt_12_model_GPT-4 | 1 min | 0.1352 | 0.1352 | 0.1000 | 0.0700 |
| burstgpt_12_model_GPT-4 | 10 min | 0.1431 | 0.1227 | 0.1023 | 0.0794 |
| burstgpt_3_all | 1 min | 0.1948 | 0.1750 | 0.1388 | 0.0929 |
| burstgpt_3_all | 10 min | 0.2018 | 0.1868 | 0.1463 | 0.0944 |
| burstgpt_3_log_API_log | 1 min | 0.1955 | 0.1756 | 0.1417 | 0.0971 |
| burstgpt_3_log_API_log | 10 min | 0.2013 | 0.1872 | 0.1481 | 0.0975 |
| burstgpt_3_log_Conversation_log | 1 min | 0.3425 | 0.2201 | 0.2201 | 0.0887 |
| burstgpt_3_log_Conversation_log | 10 min | 0.2957 | 0.2351 | 0.1606 | 0.0690 |
| burstgpt_3_model_ChatGPT | 1 min | 0.1914 | 0.1708 | 0.1428 | 0.0903 |
| burstgpt_3_model_ChatGPT | 10 min | 0.1913 | 0.1769 | 0.1467 | 0.0912 |
| burstgpt_3_model_GPT-4 | 1 min | 0.1363 | 0.1198 | 0.0927 | 0.0584 |
| burstgpt_3_model_GPT-4 | 10 min | 0.1474 | 0.1189 | 0.0780 | 0.0544 |
| copilot_llmcalls | 1 min | 0.3378 | 0.2603 | 0.1720 | 0.0000 |
| copilot_llmcalls | 10 min | 0.3421 | 0.2573 | 0.1780 | 0.0000 |
| copilot_sessions | 1 min | 0.3155 | 0.2659 | 0.1592 | 0.0057 |
| copilot_sessions | 10 min | 0.3185 | 0.2629 | 0.1669 | 0.0000 |
| copilot_userturns | 1 min | 0.3308 | 0.2730 | 0.1653 | 0.0011 |
| copilot_userturns | 10 min | 0.3310 | 0.2740 | 0.1613 | 0.0000 |
| freeinference_requests | 1 min | 0.2981 | 0.2513 | 0.1804 | 0.0957 |
| freeinference_requests | 10 min | 0.2904 | 0.2406 | 0.1635 | 0.0746 |
| freeinference_sessionstarts | 1 min | 0.0446 | 0.0446 | 0.0446 | 0.0446 |
| freeinference_sessionstarts | 10 min | 0.2960 | 0.2960 | 0.1064 | 0.1064 |
| mooncake_arxiv | 1 min | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| mooncake_arxiv | 10 min | n/a | n/a | n/a | n/a |
| mooncake_conversation | 1 min | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| mooncake_conversation | 10 min | n/a | n/a | n/a | n/a |
| mooncake_synthetic | 1 min | n/a | n/a | n/a | n/a |
| mooncake_synthetic | 10 min | n/a | n/a | n/a | n/a |
| mooncake_toolagent | 1 min | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| mooncake_toolagent | 10 min | n/a | n/a | n/a | n/a |
| qwen_coder_requests | 1 min | 0.0168 | 0.0000 | 0.0000 | 0.0000 |
| qwen_coder_requests | 10 min | n/a | n/a | n/a | n/a |
| qwen_coder_roots | 1 min | 0.0252 | 0.0000 | 0.0000 | 0.0000 |
| qwen_coder_roots | 10 min | n/a | n/a | n/a | n/a |
| qwen_thinking_requests | 1 min | 0.2437 | 0.1092 | 0.0588 | 0.0000 |
| qwen_thinking_requests | 10 min | n/a | n/a | n/a | n/a |
| qwen_thinking_roots | 1 min | 0.2941 | 0.1597 | 0.0084 | 0.0000 |
| qwen_thinking_roots | 10 min | n/a | n/a | n/a | n/a |
| qwen_traceA_requests | 1 min | 0.1176 | 0.0000 | 0.0000 | 0.0000 |
| qwen_traceA_requests | 10 min | n/a | n/a | n/a | n/a |
| qwen_traceA_roots | 1 min | 0.0168 | 0.0000 | 0.0000 | 0.0000 |
| qwen_traceA_roots | 10 min | n/a | n/a | n/a | n/a |
| qwen_traceB_requests | 1 min | 0.0924 | 0.0000 | 0.0000 | 0.0000 |
| qwen_traceB_requests | 10 min | n/a | n/a | n/a | n/a |
| qwen_traceB_roots | 1 min | 0.0924 | 0.0000 | 0.0000 | 0.0000 |
| qwen_traceB_roots | 10 min | n/a | n/a | n/a | n/a |

## Fraction of time the window rate exceeds a multiple of the trailing-hour rate

The window's rate divided by the mean rate of the 1 h that ended when the window began (what an autoscaler that tracks the last hour would have seen). Needs a trace of at least 2 h.

| trace | window | > 1.25x | > 1.5x | > 2x | > 3x |
|---|---|---:|---:|---:|---:|
| azure23_code | 1 min | n/a | n/a | n/a | n/a |
| azure23_code | 10 min | n/a | n/a | n/a | n/a |
| azure23_conv | 1 min | n/a | n/a | n/a | n/a |
| azure23_conv | 10 min | n/a | n/a | n/a | n/a |
| azure24_code | 1 min | 0.0936 | 0.0124 | 0.0003 | 0.0000 |
| azure24_code | 10 min | 0.0999 | 0.0130 | 0.0000 | 0.0000 |
| azure24_conv | 1 min | 0.0016 | 0.0001 | 0.0000 | 0.0000 |
| azure24_conv | 10 min | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| azure_lmm_multimodal | 1 min | 0.2439 | 0.1322 | 0.0352 | 0.0044 |
| azure_lmm_multimodal | 10 min | 0.1479 | 0.0390 | 0.0030 | 0.0000 |
| burstgpt_12_all | 1 min | 0.2722 | 0.2144 | 0.1430 | 0.0802 |
| burstgpt_12_all | 10 min | 0.3117 | 0.2309 | 0.1498 | 0.0852 |
| burstgpt_12_log_API_log | 1 min | 0.2659 | 0.2067 | 0.1407 | 0.0873 |
| burstgpt_12_log_API_log | 10 min | 0.2942 | 0.2283 | 0.1597 | 0.1070 |
| burstgpt_12_log_Conversation_log | 1 min | 0.2733 | 0.2147 | 0.1384 | 0.0670 |
| burstgpt_12_log_Conversation_log | 10 min | 0.2935 | 0.1985 | 0.1090 | 0.0498 |
| burstgpt_12_model_ChatGPT | 1 min | 0.2688 | 0.2156 | 0.1487 | 0.0868 |
| burstgpt_12_model_ChatGPT | 10 min | 0.3120 | 0.2382 | 0.1559 | 0.0924 |
| burstgpt_12_model_GPT-4 | 1 min | 0.2489 | 0.2101 | 0.1546 | 0.0930 |
| burstgpt_12_model_GPT-4 | 10 min | 0.3081 | 0.2262 | 0.1447 | 0.0742 |
| burstgpt_3_all | 1 min | 0.2670 | 0.1941 | 0.1164 | 0.0597 |
| burstgpt_3_all | 10 min | 0.2617 | 0.1853 | 0.1105 | 0.0571 |
| burstgpt_3_log_API_log | 1 min | 0.2425 | 0.1747 | 0.1114 | 0.0627 |
| burstgpt_3_log_API_log | 10 min | 0.2237 | 0.1701 | 0.1179 | 0.0780 |
| burstgpt_3_log_Conversation_log | 1 min | 0.2810 | 0.2229 | 0.1429 | 0.0706 |
| burstgpt_3_log_Conversation_log | 10 min | 0.3024 | 0.2078 | 0.1144 | 0.0489 |
| burstgpt_3_model_ChatGPT | 1 min | 0.2619 | 0.1999 | 0.1338 | 0.0733 |
| burstgpt_3_model_ChatGPT | 10 min | 0.2758 | 0.2049 | 0.1259 | 0.0657 |
| burstgpt_3_model_GPT-4 | 1 min | 0.2622 | 0.2132 | 0.1499 | 0.0866 |
| burstgpt_3_model_GPT-4 | 10 min | 0.2885 | 0.2143 | 0.1362 | 0.0720 |
| copilot_llmcalls | 1 min | 0.0489 | 0.0013 | 0.0000 | 0.0000 |
| copilot_llmcalls | 10 min | 0.0309 | 0.0000 | 0.0000 | 0.0000 |
| copilot_sessions | 1 min | 0.1634 | 0.0534 | 0.0063 | 0.0013 |
| copilot_sessions | 10 min | 0.0547 | 0.0084 | 0.0014 | 0.0000 |
| copilot_userturns | 1 min | 0.0736 | 0.0052 | 0.0000 | 0.0000 |
| copilot_userturns | 10 min | 0.0281 | 0.0000 | 0.0000 | 0.0000 |
| freeinference_requests | 1 min | 0.2830 | 0.2290 | 0.1550 | 0.0844 |
| freeinference_requests | 10 min | 0.3112 | 0.2311 | 0.1458 | 0.0784 |
| freeinference_sessionstarts | 1 min | 0.0612 | 0.0600 | 0.0578 | 0.0557 |
| freeinference_sessionstarts | 10 min | 0.2660 | 0.2170 | 0.1615 | 0.0970 |
| mooncake_arxiv | 1 min | n/a | n/a | n/a | n/a |
| mooncake_arxiv | 10 min | n/a | n/a | n/a | n/a |
| mooncake_conversation | 1 min | n/a | n/a | n/a | n/a |
| mooncake_conversation | 10 min | n/a | n/a | n/a | n/a |
| mooncake_synthetic | 1 min | n/a | n/a | n/a | n/a |
| mooncake_synthetic | 10 min | n/a | n/a | n/a | n/a |
| mooncake_toolagent | 1 min | n/a | n/a | n/a | n/a |
| mooncake_toolagent | 10 min | n/a | n/a | n/a | n/a |
| qwen_coder_requests | 1 min | n/a | n/a | n/a | n/a |
| qwen_coder_requests | 10 min | n/a | n/a | n/a | n/a |
| qwen_coder_roots | 1 min | n/a | n/a | n/a | n/a |
| qwen_coder_roots | 10 min | n/a | n/a | n/a | n/a |
| qwen_thinking_requests | 1 min | n/a | n/a | n/a | n/a |
| qwen_thinking_requests | 10 min | n/a | n/a | n/a | n/a |
| qwen_thinking_roots | 1 min | n/a | n/a | n/a | n/a |
| qwen_thinking_roots | 10 min | n/a | n/a | n/a | n/a |
| qwen_traceA_requests | 1 min | n/a | n/a | n/a | n/a |
| qwen_traceA_requests | 10 min | n/a | n/a | n/a | n/a |
| qwen_traceA_roots | 1 min | n/a | n/a | n/a | n/a |
| qwen_traceA_roots | 10 min | n/a | n/a | n/a | n/a |
| qwen_traceB_requests | 1 min | n/a | n/a | n/a | n/a |
| qwen_traceB_requests | 10 min | n/a | n/a | n/a | n/a |
| qwen_traceB_roots | 1 min | n/a | n/a | n/a | n/a |
| qwen_traceB_roots | 10 min | n/a | n/a | n/a | n/a |
