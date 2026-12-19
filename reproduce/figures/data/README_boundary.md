# Reading the boundary panels

Each row of boundary_cuts.csv gives a pool and test, an arrival level relative to the cache-off rate (the rate measured with caching disabled, also called the all-miss rate), the number of trials and the number whose hits recovered. For fine cuts, the separate falling, rising and other counts refer to backlog classification. A falling backlog and recovered hits can occur in the same run. Only the three backlog classes are mutually exclusive.

The saturation study supplies boundary_sat_runs.csv and boundary_sat_summary.csv. The fine-cut summary records the fitted center and profile interval for the 300,000-token pool. The supplied plotting code draws these estimates directly. The threshold script can refit the boundary from the released labels. Full logs needed to classify the original runs are omitted. Sample labels replace machine and scheduler identifiers.

