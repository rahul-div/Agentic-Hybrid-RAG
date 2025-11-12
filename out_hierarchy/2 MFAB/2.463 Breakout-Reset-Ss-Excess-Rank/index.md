## 2.463 Breakout Reset Ss Excess Rank

The option helps in the LPOpt-MAP cleanup workflow. The option works with the map\_wip\_file option only, because it impacts the pegging of the WIP producers only. The option determines the rank assigned to the WIP production pegged to the safety stock and excess stock.

- l If the option value is False , the WIP is pegged to safety stock and excess stock and assigned a rank of 10999 + time weight factor.
- l If the option value is set to True , the WIP is pegged to safety stock and excess stock and assigned a rank of 0.

