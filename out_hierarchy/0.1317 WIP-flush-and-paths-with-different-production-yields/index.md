## 0.1317 WIP flush and paths with different production yields

If there are many supply paths with different production yields, if WIP flush is enabled, and the Minimize alternates objective is used, the WIP quantity in the higher yield path may be preferred to meet demand, regardless of the priority of the path. In such cases, you should use the following objective levels:

- l WIP Flush start marker
- l Minimize fresh starts
- l Minimize normalized alternate operations, subordinates, and Resources: The objective removes the bias towards high yield paths. If there is an alternate path with a higher production yield than the primary path and if there is WIP in the primary and alternate paths, if this objective is not used the WIP in the alternate path may be flushed out first.
- l Minimize usage of alternate operations, subordinates and Resources
- l Plan just-in-time post normalization
- l WIP Flush end marker - Upper bound or WIP Flush end marker - Lower bound

