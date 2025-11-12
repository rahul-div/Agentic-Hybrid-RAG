## 2.593 Network Pruning

The Network Pruning is a process of identifying and removing the inactive portions of the supply chain network from the LPOpt model to lighten the model and speed up the runtime. This is applicable for LPOpt solver. To enable this feature, set NetworkPruningSw in SRE\_NODE\_CONFIG\_PROPS to TRUE.

In some datasets it was observed that there were significant portions of the network that did not have any possibility of activity (for example, old obsolete data). There could be portions of the network without any demand, minimum safety stock targets, inventory, production orders (SchedRcpts), distribution orders (VehicleLoadLines etc). For these datasets Network Pruning significantly reduces the runtime and the memory requirement of the LPOpt model depending upon the inactive data that was originally present in the network. In some datasets, network pruning was observed to reduce the runtime or memory by 30% to 50%.

