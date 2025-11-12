## 0.1579 Optimize Capacity Utilization by Target Early Duration in SPARQ

The capacity ask on resources happens only on Just In Time (JIT) by default in SPARQ. If there is a build ahead limit specified on the demands, the capacity in earlier buckets could remain underutilized while the capacity in later buckets could be short. To minimize this behavior and get a more optimal capacity utilization, target early duration can be specified on the demands. This switch is specified on the SKU, so if enabled for every SKU, it leads to performance deterioration. The duration of early build will be defined on the demands. For customer orders, this is defined on the CustOrder itself while for FcstOrder, this is defined in the SKUDmdGroupParam and SKUDemandParam tables.

If this switch is enabled on a SKU, the algorithm asks for the availability of the capacity from before JIT till the target early duration as defined in the demand. If capacity is not available, only then the algorithm uses the later capacity till JIT.

