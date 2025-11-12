## 2.526 Util Output

The resource.plan.out file (information file) contains the resource plans for each resource. The resource plan is a list of the resource utilizations in each time bucket. An entry is generated only for time buckets with non-zero capacity. The capacity of flexible Resources might be increased upon request, which is represented by appropriate over-capacity variables.

The Util Output option value determines what resource utilization information is printed in the output file. You can select one of the following values:

- l Capacity: Capacity utilization by constraint (includes utilization percentage)
- l Detail: Capacity utilization based on each operation plan that loads a resource, in chronological order

Default:

Detail

