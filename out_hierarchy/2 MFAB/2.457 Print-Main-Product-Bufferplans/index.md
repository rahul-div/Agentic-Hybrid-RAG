## 2.457 Print Main Product Bufferplans

Based on the value of this option, either Main Product or Co-product plans are written in LP output file lpopt.bufferplans.out (1: main product and 0: co-product).

Default: 0

Breakout

Breakout provides additional information about the purpose of each operation plan. The information can be used in real-time decisions when running a plan. In real time, new conditions such as how to respond to unexpected delays in the receipt of material must be evaluated. In cases, the planner or dispatcher intends to know what is affected if an operation plan is delayed or resized to supply less.

Breakout partitions each operation plan and each part can be assigned to a specific demand, a specific minimum safety stock band, or just to inventory. It does not recognize the potential dual purpose of a plan. For example, a plan that ultimately meets demands at time t in the meantime meets a certain level of safety stock. However, this is not a severe drawback as it is probably more important to recognize the effect of an event on demand than on intended inventory levels.

Algorithm : Breakout is a post planning activity. The manner of breakout does not impact the actual plan quality. The breakout algorithm traverses in the following order:

- l Reverse topological order (downstream to upstream buffers)
- l Forward chronological order (earliest to latest time buckets)

The algorithm moves buffer by buffer and at each level it matches consumers to the producers. At this step, it transfers breakout information from consumers to producers. For each buffer or bucket, the consuming operations are processed in the following order:

- l Breakout category
- l Chronological order
- l Demand rank to break the ties between demands

For the different types of consumers such as customer orders, forecasts, fixed consumers, safety stock requirements, the breakout algorithm performs the following tasks:

- l Assign the consumers to any unassigned WIP that is nearest to but before the consume event
- l Reduce the quantity to be broken out on the consumer and increase it on the producer
- l Repeat the following till all consumer events are exhausted or no producer events exist with unassigned quantity:
- o Assign the remaining quantity to the producer event nearest to but before the consumer event
- o Reduce the quantity to be broken out on the consumer and increase it on the producer
- l If there is some consumer event that is greater in magnitude than the producer events available earlier in time, peg the remaining consumer quantity to future production resulting in Negative on-hand (NOH) situation. The remaining consumer quantity is pegged to the WIP or producer events whichever occur earlier. The inventory available at the end of the planning horizon is pegged to minimum safety stock requirements (if any) or excess stock.

Limitations of the breakout algorithm : The know limitations of the breakout algorithm are as follows:

- l The breakout algorithm does not support time based safety stock.
- l Firm supplies are exported WIPs and all WIPs are treated equally. Therefore, the algorithm does not differentiate between firm supplies and actual WIPs.
- l The breakout algorithm does not support zero length active cycles.

Breakout options : The breakout related options determine how the breakout algorithm selects the producers to be pegged to the different consumers.

The consumers are always selected in the same sequence; the order in which the producers are selected determines the different flavors of breakout.

