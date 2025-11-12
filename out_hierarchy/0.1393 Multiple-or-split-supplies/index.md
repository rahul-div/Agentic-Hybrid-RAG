## 0.1393 Multiple or split supplies

In certain scenarios, the demand on a finished item is met by multiple supplies. The typical scenarios where supplies are split are as follows:

- l A part of a demand is met just in time (JIT) and the remaining demand quantity is met late.
- l The demand quantity is completely met late.
- l A part of a demand is met just in time (JIT), a part of the demand is met late, and the remaining demand quantity is unmet.
- l A part of a demand is met late and the remaining demand quantity is unmet.
- l Match code planning splits supplies.

To enable this feature, the SplitDemandOrderStatusSw field of the SRE\_NODE\_CONFIG\_PROPS table in the WWF (Foundation) schema is used. By default, SplitDemandOrderStatusSw is On and the supplies are split in appropriate scenarios.

If split supplies are enabled, for the customer and forecast orders, multiple output records pertaining to the different supplies are created in the FcstOrderStatus , CustOrderStatus , IndDmdLink , and OrderLink tables. Each split supply record has a unique SchedSeqNum .

If split supplies are not enabled, after the master plan is generated, the different supplies are consolidated into a single supply and the consolidated supply plan is exported to the output tables.

Deep Tree

Does not support multiple or split supplies.

LPOpt, MAP, SPARQ

Support multiple or split supplies.

