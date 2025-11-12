## 2.266 Algorithm and performance trace

This feature enables the user to generate multiple levels of algorithm trace logs and control the trace level when running Calculate Master Plan.

It also provides SKU filters to trace only the demands for a selected SKU. The user can enable or disable the algorithm trace using SRE property PROP\_NAME: AlgTraceLevelControl. The valid values are 0, 1, 2, 3, which provides the following trace level controls:

- l When PROP\_VALUE=0, no trace will occur.
- l When PROP\_VALUE=1, trace each scheduled supply planning, and also, trace each independent demand planning. The requested quantity and met quantity is displayed in the output. Two trace messages are displayed per scheduled supply and Inddmd followed by logs for Remove Excess and Postponement of supplies.
- l When PROP\_VALUE=2, trace each scheduled supply planning as per each iteration of need finish date, and also, trace each independent demand planning as per each search need date followed by logs for Remove Excess and Postponement of supplies.
- l When PROP\_VALUE=3, trace the entire supply chain for each of the following:
- o Each scheduled supply or independent demand search need date as in level 1
- o Each supply for a SKU (independent, distribution, or dependent demand)
- o Each supply iterated for a SKU
- o Each supply plan quantity requested for the supply and its planned quantity
- o Each capacity requested quantity and planned capacity return quantity
- o Each material requested quantity and plan material return quantity
- o Each supply removes excess and postponement

The user can also generate trace logs for a particular SKU using SRE property PROP\_NAME: AlgTraceFilter. Only selected SKUs independent demands and scheduled supply planning trace messages are generated. If SKU information is not provided in filter, the logs are generated for all the supplies. The trace logs are generated in the same folder as NodePool Logs.

The SKUs should be provided with a delimited list of SKUs:

- l &amp; : Used as a separator between item and loc.
- l ~ : Used between multiple SKUs.

The order of item and location identifiers will be in "Item&amp;Loc" format. For example, FG1&amp;Loc1~FG2&amp;Loc2.

The SKU filters only represent the independent demand SKUs and schedule supplies SKUs. In case of scheduled supplies SKUs, the SKU will be the yield or destination SKU and not the source.

Note : The SKUs filter does not represent the intermediate destinations or the subordinates as filters. All demands and all the listed SKUs will be traced as per the AlgTraceLevelControl property. If an SKU does not have any demands or scheduled supplies or the SKU is invalid, those SKU identifier filter will be ignored.

