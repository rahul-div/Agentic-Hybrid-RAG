## 2.226 AlgTraceFilter

This property helps in generating trace logs for a specific SKU. The SKUs must be provided with a delimited list of SKUs. The forbidden delimiter character &amp; is used as separator between item and loc. The forbidden delimiter character ~ is used between multiple SKUs. The order of item and location identifiers is in the Item&amp;Loc format. For example, FG1&amp;Loc1~FG2&amp;Loc2.

The SKU filters only represent the independent demand SKUs and schedule supplies SKUs. In case of scheduled supplies SKUs, the SKU are the yield or destination SKU (not the source). The SKUs filter does not represent the intermediate destinations or the subordinates as filters. All demands and all scheduled supplies for the listed SKUs are traced as per the AlgTraceLevelControl property.

If a SKU does not have any demands or scheduled supplies or the SKU is invalid, those SKU identifier filters are ignored.

