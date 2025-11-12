## 0.1320 SPARQ

SPARQ supports multi-level WIP Sweep. The levels are interpreted as the levels upstream from the SKU on which the alternates are modeled and also SKUPlanningParam.UseWIPSw is enabled as defined below.

By default, this field is '1' and hence, this functionality is enabled by default on all SKUs. The algorithm detects alternates for the SKUs where this field is '1' and tries to sweep WIP from the first level alternates during planning.

