## 0.774 Usecase 4

- l WIP of 30 is already available at F2@DC with a demand of 40 units and PIPOSW is enabled at the raw materials.

1001-East

1001-US

Level 2

- l When PIPO is enabled, F2 will consume the Phase-out raw material of RM2 before consuming the WIP.

1001-M D

- l 40 units of RM1 will be consumed along with 40 units of RMX and meets the demand for F2@DC of 40 units.
- l The inventory of 30 units of F2@DC will be unused and F1 demand will not be planned.

Note : To stop the phase-out inventory from creating the fresh supplies, the column value of SKUPlanningParam.RestrictBuildAhead should be set to 1 and DISABLE\_BA\_ACROSS\_SUPPLY\_ EFFECTIVITY property should be enabled in the SRE\_NODE\_CONFIG\_PROPS.

