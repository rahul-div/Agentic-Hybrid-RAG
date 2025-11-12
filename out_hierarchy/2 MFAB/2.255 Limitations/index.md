## 2.255 Limitations:

- a. Multi-stage no-carry SKUs in the same supply path is not supported.
- b. No-carry SKUs cannot be modeled on finished goods. They must have at least one level downstream available to push the excess.
- c. Step-level material consumption at the no-carry SKU is not supported.
- d. No-carry SKU with AlternateConsumeFlows immediate downstream is not supported.

Note : If any of the assumptions is violated, StorableSw is reset to 1, push planning is disabled in memory for the SKU, and a warning message is added to the node log.

10. CALC\_STKORDRC\_INDEPENDENTLY : When this flag is set to true, material shortages and resource shortages are not affected by shortness or lateness on stock orders.

The following flags control how Agile-Workflows exports plans after base plan import and root-cause generation and during incremental commits. These are boolean flags with a default value of false.

1. RESIZE\_IMPORT\_PLANS : This flag is always set to False.
- a. NEEDEXPORTS is set to true, all the plans must be exported in base and incremental commits.

Note : IndDmdLink , OrderLink , ExceptionOrderRelation , SKUException , and ResException must be exproted based on the SKIP\_TABLES\_FOR\_EXPORT and SKIP\_ TABLES\_FOR\_INCR\_EXPORT flags.

- b. NEEDEXPORTS is set to false, plans including IndDmdLink , OrderLink , ExceptionOrderRelation , SKUException , and ResException must not be exported in base and incremental commits.
2. SKIP\_TABLES\_FOR\_EXPORT : This flag determines the tables that will be skipped from being exported to the database after the data import into SPARQ with SPARQ as Incremental Plan. By default, ExceptionOrderRelation, ResException, and SKUException tables are skipped.
3. SKIP\_TABLES\_FOR\_INCR\_EXPORT : This flag determines the tables that will be skipped from being exported to the database during incremental plan publish for SPARQ as incremental Plan. By
4. default, IndDmdLink, ResLoadIndDmdLink, OrderLink and *Attrib tables are skipped.
5. If you need to enable Attribute Based Planning, the *Attrib tables need to be removed appropriately from the SKIP\_TABLES\_FOR\_EXPORT and SKIP\_TABLES\_FOR\_INCR\_EXPORT properties.

The following two flags (CAPTURE\_UPSTREAM\_OF\_LT\_CONSTRAINT and SMART\_EXCESS\_CLEANUP) are used to improve the auto re-planning algorithm after increasing WIP capacity.

1. CAPTURE\_UPSTREAM\_OF\_LT\_CONSTRAINT : By default, this is always set to False.
2. SMART\_EXCESS\_CLEANUP : When this flag is set to true, an excess cleanup heuristic runs after planning for all demands in base and incremental what-if plans. During planning, the heuristic identifies the SKUs in which excess is generated. At the end of the planning, the heuristic iterates through these SKUs downstream to upstream and performs excess cleanup. For details, see SPARQ Excess Cleanup.
3. EXCESS\_CLEANUP\_MODE : When it is set to END , SPARQ Excess Cleanup is invoked after planning for all demands in base and incremental what-if plans.
4. USE\_DAILY\_CALENDAR : When this property is set to true, the range-based calendar patterns such as, DAYS\_OF\_WEEK, DAY\_OF\_MONTH and EVERY\_N\_DAYS create an entry in the memory model, only on the day(s) specified.

Data is not imported when USE\_DAILY\_CALENDAR property is false and MondaySw to SundaySw are modeled in CalPattern.

For example, if you define a DAYS\_OF\_WEEK calendar for Monday and Thursday, and define the resource capacity as 100 units for a resource:

- l If this flag is set to false, then for every week, two buckets are created as Monday to Wednesday - 100 units and Thursday to Sunday - 100 units. Any supply plan starting from Monday to Wednesday can consume the capacity from the first (Monday to Wednesday) bucket and any supply plan starting from Thursday to Sunday can consume the capacity from the second (Thursday to Sunday) bucket.
- l If this flag is set to true, then for every week, four buckets are created as Monday - 100, Tuesday to Wednesday - 0, Thursday - 100, Friday to Sunday - 0. Supply plans starting on Monday can consume the capacity from the Monday bucket and supply plans starting from Thursday can consume the capacity only from the third (Thursday) bucket on Thursday. Any supply plans starting from other days are shorted or delayed, if there the build ahead limit is not defined.

By default, this flag is set to false.

5. LATENESS\_BASED\_RC : When this property is set to true, the ROOTCAUSE delays the demand and reports the ROOTCAUSE at the most downstream Flexible SKU. This enables you to not report the lead time constraints that are downstream of the Flexible SKU. The delayed demand is restricted by the MaxLateDur defined for the demand. When the demand reaches the MaxLateDur constraint, the application calculates the lead time constraint at the most upstream SKU where the demand can be planned considering the MaxLateDur. By default, this flag is set to false.
6. NEEDUNCONSTRAINEDPLAN : When this flag is set to true, only the Unconstrained Plan reporting measures are reported. This flag improves the performance by not reporting the unconstrained plans. By default, this flag is set to false.
3. When you import data to SPARQ, if NeedUnconstrainedPlan is modeled, make sure that BASEPLAN\_CUMULATIVE\_RC and CALC\_STKORDRC\_INDEPENDENTLY are set to true.
7. PLAN\_EDIT\_UNCONSTRAINED\_TRAVERSAL : When this property is set to true, the Plan increase (the plan edit that is done in Material Workbench on the Planned and Firm Supply) follows a smart ICMP mode traversal (upstream of the edited supply plan) to consume the capacity or material. When this flag is set to false, the plan edit increases only the plan and consume capacity or material at the level of edit, if supply or capacity is not available at that level. By default, this flag is set to false.

