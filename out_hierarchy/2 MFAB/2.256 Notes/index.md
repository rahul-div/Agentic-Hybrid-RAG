## 2.256 Notes :

- l Configuration for NUMTHREADS is disabled and must be set to 1.
- l Configurations for PLANPERSISTENCEEXPIRY and DIFFRANGE are not required for ESP (Agile-Workflows) implementation.
8. ENABLE\_RC\_INVENTORY\_REALLOCATION : By default, this will be true but if the inventory reallocation is not required in computing material and capacity shortages, then you can set this property to false for a better performance on the root cause step during the base and incremental planning.

9. ENABLE\_RC\_PLANNABLE\_DEMANDS : By default, when SPARQ is configured with Base Planning mode, the demands which are marked as PLANNABLE after cumulative RCA that is those do not have any root cause are re-planned and the root cause is evaluated using an individual root cause algorithm. This affects the performance of the overall run and does not majorly affect the plan quality, if do not need this feature, you can set this property to "false". This flag is applicable if BASEPLAN\_CUMULATIVE\_RC property is set to true.
10. EXLCUDE\_WIPLOTS\_IN\_DEMANDSWAP : By default, the Demand Swap candidates in the user interface will exclude any Demands that are planned by a WIP and then the WIP is consuming the upstream WIP lot and the constraint is reported at the upstream WIP Lot. This affects the performance. To improve the performance on the Demand Swap candidates, set this property to false.
11. IGNORE\_BAL\_FOR\_HOLIDAY\_CALENDAR : By default, the SPARQ planning algorithm considers the holiday calendar as regular resources with 0 capacity during holidays. If the Build ahead limit is modeled as 0 days, it can cause the constraints to be reported on these dummy resources. For users who would like to ignore the build ahead limit on these resources and report the constraints only on the regular resources. This flag will enable the build ahead on the holiday calendar resources during the rootcause and planning even though the demand build ahead limit is set to 0.
12. MEASURE\_POPULATE\_UPDATE\_TIMEOUT : The time out to process a measure. Unit is Minutes. Default value is 60 minutes.
13. RESPROJSTATICOPTIONSET : To import RESOURCE related data to ACT, ResProjStatic.OptionSet value should be same as the RESPROJSTATICOPTIONSET value in SRE\_NODE\_CONFIG\_PROPS.
14. SKUPROJSTATICOPTIONSET : To import relevant data from SKUPROJSTATIC to ACT, SKUProjStatic.OptionSet value should be same as the SKUPROJSTATICOPTIONSET value in SRE\_ NODE\_CONFIG\_PROPS.
15. ENABLE\_SPARQ\_PLAN\_LEARNING : This property is used for Buffer Learning. When this property is set to true, buffer learning is enabled. Default value is true. When this flag is set to true, during the demand planning, solver caches the zero supply SKUs on a specific date and in the next demand plan for this SKU, solver provides zero supply without requesting the upstream supply chain. Usage of this property improves the performance as it uses the learning to bypass the request for that SKU on or before that date for future demand plans.
16. IGNORE\_LT\_CONSTRAINT\_IN\_RCA : When this flag is set to true, if there is a lead time constraint, the planner will ignore the release fence and will compress the lead time during the root cause planning. The demand will propagate to the upstream of the Lead Time constrained SKU and report the constraint only if there is a valid capacity or supply constraint. The lot size is enabled during the Cumulative RCA. The default value is false. This property will work if LATENESS\_ BASED\_RC is set to false and BASEPLAN\_CUMULATIVE\_RC is set to true.

Limitation when this property is set to true is that the constraints reported are obtained by compressing the lead times during root cause planning which are different from the real planning. Due to this even if we add the capacity and supply, the demand will not be planned full on time if the build late limit is less than the amount of the lead time compressed.

17. WIPSWEEPLEVEL : Specifies the number of levels deep from the SKU that SPARQ solver looks for the WIP on alternate paths before triggering the fresh supply from the upstream supply chain. Values greater than 3 can hinder the performance. The valid values are integers from 1 to 5. The default value is 1. This property is applicable when SKUPlanningParam.UseWIPSw is set to 1.

Let us consider the following supply chain example.

RM1@Plant1 --&gt; SFG2@Plant1 --&gt; SFG1@Plant1 --&gt; FG1@Plant1 --&gt; FG1@RDC --&gt; FG1@DC

RM1@Plant2 --&gt; SFG2@Plant2 --&gt; SFG1@Plant2 --&gt; FG1@Plant2 --&gt; FG1@RDC --&gt; FG1@DC

Here FG1@RDC has alternate sources, so WIP Sweep has to be executed at this level.

When this property is set to 1, Solver considers as shown below:

FG1@Plant1 (WIP ask) --&gt; FG1@Plant2 (WIP ask) --&gt; FG1@Plant1 (makes new) --&gt; FG1@Plant2 (makes new)

When this property is set to 2, Solver considers as shown below:

FG1@Plant1 (WIP ask) --&gt; FG1@Plant2 (WIP ask) --&gt; SFG1@Plant1 (WIP ask) --&gt; SFG1@Plant2 (WIP ask) --&gt; SFG1@Plant1 (makes new) --&gt; SFG1@Plant2 (makes new)

When this property is set to 3, Solver considers as shown below:

FG1@Plant1 (WIP ask) --&gt; FG1@Plant2 (WIP ask) --&gt; SFG1@Plant1 (WIP ask) --&gt; SFG1@Plant2 (WIP ask) --&gt; SFG2@Plant1 (WIP ask) --&gt; SFG2@Plant2 (WIP ask) --&gt; SFG2@Plant1 (makes new) -&gt; SFG2@Plant2 (makes new)

18. DISABLE\_BA\_ACROSS\_SUPPLY\_EFFECTIVITY : When you set this property to true and if there is infinite raw material supply at the upstream level then the planner will restrict the build ahead and does the JIT planning.

For example, RM1 and RM2 are two raw materials, RM1 purchase is effective from January to March and RM2 purchase is effective from April to June, the demand on May will be planned by RM2 and not RM1.

19. USE\_GTT\_IMPORTS\_EXPORTS : The planning invoked by the Define Startup Parameters page takes more time to finish the process, if the PROCESSSKU table statistics are not computed. Set this flag to true , as part of the importer or exporter, the contents of the PROCESSSKU table are copied to a Global Temporary Table. This global temporary table is then used to filter the SKUs for importers or exporters. By default this flag is set to false .
20. DISABLE\_UNPLAN\_FOR\_WIP\_ACTION : Reduced WIPS will not be planned when the WIPS are reduced from the workbench or card. The demand linked with the WIPS will be re-planned and planned when the Whatif operation is triggered from the workbench or card. To enable this feature set this value to true . The default value is false .

21. UNPLAN\_FULL\_OPLAN\_DURING\_INCRPLAN : When this flag is set to false, the application finds the lots to meet the modified WIP size quantity, first demand lots of lower priority demands are considered then excess lots, then the demands impacted by these lots are unplanned. When the flag is set to true, all the lots and the relevant demand lots are unplanned. Default value is false.
22. MINIMIZE\_EARLINESS : Specifies the Minimize Earliness feature which utilizes the alternate production paths to minimize the early production in case of capacity constraints on the primary path on JIT. When you enable this feature, performance can deteriorate by 2 to 5 times as compared to when this feature is turned off. The configuration parameter SKUPlanningParam.StepEarlyDur is set to 1440 (1 day) by default but can be increased to improve the performance at the cost of plan quality for earliness. For better performance, it is recommended to keep MaxEarlyDur value to less than or equal to 43200 (30 days) in CustOrder and FcstOrder tables. Maximum memory usage during the base planning is nearly doubled with the Minimize Earliness feature.
23. PEGGING\_POLICY : Select one of the following values:
4. l FIFO : First In First Out. This policy ensures that the existing supply and supply that arrives first is consumed first. The supplies are considered in the ascending order of the supply dates. The first supply is pegged to the first unpegged demand order (the demands are ordered by ascending scheduled dates).
5. l WIPALTERNATES : This policy tries to mimic the planning behavior. In this policy, the pegging occurs for demands in order of the demand priority. During pegging of each SKU, the demand is pegged to the WIP Plans first then the fresh supply plans. The fresh supply plans are pegged JIT first and then earlier ones are pegged. This way the excess supply from the fresh plans remain unpegged at the start of the horizon while the WIPs are consumed first. This is similar to how the supply is allocated to the demand during planning phase.

Default is WIPALTERNATES.

24. BUCKET\_LENGTH : This is a numeric value that specifies the bucket length for the definition of time-phased parameters for SKUs such as yield and safety stock. For example, if the yield calendar is defined as changing daily, and if the BUCKET\_LENGTH is 7 then yield is updated in the solver every 7 days that is, on Days 1, 8, 15 and so on, based on the calendar value specified on the respective days.
25. MOVEIN\_SUPPLY\_DAYS : This specifies the number of days in the prop\_value to define the maximum number of days from where the supply can be pulled.
26. INCREMENTAL\_SAFETY\_STOCK\_POLICY : This property is used for incremental planning. The values are as displayed as follows:
- a. 1 : Make New : This creates a new supply. SPARQ triggers Make New, when there is a dip in the Safety Stock.
- b. 2 : Move In : SPARQ triggers Move In and if Safety Stock is not satisfied then Make New is

triggered.

- c. 3 : None : Neither Make New nor Move In is triggered.
27. SKIP\_MDAPMEASURE\_IMPORTERS : Specify the MDAP measure importers that must be skipped such as CAPACITYLOSSMEASURE, RESPROJSTATIC, RESPROJSTATICSTORAGE, SKUPROJSTATIC, and PRODSMOOTHINGCAL.
28. SOLVE\_WIP\_INFEASIBILITY : When you enable this property, solver resolves the infeasibility in a supply chain due to non-availability of the supply or the capacity at levels upstream of a SchedRcpts.ExplodeSw as 1 or a VehicleLoad.SourceStatus as 1 . For more details, see Resolve WIP Infeasibility. Default value is 0 (off).

The following are the valid values:

- l 0 : Upstream supply or capacity is not consumed for the WIP planning, WIP only consumes supply and capacity at the level of WIP.
- l 1 : UCALTS - In this mode, resources are made flexible and consumes available supply or capacity first on primary path and then on alternate path before overloading the primary path for WIP planning.
- l 2 : Constrained Planning - supply and capacity are consumed from upstream buffer and resource for the WIP Planning, in case of non-availability of supply or capacity infeasibility is retained at that level.
29. ENABLE\_MOVEIN\_FOR\_ABP : When you enable this functionality (set this value to True), the safety stock defined at a particular level in the supply chain is satisfied by moving in the production, if there are no attributes defined upstream of this level. The default value is False . For more details, see Move IN.
30. NUMTHREADS : Defines the number of threads used to process the Individual Rootcause and Exports parallelly to improve the performance. The default value is 1 .
31. BASE\_SOLVER\_DEEPTREE : This is used to access the Agile Workbenches when the Base Solver is Deep Tree. If this property is set to true, then you cannot perform the incremental scenario planning. The resource loads are directly read from the ResLoadDetail output of the Deep Tree and also the constraints are read from the SKUException or ResException tables instead of being generated by the in-memory solver. The supply method level measures and pegging based measures in the Material Workbench and Resource Workbench cannot be used when this flag is set to true . The Cost and Margin measures in the Demand Supply Workbench does not work accurately. The default value is false .
32. CONSTRAINTS\_DELIMITER : Delimiter to be used to display the list of constraints for a demand in the Demand Details grid of the Demand Supply Workbench. The default value is ~ .
33. SAFETYSTOCKORDER\_SUPPORT : When you set this property to false , the profile based safety stock order is generated and replenished. If it is set to true , stockorder and stockorder status are considered during the planning.

34. LOG\_FOR\_DEMANDS : This property is used to print higher levels of the log in the RMI Node log. This can be set as a list of Demand IDs separated by ~, for which the log has to be printed at the level defined by the DEBUGLEVEL property.

Demand ID for customer order is of the format &lt;ORDERID&gt;-&lt;ITEM&gt;-at-&lt;LOCATION&gt;&lt;SHIPDATE in mm/dd/yyyy&gt; and Demand ID for Forecast is &lt;ITEM&gt;-at-&lt;LOCATION&gt;&lt;SEQNUM&gt; . If this is not defined then in a customer dataset, all the demand planning trace logs are printed at the level defined by the DEBUGLEVEL property, which may not be readable as it can create multiple logs. The default value is ' '.

35. ROOTCAUSE\_PLAN\_PRECISION : The precision used during the Rootcause Planning to improve the performance of rootcause runs. The default value is 0.0001 .
36. CHECK\_FULL\_OPLAN\_RESIZE : This property is used during the WIP Resizeless incremental planning workflow. In some cases, due to precision, the last lot of the supply plan cannot be unplanned as it violates the lotsize by a very small quantity. In such cases it must force unplanned to get the perfect WIP resizeless behavior. This has some performance impact and is used with a quality versus performance cost-benefit analysis. The default value is false .
37. WIP\_RESIZE\_MAX\_TRIES : This property is used during the WIP Resizeless incremental planning workflow to define the number of passes of the unplan algorithm to be executed. There are some cases where due to precision, the WIP is not completely resized in one pass of the unplan algorithm and hence this number of retries need to be set to clean the WIP completely. This has some performance impact and is used with a quality versus performance cost-benefit analysis. The default value is 1 .
38. PUSHPLANNING\_EXCESS\_RESOLVER : When you set this property to True , the parameter allows the excess supply of a non-storable SKU to be produced into another SKU which is storable through a manufacturing process or shipped to a downstream location in the supply chain through a distribution process based on the pre-defined PushPriority modeled in ProductionMethod and Sourcing tables. The default value is False . For more details, see Push Planning EOHAE Resolver.

