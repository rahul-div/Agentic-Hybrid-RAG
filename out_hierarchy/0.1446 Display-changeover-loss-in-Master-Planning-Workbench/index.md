## 0.1446 Display changeover loss in Master Planning Workbench

When you run the OPC process, the follow on master plan run is constrained by the production changeover loss. Therefore, resource loading occurs accordingly. However, there is no way in Master Planning Workbench to view the changeover loss on a specific resource. As a result, you may assume that the resource is underutilized. Therefore, it is required to display the changeover loss on the critical resource in Master Planning Workbench.

The following is the process to display the changeover loss in Master Planning Workbench:

1. Run the OPC process.
2. Run the Publish OPC process in publish mode. The changeover records in the ResLoadDetail table are inserted.
3. l SKU (SKU:Item and SKU:Loc) is taken from ProductionFamilySKULoad. It is the first SKU loaded for that particular family on a specific day.
4. l Res takes the resource from ProductionFamilyLoad:Res.
5. l ProductionFamilySKULoad:SupplyType has value of 17 (changeover loss), which differentiates this record as a changeover record.
6. l ProductionMethod is taken from ProductionFamilySKULoad:ProductionMethod.
7. l StepNum is taken from ProductionFamilySKULoad:StepNum. It is new production step num of critical resource.
8. l WhenLoaded is taken from ProductionFamilySKULoad: StartDate on which respective changeovers are occurring.
9. l LoadQty is taken from ProductionFamilyLoad: ChangeOverLoad
10. l ProcessID is 0.
11. l Source is blank (' ')
12. l ExpDate, NeedDate, SchedDate, StartDate, and DmdNeedDate are 1/1/1970.
13. l ResLoadDetail:DmdOrderSeqNum and ResLoadDetail:DmdOrderType are -1 (default value).
14. l SupplySeqNum is taken from ProductionFamilyLoad.

- l The remaining columns in the ResLoadDetail table are default values.
3. Run the second run of the Calculate Master Plan process. In this run, master plan can not delete the ResLoadDetail records for the changeover records depending upon the supply type.

You can then view the changeover loss on a specific resource on a specific day in Master Planning Workbench.

In case of parallel dependent resources to critical resource, publish process in publish mode will insert the changeover loss records for critical resources as well as parallel dependent resources in ResLoadDetail table. You can view the changeover loss (time loss due to changeover on critical resource) for pack resources. For this you must publish the changeover loss or time loss for the pack resources for follow on master plan run.

