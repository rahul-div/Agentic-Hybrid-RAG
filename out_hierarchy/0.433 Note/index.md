## 0.433 Note :

- o When this option is unselected, the Scenario drop-down option will be disabled and the scenario is considered as Live by default.

When selected, running this process populates the ProcessSKU table based on search and connected SKUs and loads the Supply data from the database to the in-memory engine.

- l Recovery Mode : This is used when the last run is stopped unexpectedly, or if the in-memory engine is crashed. To recover the engine to the status just before the crash, select this option and run the process. The option triggers the Load Scenario workflow to roll back the scenarios to the last stable state. However, if the option is not selected, only the scenario tree is recreated. By

default, this option is unselected.

- l Smart ICMP Mode : When you enable this check box, SPARQ smart unconstrained planning will be enabled. In this mode, the planning is done by considering that there is an infinite capacity and material available and plans in the smart unconstrained mode. The incremental planning for demands also follows the ICMP algorithm.
- l Start Date : In this field, you can specify the date that marks the beginning period for the data to be displayed in Agile Workbench. Perform one of the following:
- o Select the first option. Click the calendar icon to select a date or enter the date.
- o Select the second option. Enter a date and specify an offset of either plus or minus some duration (for example, Last Monday Plus 7D). Select Plus or Minus from the drop-down list and enter a duration in the Days field.
- l Duration (Days) : The incremental planning algorithm processes data starting from Start Date for a time period specified in this field.
- l Search :The data returned by the SKU-based search selected in this field, is the data that is loaded into the ProcessSKU table when the Define Startup Parameters process is run.
- l Scenario : This enables you to select a scenario (Live or existing and loaded SCPO scenarios) for which the plan must be run for a node. Based on the option selected, when the Define Startup Parameter process is run, the data is imported from the base scenario or from the SIM tables for the selected scenario.

SPARQ does not load a SCPO scenario that is created as a child scenario of another SCPO scenario. To load this, after the child SCPO scenario is created, it is recommended to update the Base\_simulation\_name of the child scenario to Live from Parent SCPO Scenario in Simulation\_ catalog table and after that the child scenario can be used in DSP.

- l AgileWorkbench Node Config : Select the required node configuration that should be used to run AgileWorkbenchRMI process. All the node configurations are displayed in the drop-down list for a particular service. This field is applicable when you enable Instance Enabled check box. Ensure that node is configured for a node pool.

For example, if you select Test in AgileWorkbench Node Config field, a node pool which has Test as node configuration is used to run the process.

- l Meet Early Durations (Days) : Enter a time period in days in the Duration field. This value specifies a limit on how early than the forecast order or customer order need date can the incremental planning algorithm meet the order. This specifies that if a supply cannot be produced just-in-time, whether the supply can be provided early, limited by the value defined in the Duration field. If the Override option is selected, the incremental planning process overrides the CustOrder:MaxEarlyDur and FcstOrder:MaxEarlyDur values with the values specified in the Duration fields. If the Override option is not selected, the incremental planning process uses the Duration field values when any of the following values are not defined in the database:

- o FcstOrder:MaxEarlyDur
- o CustOrder:MaxEarlyDur and CustOrderHeader:MaxEarlyDur
- l Meet Late Durations (Days) : Enter a time period in days in the Duration field. This value specifies a limit on how late than the demand order need date can the incremental planning algorithm meet the order. This value is used only if supply cannot be produced on time and cannot be produced early also. If the Override option is selected, the incremental planning process overrides the CustOrder:MaxLateDur and FcstOrder:MaxLateDur values with the values specified in the Duration fields. If the Override option is not selected, the incremental planning process uses the Duration field values when any of the following values are not defined in the database:
- o FcstOrder:MaxLateDur
- o CustOrder:MaxLateDur and CustOrderHeader:MaxLateDur
- l Resource Constraint Override : Define this option for making capacity flexible based on the type of resources (Manufacturing, Transportation, Inhandling, and Outhandling). To enable this behavior, each resource type has a drop-down list with values, Hard and Off . If the value is set to Off , it is unconstrained irrespective of value in the database. If the value is set to Hard , the database value is considered. This property is considered for all resources of the same type. For example, if Manufacturing type resources are set to Off , then the resources of the same type are unconstrained.
- l Base Exports : You can use this field to specify if the incremental planning data must be exported to the input and output tables of the database. If the option is not selected, the incremental plan output is not exported to the database. If the option is selected, the input changes caused by the resolution levers such as Add Capacity, Add Purchase Order, and so on are exported to the corresponding input tables in the database and the output of the incremental plan is exported to the plan output tables such as CustOrderStatus, FctOrderStatus, PlanOrder, IndDmdLink, OrderLink, and so on.
- l Plan Mode: This option has the following setting.
- o Incremental Planning : The base plan generated by a different solver is restored. The planned demands are pegged. Root causes for the exceptions in the base plan are identified.
- o Base Plan : In this mode, the base plan is generated by the SPARQ.

Note : When the Plan Mode is Base Plan , the Base Exports checkbox should be enabled by default.

