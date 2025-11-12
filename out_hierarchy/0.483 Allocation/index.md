## 0.483 Allocation

Properties that controls the behavior of Dynamic Allocation in Fulfillment.

| Property                | Description                                                                                                                                                                                                                                                                                  | Restart Platform Server   |
|-------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------|
| AllocSetAttributesLimit | This property controls the number of user attributes to be displayed in the User Attributes option in Configuration Panel of Allocation Workbench - Manual configuration. Default value: 10. You can set the value between 1 and 10. If you set it to 0, User Attributes option is disabled. |                           |
| MaxAllocAssignLimit     | This property controls the maximum number of supplies that can be configured by users (other than the Admin user) to create allocation sets on the Allocation Workbench - Manual configuration.                                                                                              |                           |

<!-- image -->

| Property                   | Description                                                                                                                                                                                                                                                | Restart Platform Server   |
|----------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------|
| MaxAllocCalcRMILimit       | This property controls the maximum number of allocation sets that can be selected to run the Calculate Allocations button in the Allocation panel on the Allocation Workbench - Review.                                                                    |                           |
| MaxAllocHierarchyNodeLimit | This property controls the number of nodes to be displayed in the Hierarchy panel. Default value: 10000.                                                                                                                                                   |                           |
| MaxAllocSetGridLimit       | This property controls the number of allocation sets to be displayed in the Allocations panel. Default value: 500.                                                                                                                                         |                           |
| MaxAllocSupplyGridLimit    | This property controls the number of supplies to be displayed in the Available Supplies panel. Default value: 5000.                                                                                                                                        |                           |
| MaxPivotColLimit           | This property controls the maximum number of results columns that can be displayed in the Allocation Details panel on the Allocation Workbench - Review. You can select the results columns from the Results properties dialog box.                        |                           |
| MaxSupplyGridColLimit      | This property controls the maximum number of columns that can be displayed in the Available Supplies grid on the Allocation Workbench - Manual configuration. You can select the columns from the Allocation Manual - Configuration properties dialog box. |                           |

| Property                    | Description                                                                                                                                                 | Restart Platform Server   |
|-----------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------|
| OralCommitInterval          | This property controls the number of records that a publisher thread writes before committing changes to the database.                                      |                           |
| PageSizeDefaultValue        | This property controls the number of records to be displayed on the Allocation Workbench. Valid values: 25, 50, 100, 250.                                   |                           |
| PivotLoadMode               | This property controls how the application loads MDAP using the three options: - AppServer, Lockable SRE Nod, Sharable SRE Node. Defalut option: AppServer. |                           |
| UseLowLevelDataSwDefaultVal | This property controls the default value of UseLowLevelDataSw of the Allocation Profile. Default value: 1. Valid values: 0 , 1.                             |                           |

