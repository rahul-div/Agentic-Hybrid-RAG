## 0.435 Use cases

The following are the use cases for Define Startup Parameters configurations.

1. Enable the Demand Supply Integrated workflows.

You need to configure one OptionSet as following and the name must be defined in System Properties &gt; SCPO Suite (Application) &gt; Common Properties (Properties for) section.

- a. DFU Search : Actual DFU Search, Full Search
- b. SKU Search : Actual SKU search
- c. Instance Enabled : Unselected
- d. Scenario : Live
2. Enable multiple instances.
- a. OptionSet that is used for Demand-Supply MDAP RMI.
- i. DFU Search : Actual DFU Search, Full Search
- ii. SKU Search : Null SKU Search (Search returns 0 SKUs)
- iii. Instance Enabled
- iv. Scenario : Live
- b. OptionSet/s that is used for the AgileWorkbenchRMI
- i. DFU Search : Null DFU Search (Search returns 0 DFUs), Incremental Search
- ii. SKU Search : Actual SKU Search for the Instance. Multiple OptionSets can be defined for different instances with different searches
- iii. Instance Enabled
15. : Selected
- iv. Scenario : Live
3. Enable multiple instances with SCPO scenarios.

Note : To load SIM\_CALPATTERN and SIM\_CALATTRIBUTE, before loading the SCPO scenarios, the option System Properties &gt; SCPO Suite &gt; ESP &gt; LoadSimCalTables must be enabled.

- : Unselected

- a. OptionSet that is used for Demand-Supply MDAP RMI
- i. DFU Search : Actual DFU Search, Full Search
- ii. SKU Search : Null SKU Search (Search returns 0 SKUs)
- iii. Instance Enabled : Unselected
- iv. Scenario : Live
- b. OptionSet/s that is used for the AgileWorkbenchRMI Live
- i. DFU Search : Null DFU Search (Search returns 0 DFUs), Incremental Search
- ii. SKU Search : Actual SKU Search for the Instance. Multiple OptionSets can be defined for different instances with different searches
- iii. Instance Enabled : Selected
- iv. Scenario : Live
- c. OptionSet/s that is used for the AgileWorkbenchRMI SCPO scenarios
- i. DFU Search : Null DFU Search (Search will return 0 DFUs), Incremental Search
- ii. SKU Search : Actual SKU Search for the Instance. Multiple OptionSets can be defined for different instances with different searches
- iii. Instance Enabled : Selected
- iv. Scenario : SCPO Scenarios. Multiple OptionSets can be defined for different SCPO Scenarios.

Note : Step 3 is applicable only when SCPO Scenarios are there without instances. The search between step 1 and step 2 or 3 cannot be overlapping. If overlapped, the data is duplicated in the Dashboard and Workbenches.

