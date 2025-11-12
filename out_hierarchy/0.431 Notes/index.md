## 0.431 Notes :

- l The Start Date and Duration (horizon) defined on the Define Startup parameters process page should be within the TimeHorizon table data range Otherwise, Demand Worksheet will not display the data.
- l The process is applicable only for Demand Worksheet in always-on mode.
- l Configure Demand : Select the check box to load demand related data to the DFUMDAPNODEMAP table.
- l Optional Node Enabled : This option enables you to select different RMI (Demand Optional Mdap RMI Node) for Demand data that allows the Demand planners to run Demand Optional RMI and perform other activities like Start RMI or Refresh Demand data, without any Supply workflow being impacted. Demand-Supply workbench operation can be executed individually without impacting Demand data.

Select the check box to load Demand data with Demand Optional Mdap RMI Node.

- l Search : Select the appropriate Search from the drop-down list you want to load in-memory in Demand Worksheet. On selecting the appropriate search from the drop-down list, you can either:
- o Select Incremental Search to load DFU related data based on the search incrementally. For example,
- n there are already existing DFUs and you add new DFUs. Use this search to load the data related only to newly added DFUs.
- n if some DFUs are obsolete or deleted, use this search to load the data related only to those specific DFUs.
- o Select Full Search to load the complete list of DFU related data based on the selected search.
- l History Duration (Days) : Enter a time period in days in the History Duration field. This value specifies for how many days the DFU related data should be loaded before the demand post date.
- l Forecast Duration (Days) : Enter a time period in days in the Forecast Duration field. This value specifies for how many days the DFU related data should be loaded after the demand post date.

Note : The number of days to be specified in the History or Forecast Duration field should be between 10 to 3650 days.

- l Define Hierarchy and Lowest Level for Each Dimension : Define Hierarchy and Lowest Level for Each Dimension: In each dimension, select the appropriate level from the Lowest Level dropdown list and select one or many valid hierarchies for each dimension from the Hierarchy list. The hierarchy list is loaded based on the selected Lowest Level. The hierarchies and the levels for each

dimension are defined in the Hierarchy Manager page.

In Always on set up, multiple hierarchies can also be selected for Time dimension based on the Lowest level, which is common for each hierarchy. Once the hierarchies are selected for each dimension, run the process and restart the platform server and then hierarchies are displayed in the Demand Worksheet properties for the related dimensions.

- l Define Attributes : Select one or many appropriate attributes to be available in Demand Worksheet. Only the selected attributes are displayed in Demand Worksheet.
- o Demand Unit : Select attribute(s) that are displayed from the DmdUnit table.
- o Demand Group : Select attribute(s) that are displayed from the DmdGroup table.
- o Location : Select attribute(s) that are displayed from the Loc table.
- o DFU Attributes : Select attribute(s) that are displayed from the DFU table.
- o DFUView Attributes : Select attribute(s) that are displayed from the DFUView table.

