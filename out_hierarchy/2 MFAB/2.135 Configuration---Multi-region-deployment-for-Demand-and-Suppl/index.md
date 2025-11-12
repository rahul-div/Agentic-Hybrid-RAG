## 2.135 Configuration - Multi region deployment for Demand and Supply

1. Perform the following steps for Process setup:
- a. Create at least three node pools (one for the MDAP RMI, one for Demand optional MDAP RMI node and other one for Agile RMI nodes).
- b. Assign the Demand-Supply MDAP RMI service to MDAP RMI node pool. The number of nodes must be 1. Append '-DBOCache=server' to the node java options.
- c. Assign the Agile Workbench RMI service to Agile RMI node pool. The number of nodes must be equal to the number of instances required. You can also define multiple node pools and spread the nodes across multiple node pools. Append '-DBOCache=server' to the node java options.
- d. Assign the Demand optional MDAP RMI service to Demand optional MDAP RMI node pools. The number of nodes must be 1.
- e. Assign the Define Startup Parameter service to the basic node pool.
- f. Run the script to create SRE\_JOB and SRE\_ACTION\_GROUP\_SET records for each Agile Workbench RMI node.
- g. Run the continuous job script to create SRE\_JOB and SRE\_ACTION\_GROUP\_SET records for each Demand optional MDAP RMI Node.

- h. The InstanceMap table must have the records for the instances needed.
- i. Create a COMMIT node pool with basic node java options. The number of nodes should be twice the number of concurrent publishes.
- j. Assign ESP.ACTCommit and Demand.WorksheetCommit to the node pool.
- k. Create a SCENARIO node pool with basic node java options. The number of nodes should be equal to the number of concurrent publishes.
- l. Assign Scenario to the node pool.
2. Define Startup Parameters Optionset for MDAP RMI.
- a. Ensure the name of this Optionset is provided in System Properties &gt; SCPO Suite &gt; Common Properties .
- b. Ensure the demand configuration has the DFU based search that does not return any DFUs.
- c. Ensure the supply configuration has a SKU based search that does not return any SKUs.
- d. Ensure the Incremental Load Search option is selected.
- e. Ensure the Instance Enabled check box is deselected.
- f. Ensure the Optional Node Enabled check box is deselected.
- g. Ensure the Live option is selected in the Scenario drop-down list.
3. Define Startup Parameters Optionset for Demand Optional MDAP RMI.
- a. Ensure the demand configuration has the DFU based search that returns actual DFUs.
- b. Ensure the supply configuration has a SKU based search that does not return SKUs or disable Configure supply.
- c. Ensure the Optional Node Enabled check box is selected.
- d. Ensure the Full Load Search option is selected.
4. Define Startup Parameters Optionset for ACT RMI. (one optionset is required for each instance).
- a. Ensure the demand configuration has a DFU based search that does not return any DFUs.
- b. Ensure the supply configuration has a SKU based search that returns SKUs for that instance.
- c. Ensure the Instance Enabled check box is selected.
- d. Ensure the Live option is selected in the Scenario drop-down list.
5. Ensure the hierarchy and attribute definitions in all the optionsets are same.
6. The following are initialization steps:
- a. Ensure the TimeHorizon table is populated with data encompassing all the optionsets plan horizon.
- b. Start the basic node pool where Define Startup Parameter job is assigned to that node pool.

- c. Create three RMI option sets as mentioned in the above Define Startup Process.
- d. Start the Optional Node RMI, that is, Demand.OptionalMdapRMI where configured.
- e. Run the Define Startup Parameter optionset using Demand Optional MDAP RMI Node optionset to load the demand data in the optional node.
- f. Run the Define Startup Parameter optionset using default RMI (mandatory node) that is, SCPOWeb.MdapRMI option set.
- g. Restart the application server.
- h. Start the mandatory node RMI and Agile RMI (do not restart the demand optional node MDAP RMI as the data is processed using current job ID).
- i. Run the Define Startup Parameter optionset using Agile RMI option set to load the supply data in a different node.
- j. Now you can access the demand worksheet and demand-supply workbench.
- k. If the default RMI node is down, then Demand worksheet and Demand-Supply workbench does not load.
- l. If either of the two optional nodes that is, Demand or Agile RMI is down, corresponding Worksheet or Workbench data will not be displayed.

Note : The hierarchy and measure subset selected for the default optionset should be used for demand.

