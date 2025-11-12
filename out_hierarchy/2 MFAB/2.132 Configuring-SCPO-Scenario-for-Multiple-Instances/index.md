## 2.132 Configuring SCPO Scenario for Multiple Instances

1. Perform the following steps for Process setup:
- a. Create at least two node pools (one for the MDAP RMI and other for Agile RMI nodes).
- b. Assign the Demand Supply MDAP RMI service to MDAP RMI node pool. The number of nodes must be 1. Append '-DBOCache=server' to the node java options.
- c. Assign the Agile Workbench RMI service to Agile RMI node pool. The number of nodes must be equal to the product of number of instances and SCPO scenarios + 1 for Live. You can define multiple node pools and spread the nodes across multiple node pools. Append '-DBOCache=server' to the node java options.
- d. Assign Define Startup Parameter and Scenario services to the basic node pool.
- e. Run the script to create SRE\_JOB and SRE\_ACTION\_GROUP\_SET records for each Agile Workbench RMI node.
- f. Create a COMMIT node pool with basic node java options. The number of nodes should be twice the number of concurrent publishes.
- g. Assign ESP.ACTCommit and Demand.WorksheetCommit to the node pool.
- h. Create a SCENARIO node pool with basic node java options. The number of nodes should be equal to the number of concurrent publishes.
- i. Assign Scenario to the node pool.
2. The following steps are for SCPO scenario creation:
- a. Ensure the System Properties &gt; SCPO Suite &gt; ESP &gt; LoadSimCalTables option is selected. If not, then select and restart the AppServer.
- b. Open the Scenario Manager page.
- c. Add SCPO scenario with base scenario as Live and with selected search.
- d. Select ESP product and select all the optional tables to be loaded.
- e. Load the scenario, so that all data for the search is copied to the SIM\_ tables.
- f. Modify the required parameters or data on the SCPO scenario and run the Base Solver Process Chain.
- g. If required, repeat the steps for multiple SCPO Scenarios.
3. Define Startup Parameters Optionset for the MDAP RMI:

- a. Ensure the name of this optionset that is provided in System Properties &gt; SCPO Suite &gt; Common Properties .
- b. The demand configuration has the actual DFU search required for D360.
- c. The supply configuration has a SKU based search which will not return any SKUs.
- d. Ensure the Instance Enabled checkbox is unselected.
- e. Ensure the Live option is selected under the scenario drop-down list.
4. Define Startup Parameters Optionset for Agile RMI (one optionset for Live and one per Instance and SCPO scenario combination)
- a. Ensure the demand configuration has the DFU based search which does not return any DFUs.
- b. Use the Incremental Search option.
- c. Ensure the supply configuration has a SKU based search which returns SKUs for Live or SCPO scenario and instance combination.
- d. Ensure the Instance Enabled check box is selected.
- e. Ensure the scenario selected as Live for the Live optionset and SCPO Scenario for the SCPO Scenario optionset.
5. Ensure the hierarchy and attribute definitions in all optionsets are same.
6. The following are initialization steps:
- a. Ensure the TimeHorizon table is populated with data encompassing all the optionsets plan horizon.
- b. Run the Define Startup Parameter (DSP) process defined for the MDAP RMI, without selecting instance on the top instance drop-down list.
- c. Start the MDAP RMI node pool and wait for the node to initialize with data. Zero records should be imported for SKU.
- d. Start Agile RMI Node pools.
- e. Select the first instance from the instance drop-down list.
- f. Run DSP optionset for Live + Instance combination and wait for the process to startup on one of the Agile RMI Node. SKU count imported should match the SKU count defined in the search for Live + Instance optionset.
- g. Verify that the Demand Worksheet displays the DFU Search defined in the MDAP RMI optionset.
- h. Verify that Agile Workbenches displays the data for Live for that instance.
- i. Repeat the process for the other optionsets. For example, Live + Other instances and all SCPO Scenario + Instance Optionsets.

- j. Verify that the Demand Worksheet displays the DFU Search defined in the MDAP RMI optionset.
- k. Verify that Agile Workbenches displays the data for Live + Instance when Live is selected on the Scenario window.
- l. Verify that Agile Workbenches displays the data for SCPO Scenario + Instance when SCPO Scenario is selected on the Scenario popup.

