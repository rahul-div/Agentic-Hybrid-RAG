## 2.131 Configuring SCPO Scenario for Single Instance

1. Perform the following steps for Process setup:
- a. Create at least two node pools (one for MDAP RMI and other for one or more Agile RMI nodes).
- b. Assign Demand Supply MDAP RMI service to MDAP RMI node pool. The number of nodes must be 1. Append '-DBOCache=server' to the node java options.
- c. Assign the Agile Workbench RMI service to Agile RMI node pool. The number of nodes must be equal to the number of SCPO scenarios required + 1 for Live. You can also define multiple node pools and spread the nodes across multiple node pools. Append '-DBOCache=server' to the node java options.
- d. Assign the Define Startup Parameter and Scenario services to the basic node pool.
- e. Run the script to create SRE\_JOB and SRE\_ACTION\_GROUP\_SET records for each Agile Workbench RMI node.
- f. Create a COMMIT node pool with basic node java options. The number of nodes should be twice the number of concurrent publishes.
- g. Assign ESP.ACTCommit and Demand.WorksheetCommit to the node pool.
- h. Create a SCENARIO node pool with basic node java options. The number of nodes should be equal to the number of concurrent publishes.
- i. Assign Scenario to the node pool.
2. The following steps are for SCPO scenario creation:
- a. Ensure that System Properties &gt; SCPO Suite &gt; ESP &gt; LoadSimCalTables option is enabled. If not, enable and restart AppServer.
- b. Open the Scenario Manager page.
- c. Add SCPO scenario with base scenario as Live and with selected search.
- d. Select ESP product and select all the optional tables to be loaded.
- e. Load the scenario, so that all data for the search is copied to the SIM\_ tables.

- f. Modify the required parameters or data on the SCPO scenario and run the base solver process chain.
- g. If required, repeat the steps for multiple SCPO scenarios.
3. Define Startup Parameters Optionset for MDAP RMI:
- a. Ensure the name of this optionset is provided in System Properties &gt; SCPO Suite &gt; Common Properties .
- b. Ensure the demand configuration has the actual DFU search required for D360.
- c. The supply configuration should have a SKU based search for ESP Plan.
- d. Ensure the Instance Enabled checkbox is unselected.
4. Define Startup Parameters Optionset for Agile RMI (one optionset needed for each SCPO scenario):
- a. Ensure the demand configuration has the DFU based search which does not return any DFUs.
- b. Use the Incremental Search option.
- c. Ensure the supply configuration has a SKU based search which returns SKUs for SCPO Scenario.
- d. Ensure the Instance Enabled checkbox is selected
- e. Ensure the scenario selected as the SCPO Scenario for the SCPO scenario optionset.
5. Ensure the hierarchy and attribute definitions in all optionsets are same.
6. Perform the following initialization steps:
- a. Ensure the TimeHorizon table is populated with data encompassing all the optionsets plan horizon.
- b. Run Define Startup Parameter (DSP) defined for MDAP RMI without selecting the instance in the instance drop-down list.
- c. Start MDAP RMI node pool and wait for the node to get initialized with data for Live. SKU count imported must match the SKU count defined in the search for the MDAP RMI optionset.
- d. Verify that the Demand Worksheet displays the DFU search defined in the MDAP RMI optionset.
- e. Verify that Agile Workbenches displays the data for Live.
- f. Start Agile RMI Node pools.
- g. Run DSP optionset for SCPO Scenarios and wait for the process to startup on one of the Agile RMI Node. SKU count imported should match the SKU count defined in the search for SCPO Scenario optionset.
- h. Repeat the process for the other SCPO Scenario Optionsets.

- i. Verify that the Demand Worksheet displays the DFU Search defined in the MDAP RMI optionset.
- j. Verify that Agile Workbenches displays the data for Live and SCPO scenario, when selected from the scenario window.

