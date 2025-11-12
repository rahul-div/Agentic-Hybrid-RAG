## 2.130 Configuring Multi Instance on Live

1. Perform the following steps for Process Setup:
- a. Create at least two node pools (one for MDAP RMI and other for one or more Agile RMI nodes).
- b. Assign Demand Supply MDAP RMI service to MDAP RMI node pool. The number of nodes must be 1. Append '-DBOCache=server' to the node java options.
- c. Assign Agile Workbench RMI service to Agile RMI node pool. The number of nodes must be equal to the number of instances required. You can also define multiple node pools and spread the nodes across multiple node pools. Append '-DBOCache=server' to the node java options.
- d. Assign the Define Startup Parameter service to the basic node pool.
- e. Run the script to create SRE\_JOB and SRE\_ACTION\_GROUP\_SET records for each Agile Workbench RMI node.

- f. The InstanceMap table must have the records for the instances needed.
- g. Create a COMMIT node pool with basic node java options. The number of nodes should be twice the number of concurrent publishes.
- h. Assign ESP.ACTCommit and Demand.WorksheetCommit to the node pool.
- i. Create a SCENARIO node pool with basic node java options. The number of nodes should be equal to the number of concurrent publishes.
- j. Assign Scenario to the node pool.
2. Define Startup Parameters Optionset for MDAP RMI:
- a. Ensure the name of this Optionset is provided in System Properties &gt; SCPO Suite &gt; Common Properties .
- b. Ensure the demand configuration has the actual DFU search required for D360.
- c. Ensure the supply configuration has a SKU based search which does not return any SKUs.
- d. Ensure the Instance Enabled check box is unselected.
- e. Ensure the Live option is selected under the scenario drop-down list.
3. Define Startup Parameters Optionset for Agile RMI. One optionset is required for each instance.
- a. Ensure the demand configuration has the DFU based search which does not return any DFUs.
- b. Use the Incremental Search option.
- c. Ensure the supply configuration has a SKU based search which returns SKUs for that instance.
- d. Ensure the Instance Enabled check box is selected
- e. Ensure the Live option is selected under the scenario drop-down list.
4. Ensure hierarchy and attribute definitions in all optionsets are same.
5. Perform the following initialization steps:
- a. Ensure the TimeHorizon table is populated with data encompassing all the optionsets' plan horizon.
- b. Run Define Startup Parameter (DSP) defined for MDAP RMI without selecting the instance in the instance drop-down list.
- c. Start MDAP RMI node pool and wait for the node to get initialized with data. Zero records should be imported for SKU.
- d. Start Agile RMI Node pool/s.
- e. Select the first instance that needs to be started from the instance drop-down list.

- f. Run the DSP optionset for the selected instance and wait for the process to startup on one of the Agile RMI nodes. SKU count imported must match the SKU count for the selected instance search.
- g. Verify that the Demand Worksheet displays the DFU search defined in MDAP RMI optionset.
- h. Verify that Agile Workbenches displays the data for the selected instance.
- i. Repeat the process for other instances.

