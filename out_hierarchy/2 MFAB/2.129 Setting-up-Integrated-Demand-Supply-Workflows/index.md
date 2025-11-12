## 2.129 Setting up Integrated Demand Supply Workflows

1. Perform the following steps for Process Setup:
- a. Create a node pool for MDAP RMI.
- b. Assign the Demand Supply MDAP RMI service to a MDAP RMI node pool. The number of nodes should be 1. Append '-DBOCache=server' to the node java options.
- c. Assign Define Startup Parameter service to the Basic Node Pool.
- d. Assign Generate Time Horizon service to the Basic Node Pool.
- e. Create a COMMIT node pool with basic node java options. The number of nodes should be twice the number of concurrent publishes.
- f. Assign ESP.ACTCommit and Demand.WorksheetCommit to the node pool.
- g. Create a SCENARIO node pool with basic node java options. The number of nodes should

be equal to the number of concurrent publishes.

- h. Assign Scenario to the node pool.
2. Define Startup Parameters optionset for MDAP RMI:
- a. Name of this Option Set should be provided in System Properties -&gt; SCPO Suite -&gt; Common Properties .
- b. Demand Configuration should have the actual DFU search required for D360.
- c. Supply Configuration should have a SKU based search for ESP Plan.
- d. Instance Enabled check box should be unselected.
- e. Scenario selected should be Live .
3. The following are the initialization steps:
- a. Ensure that TIMEHORIZON table is populated with data encompassing plan horizon defined in the optionset.
- b. This should populate the ProcessSKU table with search-based SKUs and SKUs connected to the search SKUs by SKU.MPBATCHNUM.
- c. The ProcessID in ProcessSKU should be same as the JOB\_ID from WWFMGR.SRE\_JOB table for the ScpoWeb.MdapRMI service.
- d. Start MDAP RMI Node Pool and wait for the node to get initialized with data. Search related records will be imported and planned on RMI Node Pool Startup.
- e. Verify that the Demand Worksheet displays the DFU search defined in MDAP RMI optionset.
- f. Verify that Agile Workbenches do not have any data.

