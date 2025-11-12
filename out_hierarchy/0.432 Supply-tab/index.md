## 0.432 Supply tab

The following properties control the incremental planning behavior of SPARQ Simulator in Enterprise Supply Planning.

Note : The Start Date and Duration (horizon) defined on the Define Start up parameters page must be within the range of the data in the TimeHorizon table. Otherwise, Agile workbenches will not display the data.

- l Configure Supply : Select the check box to load supply related data to the ProcessSKU table, when the Define Startup Parameters process is run.
- l Instance Enabled : Select the check box to indicate how the Supply data is loaded from the database to the in-memory engine.

If left unselected, running this process populates only the ProcessSKU table based on the search and connected SKUs. The actual data load to the in-memory engine happens when the node pool is restarted.

