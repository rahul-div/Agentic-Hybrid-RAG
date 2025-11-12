## 2.680 Run the Define Startup Parameter process

You can use the Define Startup Parameters process page to set the options to optimize the master plan using the SPARQ solver.

You can set the options using one of the following two modes:

1. Integrated Demand Supply Mode : In this mode, when you run the process, Demand data is loaded to DFUMDAPNODEMAP and Supply data is loaded to ProcessSKU. When you restart the MDAP RMI node pool, the data in DFUMDAPNODEMAP, ProcessSKU, is loaded to in-memory. This mode is enabled by 'Instance Enabled' check box turned off in Supply tab of the page.
2. Standalone Supply Planning Mode : In this mode, when you run the process, the Supply data is Imported and planned in an empty Agile Workbench RMI node. This mode is enabled by 'Instance Enabled' check box turned on in Supply tab of the page.

For the properties that control the incremental planning behavior of Agile-Workflows in Enterprise Supply Planning, see Define Startup Parameters.

