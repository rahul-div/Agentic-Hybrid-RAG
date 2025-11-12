## 0.428 Define Startup Parameters

The Define Startup Parameters process allows you to load the data to in-memory. When you run the process, Demand data is loaded to DFUMDAPNODEMAP and Supply data is loaded to ProcessSKU. When you restart the platform server, the data in DFUMDAPNODEMAP and ProcessSKUis loaded to inmemory.

You can use the page to specify the following:

- l The startup parameters, for a specific option set, that affects the incremental planning behavior of Demand (Demand 360) and Enterprise Supply Planning (SPARQ Simulator and Agile Workbench). The parameters specific to the option set that is specified as the StartupParametersOptionSet field value in System Properties &gt; SCPO Suite (Application) &gt; Common Properties (Properties for) is considered as the startup parameter.
- l If you select both, the Configure Demand check box in the Demand tab and the Configure Supply check box in the Supply tab, then the Demand and Supply related data is loaded in the DFUMDAPNODEMAP and ProcessSKU tables.
- o If you select only the Configure Demand check box, then only Demand related data is loaded to the DFUMDAPNODEMAP table; the ProcessSKU table values are unchanged.
- o If you select only the Configure Supply check box, then only Supply related data is loaded to the ProcessSKU table; the DFUMDAPNODEMAP table values are unchanged.

IMPORTANT : You cannot edit the DFUMDAPNODEMAP and ProcessSKU tables using the Flexible Editor, as they system tables. The Define Startup Parameters process should update the tables. You should not manually update the tables

The Demand and Supply tabs and the corresponding fields are displayed based on the license. Users with Demand and Enterprise Supply Planning license can view both tabs. If you only one license (either Demand or ESP), then only the appropriate tab is editable.

Note : If both tabs are displayed and all mandatory fields in both tabs are not updated, an error message is displayed.

