## 2.1334 o MDAP tab

- n Enable MDAP : Select this option if you want to enable the MDAP feature for the Replenishment Dashboard. If this property is not enabled, then the workbench works as before getting data from the database and display. If this property is enabled, then data is loaded using this architecture. For more information, see the Fulfillment Replenishment Dashboard Online Services section in the Supply Chain Planning and Optimization Configuration Guide .

When you run a search in Replenishment Dashboard with the MDAP feature turned on, the top level Hierarchy nodes are displayed in the Hierarchy panel with the nodes status first as Queued , then as Loading . For example, if you set the value of NODE\_CONFIG\_PROPERTY = NumberOfNodeLoadingThreads to four, the first four top level Hierarchy nodes are displayed in the Hierarchy panel with the node status displayed as Loading while other nodes are displayed as Queued . When the first four nodes are loaded, then the status of the next four nodes changes to Loading .

Once the loading process completes the status of the node changes to display the value of the node in the panel. While the nodes are loaded, if you want to see data for a different Top level Hierarchy node, the process prioritizes that node first for loading and displays the selected node data.

When you logout, this node is still available for other users to use the MDAP feature.

When the MDAP is enabled in the Replenishment Dashboard Instance Properties and a search is run, the data is loaded into the memory of the Fulfillment Dashboard Lockable RMI node for the Graph panel, Grid panel, and Hierarchy Tree in the dedicated node. The RMI requests are accepted though this dedicated node to aggregate the data to display the Graph and Grid panel data.

The Hierarchy Tree data is loaded directly from the database, configured, and displayed. Similarly, whether the MDAP property is turned on or off, SKU Projections data is calculated and displayed from the database directly. It does not use the data loaded into memory of the Dashboard Lockable RMI Node. Note that SKU Projections data is not scaled up to a large volume. It supports only aggregation of SKUs with small volume (approximately the default value). The MaxSKUAggregationCount system property under the Plan Analysis category defines the limit for the Maximum number of SKUs for which SKU Projections can be aggregated. This property is used in the Replenishment Dashboard as well.

When the search is run with this instance property enabled, the data related to the SKUs selected by the search is temporarily stored into the In-Memory model in the RMI Node. Unless the cache is refreshed by re-running the search, the SKUStatStatic table or any other table data is not displayed in the Replenishment Dashboard page. Data loaded into the cache (RMI Node memory) is reloaded when the search is rerun or properties changes are done or you come back to this instance from Directory and re-run the search or comes to a tab through Dynamic navigation.

Multi-tab execution of MDAP enabled instance points only to one set of data all the time for one user. One MDAP enabled Dashboard instance and multiple non-MDAP Dashboard instances are supported in multi-tab. Similarly, multiple non-MDAP Dashboard instances are supported as part of multi-tab feature. Also, one MDAP enabled Dashboard instance and other Flexible Editor pages or other user interface pages in multiple are supported. For more information on which application pages are supported for multiple tab feature, see the Supply Chain Planning and Optimization Installation and Administration Guide .

Note : Multi-tab not supported for Fulfillment dashboard instances when MDAP is enabled.

Note : MDAP tab is not supported for Master Planning dashboard.

- l Edit Display Name : Allows you to change the way the name of the column is displayed in the grid and graph views of page. For example, you can change Dept to Department.

- l Related Pages: You can use the Related Pages link to navigate to any page related to an SKU or resource. All Flexible Editor instances and other SKU-related GUI instances defined in the metadata relation from the SKU table or the storage resource related GUI instances defined in the metadata relation from the Res table are displayed in the related navigation drop-down menu. You can navigate to instances by clicking the appropriate instance. The metadata relation that defines this instance is displayed in the parenthesis. Pinning a target and Anchoring a target are supported.

Click on any number of SKUs, resources or hierarchies in the grid to bring only those selected SKUs or resources to the related page. If no SKUs, resources, or hierarchies are selected in the grid, all SKUs or resources in the hierarchy selected are retrieved into the related page.

- l Save : Saves the changes at any point during the open session. If you have modified any of the Properties windows and have not saved them, a warning message is displayed in the dashboard header bar . This message is removed when you click Save.

