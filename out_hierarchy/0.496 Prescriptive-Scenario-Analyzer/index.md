## 0.496 Prescriptive Scenario Analyzer

Property that controls the number of SKUs loaded with the scenario in Flowcasting.

| Property                | Description                                                       | Restart Platform Server   |
|-------------------------|-------------------------------------------------------------------|---------------------------|
| PSABatchXMLFilePath     | Specifies the path for the batch XML to download.                 | X                         |
| PSADaoSuppOrdDeleteHint | Specifies the hint for deleting data from the SuppOrderSKU table. | X                         |

| Property                              | Description                                                               | Restart Platform Server   |
|---------------------------------------|---------------------------------------------------------------------------|---------------------------|
| PSADaoSSPUpdateHint                   | Specifies the hint for updating data from the SKUSafetyStockParam table.  | X                         |
| PSADaoselectSKUHint                   | Specifies the hint for reading data from the SKU table.                   | X                         |
| PSADaoUpdateSPPAllHint                | Specifies the hint for updating data from the SKUPlanningParam table.     | X                         |
| PSADaoSSPresInsertHint                | Specifies the hint for inserting data to the SSPresentation table.        | X                         |
| PSADaoSCENARIOTYPEDETAILSI NSERTHINT  | Specifies the hint for inserting data to the ScenarioTypeDetails table.   | X                         |
| PSADaoDFUSummaryForCalSele ctHint     | Specifies the hint for reading data from the SKU, DFU, DBParam tables.    | X                         |
| PSADaoSKUDemUpdateHint                | Specifies the hint for updating data from the SKUDeploymentParam table.   | X                         |
| PSADaoSSPresUpdateEditMultHi nt       | Specifies the hint for updating data from the SSPresentation table.       | X                         |
| PSADaoUpdateSPPMPSHint                | Specifies the hint for updating data from the SKUPlanningParam table.     | X                         |
| PSADaoSuppOrdUpdateEditMult Hint      | Specifies the hint for updating data from the SuppOrderSKU table.         | X                         |
| PSADaoSCENARIOINPUTDETAILS INSERTHINT | Specifies the hint for inserting data to the ScenarioInputDetails table.  | X                         |
| PSADaoSuppOrdInsertHint               | Specifies the hint for inserting data to the SuppOrderSKU table.          | X                         |
| PSADaoSCENARIOINPUTDETAILS SELECTHINT | Specifies the hint for reading data from the ScenarioInputDetails table.  | X                         |
| PSADaoSourcingSelectHint              | Specifies the hint for reading data from the Sourcing table.              | X                         |
| PSADaoUPDATESKUSAFETYPAR AM           | Specifies the hint for updating data from the SKUSafetyStockParam table.  | X                         |
| PSADaoUpdateSPPDRPHint                | Specifies the hint for updating data from the SKUPlanningParam table.     | X                         |
| PSADaoSourcingAndNetworkSel ectHint   | Specifies the hint for reading data from the Sourcing and Network tables. | X                         |
| PSADaoSCENARIOTYPEDETAILSS ELECTHINT  | Specifies the hint for reading data from the ScenarioTypeDetails table.   | X                         |

| Property                        | Description                                                                         | Restart Platform Server   |
|---------------------------------|-------------------------------------------------------------------------------------|---------------------------|
| PSADaoNetworkInsertHint         | Specifies the hint for inserting data to the NETWORK table.                         | X                         |
| PSADaoSuppOrdSelectHint         | Specifies the hint for reading data from the SuppOrderSKU table.                    | X                         |
| PSADaoSourcingUpdateHint        | Specifies the hint for updating data from the Sourcing table.                       | X                         |
| PSADaoSSPresentationSelectHin t | Specifies the hint for updating data from the SSPresentation table.                 | X                         |
| PSADaoSuppOrderSelectHint       | Specifies the hint for updating data from the SuppOrderSKU table.                   | X                         |
| PSADaoSSPresentationUpdateHi nt | Specifies the hint for updating data from the SSPresentation table.                 | X                         |
| PSADaoSSPresSelectHint          | Specifies the hint for updating data from the SSPresentation table.                 | X                         |
| PSADaoDFUForCalSelectHint       | Specifies the hint for reading data from the DFUtoSKU DTS, DFU DFU, and SKU tables. | X                         |
| PSADaoSPPSelectHint             | Specifies the hint for reading data from the SKU table.                             | X                         |
| PSADaoDeleteFcstHint            | Specifies the hint for deleting data from the FCST/FCSTNarrow table.                | X                         |
| PSADaoSuppOrdUpdateHint         | Specifies the hint for updating data from the SuppOrderSKU table.                   | X                         |
| PSADaoDFUSummarySelectHint      | Specifies the hint for reading data from the SKU SKU, DFU DFU, and DBParam tables.  | X                         |
| PSADaoDFUSelectHint             | Specifies the hint for reading data from the DFUtoSKU DTS, DFU tables.              | X                         |
| PSADaoSourcingInsertHint        | Specifies the hint for inserting data to the Sourcing table.                        | X                         |
| PSADaoSourcingDeleteHint        | Specifies the hint for deleting data from the Sourcing table.                       | X                         |
| PSADaoDELETESUPORDERSKU         | Specifies the hint for updating data from the SupOrderSKU table.                    | X                         |
| PSADaoSSPresentationDeleteHi nt | Specifies the hint for updating data from the SSPresentation table.                 | X                         |

| Property                     | Description                                                                                                                                                                                                     | Restart Platform Server   |
|------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------|
| PSANodeConfiguration         | If defined, all the SRE processes in PSA are run using this configuration code. Enter the corresponding node config name for Publish Approved Forecast process to work for NODE_CONFIG_NAME other than DEFAULT. |                           |
| PSADaoNetworkUpdateHint      | Specifies the hint for updating data from the Network table.                                                                                                                                                    | X                         |
| PSAMaxHierarchyLeafNodeLimit | Defines the maximum number of nodes at each level of hierarchy.                                                                                                                                                 |                           |
| PSAMaxSKUs                   | Indicates the maximum number of SKUs that can be loaded with a scenario. Default is 1000.                                                                                                                       |                           |

