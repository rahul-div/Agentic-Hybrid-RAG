## 0.887 Node configuration properties

The Calculate WMAPE process can be customized using the process properties specified in the SRE\_ NODE\_CONFIG\_PROPS table in the Foundation schema. For more information, see "Add node configuration" in the Platform Installation/Administration Guide .

You can create multiple properties and assign different property values for each node configuration. The node configuration can be selected when the process is implemented, and the properties specified for the node configuration are applied during the process run.

BOM2

(DQ=20)

The node configuration properties for this process are as follows:

| Property name       | Description                                                                                                                                                                           |
|---------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| MaxActionCt         | Number of threads to be spawned within a single SRE node. l Data type: INTEGER l Default value: 5                                                                                     |
| ProcessorNumThread  | Maximum number of threads to spawn for processing WMAPE. l Data type: INTEGER l Default value: 1                                                                                      |
| ProcessorQueueSize  | Maximum queue size used by a single WMAPE processing thread. l Data type: INTEGER l Default value: 1                                                                                  |
| PurgeNumThread      | Maximum number of threads to spawn for purging WMAPE. l Data type: INTEGER l Default value: 1                                                                                         |
| PurgeQueueSize      | Maximum queue size used by a single WMAPE purging thread. l Data type: INTEGER l Default value: 1                                                                                     |
| ReaderNumThread     | Maximum number of threads to spawn for reading WMAPE. l Data type: INTEGER l Default value: 1                                                                                         |
| ReaderQueueSize     | Maximum queue size used by a single WMAPE reading thread. l Data type: INTEGER l Default value: 1                                                                                     |
| SKUAllocHistTVQHint | Oracle database hint to select the SKU allocation history TVQ's data for WMAPE calculation. l Data type: TEXT l Default value: /*+ leading(processsku) use_nl(SKUHIST, XPKSKUHIST) */ |

| Property name                  | Description                                                                                                                                                                                     |
|--------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| SKUAllocHistFcstTVQHint        | Oracle database hint to select the SKU allocation forecast TVQ's data for WMAPE calculation. l Data type: TEXT l Default value: /*+ leading(processsku) use_nl (SKUHISTFCST, XPKSKUHISTFCST) */ |
| SKUHistTVQHint                 | Oracle database hint to select the SKU history TVQ's data for WMAPE calculation. l Data type: TEXT l Default value: /*+ leading(processsku) use_nl(SKUHIST, XPKSKUHIST) */                      |
| SKUHistFcstTVQHint             | Oracle database hint to select the SKU forecast TVQ's data for WMAPE calculation. l Data type: TEXT l Default value: /*+ leading(processsku) use_nl (SKUHISTFCST, XPKSKUHISTFCST) */            |
| WMAPEBatchSize                 | Maximum number of SKUs to be processed at a time by the SRE node. l Data type: INTEGER l Default value: 1000                                                                                    |
| WMAPEBatchPurgeBatchSelectHint | Oracle database hint to select the data to purge. l Data type: TEXT l Default value: ' '                                                                                                        |
| WMAPEBatchPurgeDeleteHint      | Oracle database hint to delete or purge the selected data. l Data type: TEXT l Default value: ' '                                                                                               |
| WMAPEDataInsertHint            | Oracle database hint to insert the calculated WMAPE data. l Data type: TEXT l Default value: ' '                                                                                                |
| WMAPEPublisherDAOBatchValue    | Oracle database batch retrieval size. l Data type: INTEGER l Default value: 500                                                                                                                 |

| Property name                   | Description                                                                                           |
|---------------------------------|-------------------------------------------------------------------------------------------------------|
| WMAPEPublisherDAOCommitInterval | Oracle database commit interval size. l Data type: INTEGER l Default value: 1000                      |
| WMAPEPublisherDAONumThread      | Maximum number of threads to spawn for publishing WMAPE. l Data type: INTEGER l Default value: 1      |
| WMAPEPublisherDAOQueueSize      | Maximum queue size used by a single WMAPE publishing thread. l Data type: INTEGER l Default value: 10 |
| WMAPESKURetrievalHint           | Oracle database hint to select the SKUs for WMAPE calculation. l Data type: TEXT l Default value: ' ' |

