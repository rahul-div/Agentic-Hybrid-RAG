## 0.885 Rule 6: Aggregated historical data from the downstream Sourcing and BOM networks

When you give rule 6 to a SKU, the historical data from the downstream SKUs is aggregated to its own historical data. This rule is applicable for BOM, ProductionMethod and Sourcing networks. The historical data is collected by traversing downstream to the end of the supply chain network till the SKUs with rule 3 are met, or any broken network exists because of rule 1 or if there is an invalid Sourcing, Bom or ProductionMethod network.

For example, you have the following network:

Plant =&gt; RDC =&gt; Store

The plant has two items: raw material and finished good.

Raw material

@Plant

(Rule=6)

<!-- image -->

The historical data from the store traverses to the RDC. Here, since you give the rule as 4, the historical data of the store is aggregated to its own historical data. The aggregated historical data is added to the historical data at the plant. This data is then added to the historical data of the raw material at the plant. At each SKU, the WMAPE value is calculated based on the rule defined.

