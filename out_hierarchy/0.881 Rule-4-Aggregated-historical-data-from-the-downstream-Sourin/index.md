## 0.881 Rule 4: Aggregated historical data from the downstream Souring network

When you give rule 4 to a SKU, the historical data from the downstream SKUs is aggregated to its own data. This rule is applicable only for Sourcing networks. The aggregated historical data is collected by traversing downstream to the end of the supply chain network till the SKUs with rule 3 are met, or any broken network exists because of rule 1 SKUs or an invalid Sourcing network.

For example, you have the following network:

CDC =&gt; Regional Distribution Centre (RDC) =&gt; Store

As per the existing logic, the Calculate WMAPE process calculates the WMAPE at each SKU and populates the WMAPEMetrics table with the following records:

- l Item@CDC
- l Item@RDC
- l Item@Store

CDC

Hist= 100+20%(200+10%(100))

Get aggregated data from the downstream SKUs

(Rule=4, Hist= 100, Sourcing.Factor=0.2)

(Rule=4)

RDC

RDC

(Rule=4)

(Rule= 4, Hist= 200, Sourcing.Factor=0.1)

Store

(Rule=3)

and add to its own data.

<!-- image -->

