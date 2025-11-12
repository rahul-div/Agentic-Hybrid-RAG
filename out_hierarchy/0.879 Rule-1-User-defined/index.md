## 0.879 Rule 1: User-defined

The Calculate WMAPE process does not compute the WMAPE value for the SKU. Instead, the process assumes that you will provide the WMAPE value. In other words, the SKU is discarded in the computation.

For example, you have the following network:

Vendor =&gt; Central Distribution Centre (CDC) =&gt; Store

As per the default logic, the Calculate WMAPE process calculates the WMAPE value at each SKU and populates the WMAPEMetrics table with the following records:

- l Item@Vendor
- l Item@CDC
- l Item@Store

Note : In case you do not want the process to calculate the WMAPE value and want to provide the value at the CDC yourself. You must enter the value 1 in the CalcMseRule column for the CDC.

The Calculate WMAPE process discards the SKU of Item@CDC and populates the WMAPEMetrics table with the following two records:

- l Item@Vendor
- l Item@Store

