## 0.703 SKU projection columns

It does not make sense to view the traditional ProjOH and ProjAvail quantities while viewing and analyzing Supersession results. Instead, you should view SupsdProjOH and SupsdProjAvail, which are defined as follows:

| Table          | Description                                                                                                                                                                                                                             | Populated by   | Input or Output   |
|----------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------|-------------------|
| SupsdProjAvail | Supersedable Projected Available is the effective projected ProjAvail for the SKU considering any substitutions that are calculated by supersession. The system calculates this column as SupsdProjOH - SS.                             | System         | Output            |
| SupsdProjOH    | Supersedable Projected On Hand is the effective projected ProjOH for the SKU considering any substitutions that are calculated by supersession. The system calculates SupsdProjOH as: ProjOH + ProxySupply - ProxyDemand + SubIntransIn | System         | Output            |

