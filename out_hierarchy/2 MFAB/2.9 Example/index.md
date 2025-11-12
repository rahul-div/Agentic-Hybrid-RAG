## 2.9 Example

There are two attributes Region and Grade.

The attribute requirement for Demand D1: Grade = High

The attribute requirement for supply lot is Grade = High and Region = USA.

If Region is defined as a REGULAR attribute then the Demand D1 can be satisfied using the Supply Lot with Region = USA.

If Region is defined as an ALLOCATION attribute then the Demand D1 cannot be satisfied using the Supply lot with Region = USA.

Handling of Demands without any specific requirements on one or all or the attributes:

"ANY" is a keyword that is used on Demand Attributes to specify that the demand does not have any specific requirement for one or all attributes. This value can be set as attribute value for one or many attributes. In case this value is set on any demand attribute all supply lots with any attribute value for that attribute can be used to satisfy the demand.

In case we need to specify the demand to use any supply lot across all lots, then we can define "ANY" in the PROJECT column of CUSTORDER or FCSTORDER.

During incremental planning, if the user relaxes the demand attributes, then it is set to ANY.

Handling of Stock Order Release WIP attributes:

In case a Stock Order utilizes some attribute based plan or lot, then the resulting release of the stock order on the avail date will inherit the attributes from the lot matching / supply method selection that was done to satisfy this Stock Order.

